"""Chapter → segments parser.

Calls an LLM to split a chapter into a list of typed segments:

    [
        {"type": "narration", "text": "..."},
        {"type": "dialogue", "character": "Holmes", "text": "..."},
        {"type": "hud", "text": "..."},
        ...
    ]

Two opt-in features driven by cast.yaml `features` table:

  - hud_brackets: parse [bracketed] system messages as type=hud
  - entity_italics: parse <!-- voice: NAME --> *italic* as dialogue with that character

Long chapters are parsed in chunks (see chunk_text) with the end of the
previous chunk passed along as context, so speaker attribution carries over
a chunk boundary. A line holding only a scene-break marker becomes a longer
pause, never speech.

Includes robust JSON recovery for truncated/malformed model output. A chunk
that fails (declined by the model, truncated, content dropped) is retried on
the fallback model, then split in half; when that fails too the chapter
fails with ChapterParseError. Text is never dropped silently.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from audiobooker.api import LLMClient
from audiobooker.text import is_scene_break


# --- System prompts -----------------------------------------------------

_BASE_RULES = """You are a text parser for an audiobook system. Your job is to split a chapter into segments for text-to-speech with different voices.

Rules:
- Split the text into segments of type "narration" or "dialogue"{extra_types}.
- For dialogue, identify which character is speaking and set the "character" field.
- For dialogue, include ONLY the spoken words (strip quotation marks).
- CRITICAL: When a line contains multiple quoted strings with non-quoted text between them, you MUST split them into separate segments. The text between quotes is narration. Examples:
  Input: "Please," John called after her again, his voice cracking. "I have nowhere to go."
  Output: [dialogue "Please,"], [narration "John called after her again, his voice cracking."], [dialogue "I have nowhere to go."]
  Input: "We will begin." His voice echoed against the stone. "Who are you?"
  Output: [dialogue "We will begin."], [narration "His voice echoed against the stone."], [dialogue "Who are you?"]
  NEVER merge two separate quoted strings into one dialogue segment. Each "..." is its own dialogue segment. Any text between closing " and opening " is always narration. This is the most important rule.
- For narration, include everything that isn't inside quotation marks (descriptions, action, dialogue tags, internal thoughts).
- Preserve ALL text — every word from the chapter must appear in exactly one segment. Nothing gets dropped.
- Keep segments in strict source order. Don't reorder or skip anything.
- For unknown characters, add a "gender" field ("male" or "female") for voice assignment.
- Merge very short consecutive narration segments (under 10 words) with the nearest adjacent narration segment.
{extra_rules}
Return ONLY a JSON array, no markdown fences, no explanation."""

_HUD_RULES = """- HUD segments: Any text in [square brackets] that represents a system/interface readout (e.g. [Item Detected], [Contact: Holmes]). These are computer/HUD messages and get a special voice. Extract just the bracketed text (without the brackets). Use type "hud".
- IMPORTANT: Text surrounding HUD brackets must NOT be dropped. If a line reads: 'The HUD blinked quietly: [Item: Coin Pouch — Not Detected]', output TWO segments: [narration "The HUD blinked quietly."], [hud "Item, Coin Pouch, Not Detected"]. The prose before/after brackets is narration and must be preserved."""

_ENTITY_RULES = """- Entity segments: Text in *italics* immediately preceded by a <!-- voice: NAME --> comment is telepathic/internal speech from the named character. Treat these as dialogue with character=NAME (strip the asterisks and the comment). Example: <!-- voice: Entity --> *Remain still.* → [dialogue, character: "Entity", text: "Remain still."]"""

_DELIVERY_RULES = """
EMOTION/DELIVERY TAGS:
- For EVERY segment, add a "delivery" field describing HOW this line should be performed.
- Use short acting directions: "whispered, fearful", "angry shout", "calm and measured", "sarcastic", "exhausted, barely audible", "urgent, desperate", "cold and threatening", "warm, teasing", "monotone, robotic", "awed, breathless", etc.
- For narration: match the tone of the scene (tense, peaceful, ominous, etc.).
- For HUD (if present): always use "flat, synthetic, clinical".
- Read the surrounding context to infer the right emotional tone — don't just say "neutral".
- This field drives voice modulation in expressive engines like ElevenLabs."""


def build_system_prompt(features: dict[str, bool], engine: str) -> str:
    """Build the parser system prompt based on enabled features and target engine."""
    extra_types = ""
    extra_rules_parts = []

    if features.get("hud_brackets"):
        extra_types += ', "hud"'
        extra_rules_parts.append(_HUD_RULES)
    if features.get("entity_italics"):
        extra_rules_parts.append(_ENTITY_RULES)

    extra_rules = "\n".join(extra_rules_parts)
    if extra_rules:
        extra_rules = "\n" + extra_rules + "\n"

    prompt = _BASE_RULES.format(extra_types=extra_types, extra_rules=extra_rules)
    if engine == "elevenlabs":
        prompt += _DELIVERY_RULES
    return prompt


# --- Pre-processing -----------------------------------------------------


def presplit_quotes(text: str) -> str:
    """Pre-split lines so each quoted string and its narration beat are on its own line.

    Reduces the LLM's chance of merging dialogue segments or reordering attribution.
    """
    result = []
    for line in text.split("\n"):
        parts = re.split(r'("(?:[^"\\]|\\.)*")', line)
        if len(parts) < 2:
            result.append(line)
            continue
        for part in parts:
            stripped = part.strip()
            if stripped:
                result.append(stripped)
    return "\n".join(result)


def split_chapter(chapter_text: str) -> tuple[str, str]:
    """Split chapter at a paragraph break near the midpoint."""
    lines = chapter_text.split("\n")
    mid = len(lines) // 2
    best = None
    for offset in range(len(lines) // 2):
        for candidate in (mid + offset, mid - offset):
            if 0 <= candidate < len(lines) and lines[candidate].strip() == "":
                best = candidate
                break
        if best is not None:
            break
    if best is None:
        best = mid
    first = "\n".join(lines[:best]).rstrip()
    second = "\n".join(lines[best:]).lstrip()
    return first, second


# --- LLM call + JSON recovery -------------------------------------------


def _strip_fences(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    return content.strip()


def _parse_json_with_recovery(content: str) -> list[dict[str, Any]]:
    """Parse a JSON array, with recovery for preamble/suffix prose and truncation."""
    content = _strip_fences(content)

    # Try each `[` position as the start of the array. This tolerates
    # prose preamble, including prose that itself contains a stray `[`
    # ("Here is the [first] JSON array: [...]"). Also try trimming to
    # the last `]` in case there's trailing commentary.
    candidates: list[str] = []
    start = 0
    while True:
        pos = content.find("[", start)
        if pos < 0:
            break
        chunk = content[pos:]
        candidates.append(chunk)
        rbracket = chunk.rfind("]")
        if rbracket > 0:
            candidates.append(chunk[: rbracket + 1])
        start = pos + 1

    # If there were no `[` at all, still try the raw content once so the
    # original JSONDecodeError surfaces with its real context.
    if not candidates:
        candidates.append(content)

    last_err: json.JSONDecodeError | None = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError as e:
            last_err = e

    # Truncation recovery: walk back through `}` in the last viable candidate
    # (the one starting at the first `[`), trying to close the array early.
    tail = candidates[0]
    search_from = len(tail)
    for _ in range(50):
        last_brace = tail.rfind("}", 0, search_from)
        if last_brace <= 0:
            break
        truncated = tail[: last_brace + 1].rstrip().rstrip(",") + "\n]"
        try:
            segments = json.loads(truncated)
            count = sum(1 for s in segments if isinstance(s, dict) and "type" in s)
            print(
                f"  WARNING: parser JSON truncated, recovered {count} segments",
                file=sys.stderr,
            )
            return segments
        except json.JSONDecodeError:
            search_from = last_brace
    if last_err is not None:
        raise last_err
    raise json.JSONDecodeError("no JSON array found in LLM output", content, 0)


def _known_block(known: list[tuple[str, list[str]]] | None) -> str:
    if not known:
        return ""
    lines = []
    for name, aliases in known:
        lines.append(f"- {name}" + (f" [{', '.join(aliases)}]" if aliases else ""))
    return (
        "\n\nKNOWN CHARACTERS. Use exactly these names in the \"character\" field. "
        "The names in brackets are other names for the same person; always use the "
        "name before the brackets:\n" + "\n".join(lines) + "\n"
        "For a speaker who is not in this list, use the name the text gives, or a "
        "short description (\"Guard\", \"Innkeeper\") when the text gives none, "
        "and add the \"gender\" field."
    )


def _context_block(context: dict[str, Any] | None) -> str:
    if not context or not context.get("tail"):
        return ""
    speakers = context.get("speakers") or []
    who = f"\nSpeakers in it, most recent last: {', '.join(speakers)}." if speakers else ""
    return (
        "\n\nPREVIOUS TEXT, for context only. It is already parsed: do NOT output "
        "segments for it. Use it to tell who is speaking when the new text "
        f"continues a conversation.{who}\n<<<\n{context['tail']}\n>>>"
    )


def _call_parser(
    client: LLMClient,
    text: str,
    features: dict[str, bool],
    engine: str,
    known: list[tuple[str, list[str]]] | None = None,
    context: dict[str, Any] | None = None,
    note: str = "",
) -> list[dict[str, Any]]:
    system_prompt = build_system_prompt(features, engine)
    extra_reminder = ""
    if engine == "elevenlabs":
        extra_reminder = (
            '\n\nREMINDER: Include a "delivery" field on every segment '
            "describing the emotional tone/acting direction."
        )
    user_prompt = (
        "Parse this chapter into narration/dialogue segments.\n\n"
        'REMINDER: Every time you see text between a closing " and an opening ", '
        "that text is NARRATION — a separate narration segment. Never skip it, "
        "never merge the two quoted sections into one dialogue segment."
        f"{extra_reminder}{note}{_known_block(known)}{_context_block(context)}"
        f"\n\nTEXT TO PARSE:\n{text}"
    )
    raw = client.chat(system_prompt, user_prompt)
    parsed = _parse_json_with_recovery(raw)
    _check_coverage(text, parsed)
    # Only these fields are the model's to set; pauses are set by this module.
    return [
        {k: v for k, v in seg.items() if k in _SEGMENT_KEYS} if isinstance(seg, dict) else seg
        for seg in parsed
    ]


_SEGMENT_KEYS = ("type", "text", "character", "gender", "delivery")


def _alnum_len(s: str) -> int:
    return sum(1 for ch in s if ch.isalnum())


# Segments carry the letters and digits of the source: quotation marks,
# brackets and other punctuation are stripped or rewritten, and the voice
# comment of an entity line is left out of the count below. The margin
# allows a model that respells a word; a loss smaller than it (a short
# sentence out of a long passage) still passes this check.
_COVERAGE_THRESHOLD = 0.97
_VOICE_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _check_coverage(source_text: str, segments: list[dict[str, Any]]) -> None:
    """Raise when the parsed segments cover too little of the source text.

    Catches every silent-loss mode at once: truncated JSON that recovery
    closed early, an LLM that summarized instead of splitting, or a model
    that skipped a span. Raising sends parse_chapter to its half-and-half
    fallback instead of letting an incomplete audiobook render. Short
    passages are checked like long ones, in any script.
    """
    in_len = _alnum_len(_VOICE_COMMENT.sub("", source_text))
    if not in_len:
        return
    out_len = sum(
        _alnum_len(str(s.get("text", "")))
        for s in segments
        if isinstance(s, dict)
    )
    if out_len < in_len * _COVERAGE_THRESHOLD:
        raise ValueError(
            f"parser output covers only {out_len}/{in_len} letters and digits "
            f"({out_len / in_len:.0%}) of the passage; content was dropped"
        )


# --- Post-processing ----------------------------------------------------


def postprocess_segments(
    segments: list[dict[str, Any]], source: str | None = None
) -> list[dict[str, Any]]:
    """Fix common LLM mistakes: split merged dialogue, recover dropped narration, dedupe.

    source: the text the segments were parsed from. A segment that repeats
    the one before it is dropped only when the source has those words less
    often than the segments do.
    """
    fixed: list[dict[str, Any]] = []
    for seg in segments:
        if not isinstance(seg, dict) or "type" not in seg or "text" not in seg:
            continue
        if seg["type"] == "dialogue":
            text = seg["text"]
            quote_parts = re.split(r'("(?:[^"\\]|\\.)*")', text)
            if len(quote_parts) >= 3 and any(p.startswith('"') for p in quote_parts):
                # Recovery: an LLM merge mistake stripped the OUTER quotes but
                # kept the INNER ones, e.g. source `"A," she said. "B"` arrived
                # as a single dialogue segment with text `A," she said. "B`.
                # The regex matches the embedded `"..."` spans, which were the
                # narration tag that originally lived BETWEEN two source quote
                # pairs. The text outside those matches is the actual dialogue
                # continuation from the same character.
                for part in quote_parts:
                    part = part.strip()
                    if not part:
                        continue
                    if part.startswith('"') and part.endswith('"'):
                        # Bracketed-by-quotes → was the narration tag.
                        fixed.append({"type": "narration", "text": part[1:-1]})
                    else:
                        # Outside the quote spans → original dialogue, same character.
                        fixed.append({**seg, "text": part})
            else:
                fixed.append(seg)
        elif seg["type"] == "narration":
            parts = re.split(r'(".*?")', seg["text"])
            if len(parts) > 1 and any(p.startswith('"') for p in parts):
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    if part.startswith('"') and part.endswith('"'):
                        fixed.append(
                            {
                                "type": "dialogue",
                                "character": seg.get("character", "Unknown"),
                                "gender": seg.get("gender", "male"),
                                "text": part[1:-1],
                            }
                        )
                    else:
                        fixed.append({"type": "narration", "text": part})
            else:
                fixed.append(seg)
        else:
            fixed.append(seg)

    source_words = _words(source) if source else ""
    deduped: list[dict[str, Any]] = []
    for seg in fixed:
        if deduped and seg["text"].strip():
            prev = deduped[-1]
            same = prev["text"].strip() == seg["text"].strip()
            prev_clean = prev["text"].strip().strip('",.')
            seg_clean = seg["text"].strip().strip('",.')
            near = (
                bool(prev_clean) and prev_clean == seg_clean
                and {prev["type"], seg["type"]} == {"narration", "dialogue"}
            )
            if (same or near) and not _said_again(deduped, seg, source_words):
                if seg["type"] == "dialogue" and prev["type"] == "narration":
                    deduped[-1] = seg
                continue
        deduped.append(seg)

    return deduped


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _said_again(kept: list[dict[str, Any]], seg: dict[str, Any], source_words: str) -> bool:
    """True when a segment repeating the one before it is the text's own
    repetition (an echoed "No.", a refrain) and not the model's slip."""
    key = _words(seg["text"])
    if not source_words or not key:
        # Nothing to check against: repeated speech is kept.
        return seg["type"] == "dialogue" and kept[-1]["type"] == "dialogue"
    run = 0
    for prev in reversed(kept):
        if _words(prev["text"]) != key:
            break
        run += 1
    # Consecutive segments are consecutive words of the source.
    repeated = " ".join([key] * (run + 1))
    return re.search(rf"(?<!\w){re.escape(repeated)}(?!\w)", source_words) is not None


# --- Chunking -----------------------------------------------------------


class ChapterParseError(RuntimeError):
    """A part of the chapter could not be parsed on any model.

    Fails the chapter. A whole-book run records it and goes on with the
    other chapters.
    """


def _has_dialogue(paragraph: str) -> bool:
    return '"' in paragraph


def chunk_text(text: str, target_words: int = 1200) -> list[tuple[str, bool]]:
    """Split a chapter into (chunk, scene_break_after) pairs.

    Scene-break lines always end a chunk. Inside a scene, paragraphs are
    gathered up to about target_words; the cut is made at the next boundary
    where at least one side is pure narration, so a dialogue exchange stays
    in one chunk. At 1.5 times the target the cut is made regardless.
    """
    scenes: list[list[str]] = [[]]
    block: list[str] = []
    for line in text.split("\n"):
        if is_scene_break(line):
            if block:
                scenes[-1].append("\n".join(block))
                block = []
            if scenes[-1]:
                scenes.append([])
        elif not line.strip():
            if block:
                scenes[-1].append("\n".join(block))
                block = []
        else:
            block.append(line)
    if block:
        scenes[-1].append("\n".join(block))
    scenes = [sc for sc in scenes if sc]

    chunks: list[tuple[str, bool]] = []
    for si, paragraphs in enumerate(scenes):
        last_scene = si == len(scenes) - 1
        current: list[str] = []
        words = 0
        scene_chunks: list[str] = []
        for i, para in enumerate(paragraphs):
            current.append(para)
            words += len(para.split())
            nxt = paragraphs[i + 1] if i + 1 < len(paragraphs) else None
            if nxt is None or words < target_words:
                continue
            calm = not (_has_dialogue(para) and _has_dialogue(nxt))
            if calm or words >= target_words * 1.5:
                scene_chunks.append("\n\n".join(current))
                current, words = [], 0
        if current:
            scene_chunks.append("\n\n".join(current))
        for ci, chunk in enumerate(scene_chunks):
            chunks.append((chunk, ci == len(scene_chunks) - 1 and not last_scene))
    return chunks


def _context_after(chunk: str, segments: list[dict[str, Any]]) -> dict[str, Any]:
    words = chunk.split()
    speakers: list[str] = []
    for seg in segments:
        name = seg.get("character")
        if seg.get("type") == "dialogue" and name:
            if name in speakers:
                speakers.remove(name)
            speakers.append(name)
    return {"tail": " ".join(words[-150:]), "speakers": speakers[-4:]}


def _parse_piece(
    piece: str,
    clients: list[LLMClient],
    features: dict[str, bool],
    engine: str,
    known: list[tuple[str, list[str]]] | None,
    context: dict[str, Any] | None,
    depth: int = 0,
    note: str = "",
) -> list[dict[str, Any]]:
    """Parse one piece of text: each model in turn, then the piece in halves."""
    errors: list[str] = []
    for client in clients:
        try:
            return _call_parser(client, piece, features, engine, known, context, note)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{getattr(client, 'model', 'model')}: {e.__class__.__name__}: {e}")
            print(f"  Parse attempt failed ({errors[-1]})", file=sys.stderr)
    first, second = split_chapter(piece)
    if depth >= 2 or not first.strip() or not second.strip():
        raise ChapterParseError(
            f"could not parse a passage of {len(piece.split())} words "
            f"starting {piece[:80]!r}: " + " | ".join(errors)
        )
    print(f"  Splitting the passage in half ({len(piece)} chars)...", file=sys.stderr)
    seg_a = _parse_piece(first, clients, features, engine, known, context, depth + 1, note)
    ctx_b = _context_after(first, seg_a)
    seg_b = _parse_piece(second, clients, features, engine, known, ctx_b, depth + 1, note)
    return seg_a + seg_b


_UNMARKED_SPEECH_NOTE = (
    "\n\nNOTE: this book does not mark speech with double quotation marks. Speech is "
    "set in single quotation marks ('...') or opens with a dash. Treat it exactly as "
    "quoted speech: the spoken words, without their marks, are dialogue, and everything "
    "else is narration."
)


# What a line of speech opens with in such a book.
_SPEECH_OPENERS = ("'", "\u2018", "-", "\u2013", "\u2014")


def _needs_model(text: str, features: dict[str, bool]) -> bool:
    """False for pure narration, which can be segmented without a model call."""
    if '"' in text:
        return True
    if features.get("hud_brackets") and "[" in text:
        return True
    if features.get("entity_italics") and "<!--" in text:
        return True
    return False


def _split_paragraphs(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One narration segment per paragraph, so paragraph pauses survive a
    model that merged several paragraphs into one segment."""
    out: list[dict[str, Any]] = []
    for seg in segments:
        text = str(seg.get("text") or "")
        if seg.get("type") == "narration" and "\n\n" in text:
            out.extend({**seg, "text": part.strip()} for part in text.split("\n\n") if part.strip())
        else:
            out.append(seg)
    return out


# --- Public entry point -------------------------------------------------


def parse_chapter(
    chapter_text: str,
    client: LLMClient,
    features: dict[str, bool],
    engine: str = "kokoro",
    *,
    known: list[tuple[str, list[str]]] | None = None,
    alias_map: dict[str, str] | None = None,
    chunk_words: int = 1200,
    scene_break_pause: float = 2.5,
    title_pause: float = 1.2,
    fallback_client: LLMClient | None = None,
    on_chunk: Any = None,
    style: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Parse a chapter into segments.

    known: cast members as (name, aliases), given to the model so it uses
    the cast's names. alias_map: lower-cased name or alias -> cast name,
    applied to the result as a safety net. The last segment before a scene
    break gets "pause_after" (seconds). on_chunk(done, total) reports
    progress. style: the book's label.style_profile; when it says the speech
    is not in double quotation marks, no chunk can be told to be pure
    narration from here, so every chunk goes to the model.
    """
    unmarked = bool(style and style.get("speech_not_in_double_quotes"))
    note = _UNMARKED_SPEECH_NOTE if unmarked else ""
    # Typographic double quotes would slip past the quote handling below.
    chapter_text = chapter_text.replace("\u201c", '"').replace("\u201d", '"')
    clients = [client] + ([fallback_client] if fallback_client is not None else [])
    segments: list[dict[str, Any]] = []

    # A chapter heading ("Part One. Sendaria.", "Chapter One.") is announced
    # on its own, with a pause before the story starts.
    paragraphs = chapter_text.strip().split("\n\n")
    while (
        len(paragraphs) > 1
        and len(segments) < 3
        and len(paragraphs[0].split()) <= 8
        and "\n" not in paragraphs[0].strip()
        and not is_scene_break(paragraphs[0])
        and not _needs_model(paragraphs[0], features)
        and not (unmarked and paragraphs[0].lstrip()[:1] in _SPEECH_OPENERS)
    ):
        segments.append({"type": "narration", "text": paragraphs.pop(0).strip(),
                         "pause_after": float(title_pause)})
    chapter_text = "\n\n".join(paragraphs)

    chunks = chunk_text(chapter_text, chunk_words)
    context: dict[str, Any] | None = None
    for n, (chunk, scene_break_after) in enumerate(chunks, 1):
        if not unmarked and not _needs_model(chunk, features):
            # Pure narration: nothing to attribute, so no model call.
            part = [{"type": "narration", "text": " ".join(para.split())}
                    for para in chunk.split("\n\n") if para.strip()]
        else:
            if len(chunks) > 1:
                print(f"  Parsing part {n}/{len(chunks)} ({len(chunk.split())} words)...")
            raw = _parse_piece(presplit_quotes(chunk), clients, features, engine, known, context,
                               note=note)
            part = _split_paragraphs(postprocess_segments(raw, source=chunk))
        if alias_map:
            for seg in part:
                name = seg.get("character")
                if name and name.strip().lower() in alias_map:
                    seg["character"] = alias_map[name.strip().lower()]
        if scene_break_after and part:
            part[-1]["pause_after"] = float(scene_break_pause)
        context = _context_after(chunk, part)
        segments.extend(part)
        if on_chunk is not None:
            on_chunk(n, len(chunks))
    return segments
