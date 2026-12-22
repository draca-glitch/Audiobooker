"""Text fixup helpers (pronunciation, punctuation normalization, gap selection)."""

from __future__ import annotations

import re
from typing import Any


# A line holding only this marker is a scene break. The EPUB ingest writes it,
# and hand-written chapters may use "***", "* * *", "---" or "#" on a line of
# their own. The parser turns it into a longer pause, never into speech.
SCENE_BREAK = "* * *"
_SCENE_BREAK_LINE = re.compile(r"^\s*(?:(?:\*\s*){3,}|-{3,}|#{1,3})\s*$")


def is_scene_break(line: str) -> bool:
    return bool(_SCENE_BREAK_LINE.match(line))


# Common English title / Latin abbreviations we must not expand into "Mr... Smith".
# The backward walk in _expand_period_keeping_abbrev includes embedded periods,
# so "i.e" and "e.g" are matched as 3-char tokens ending at the trailing period.
_ABBREV = frozenset([
    "Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "Rev", "Hon", "Prof",
    "Fr", "Sgt", "Lt", "Gen", "Col", "Cpl", "Pvt", "vs", "etc",
    "i.e", "e.g", "U.S", "U.K",
])


def _expand_period_keeping_abbrev(text: str) -> str:
    """Replace ". " with "... " except after common abbreviations."""
    result = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "." and i + 1 < n and text[i + 1] == " ":
            # Walk back to find the preceding word token.
            j = i
            while j > 0 and (text[j - 1].isalpha() or text[j - 1] == "."):
                j -= 1
            preceding = text[j:i]
            if preceding in _ABBREV:
                result.append(". ")
                i += 2
                continue
            result.append("... ")
            i += 2
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


# --- Numbers in words ---------------------------------------------------

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth",
            "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def number_words(n: int) -> str:
    """Cardinal number in words, the way a narrator reads it (0 to 999 999 999)."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10 - 2] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    for size, name in ((1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return number_words(n // size) + " " + name + ("" if rest == 0 else " " + number_words(rest))
    return str(n)


def ordinal_words(n: int) -> str:
    """Ordinal number in words: 5 -> "fifth", 23 -> "twenty third"."""
    head, _, last = number_words(n).rpartition(" ")
    if last in _ORDINAL:
        last = _ORDINAL[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head} {last}".strip()


# A regnal number: a capitalised name, then a Roman numeral from II to XXXIX.
# "I" is the pronoun and a lone "X" is more often a letter (Malcolm X), so
# neither is read as a number. Words that number things, not people, are
# left alone, as is anything in capitals (a heading: CHAPTER IV).
_ROMAN = {"I": 1, "V": 5, "X": 10}
_NOT_A_NAME = frozenset(
    "Chapter Part Book Volume Act Scene Section Appendix Canto Psalm Article Title "
    "War Phase Type Class Mark Level Stage Grade Group Model Series Apollo Saturn "
    "Vitamin Factor Schedule Episode Season Figure Table Plate Plan Agent Team Room "
    "Route Unit Zone Sector Gate Floor Platform Highway Fantasy Nexus The A An".split())
_REGNAL = re.compile(r"\b([A-Z][a-z]+)\s+(X{0,3}(?:IX|IV|V?I{0,3}))\b(?!\.[A-Za-z])")


def _roman_value(numeral: str) -> int:
    total = 0
    for ch, nxt in zip(numeral, numeral[1:] + " "):
        v = _ROMAN[ch]
        total += -v if _ROMAN.get(nxt, 0) > v else v
    return total


def expand_regnal(text: str, keep: Any = ()) -> str:
    """ "Ran Borune V." -> "Ran Borune the Fifth.": a TTS engine reads the
    numeral as a letter, and Whisper writes a spoken "the Fifth" back as "V",
    so both the text to speak and both sides of the check go through this.

    `keep` holds the user's respelling keys: a numeral, or a name with its
    numeral, that has a respelling of its own is left for that respelling."""
    kept = {str(k).lower() for k in keep}

    def repl(m: re.Match[str]) -> str:
        name, numeral = m.group(1), m.group(2)
        if numeral in ("", "I", "X") or name in _NOT_A_NAME:
            return m.group(0)
        if numeral.lower() in kept or f"{name} {numeral}".lower() in kept:
            return m.group(0)
        words = ordinal_words(_roman_value(numeral)).replace(" ", "-")
        return f"{name} the {words[0].upper()}{words[1:]}"
    return _REGNAL.sub(repl, text)


def fix_pronunciation(text: str, pronunciations: dict[str, str], regnal: bool = True) -> str:
    """Apply pronunciation overrides + general TTS-friendly punctuation fixes.

    Kokoro and most TTS engines benefit from:
      - em-dash → ", " (Kokoro doesn't pause on —)
      - "..." instead of "." for slightly longer pauses
      - removed thousands-separators in numbers
      - spelled-out unit abbreviations
    """
    # Regnal numbers first, while "V." still ends in its own full stop.
    if regnal:
        text = expand_regnal(text, pronunciations)
    # Em-dash and en-dash → comma pause
    text = text.replace("—", ", ").replace("–", ", ")
    # Lengthen periods slightly for clearer phrasing. Skip common title
    # abbreviations (Mr./Dr./etc.) so we don't produce "Mr... Smith".
    text = _expand_period_keeping_abbrev(text)
    # Symbols
    text = text.replace("~", "approximately ")
    # Common metric units (case-sensitive word boundary)
    text = re.sub(r"\bkm\b", "kilometers", text)
    text = re.sub(r"\bcm\b", "centimeters", text)
    text = re.sub(r"\bmm\b", "millimeters", text)
    text = re.sub(r"\bkg\b", "kilograms", text)
    # Strip thousands separators inside numbers (1,400 → 1400)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    # Apply user pronunciation map last (case-insensitive, whole-word only
    # so a rule like "Ra" → "Rah" doesn't mangle "parapet" into "paRahpet").
    for word, phonetic in pronunciations.items():
        pattern = rf"\b{re.escape(word)}\b"
        text = re.sub(pattern, phonetic, text, flags=re.IGNORECASE)
    return text


def pick_gap(
    seg: dict[str, Any],
    next_seg: dict[str, Any] | None,
    prev_seg: dict[str, Any] | None,
    gaps: dict[str, float],
) -> float:
    """Choose trailing silence duration based on segment context."""
    text = seg.get("text", "")
    seg_type = seg["type"]
    next_type = next_seg["type"] if next_seg else None
    prev_type = prev_seg["type"] if prev_seg else None

    # Short narration between dialogue = dialogue tag ("he said", "she muttered")
    if seg_type == "narration" and len(text) < 60:
        if next_type == "dialogue" and prev_type == "dialogue":
            return gaps["dialogue_tag"]
        if next_type == "dialogue":
            return gaps["dialogue_tag"]

    # Dialogue followed by short narration tag
    if seg_type == "dialogue" and next_seg:
        next_text = next_seg.get("text", "")
        if next_type == "narration" and len(next_text) < 60:
            return gaps["dialogue_tag"]

    # Same speaker continuing
    if seg_type == "dialogue" and next_type == "dialogue":
        if seg.get("character") == next_seg.get("character"):
            return gaps["dialogue_continuation"]
        return gaps["speaker_change"]

    # Narration → dialogue with different speaker than previous dialogue
    if seg_type == "narration" and next_type == "dialogue" and prev_type == "dialogue":
        if prev_seg.get("character") != next_seg.get("character"):
            return gaps["speaker_change"]

    # Long narration / paragraph-like blocks
    if seg_type == "narration" and len(text) > 200:
        return gaps["paragraph"]
    if seg_type == "narration" and (len(text) > 100 or text.endswith(".")):
        return gaps["narration"]

    return gaps["default"]


# --- Splitting long text ------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")


def _pack(parts: list[str], limit: int) -> list[str]:
    """Join neighbouring parts while the result stays within limit."""
    out: list[str] = []
    for part in parts:
        if out and len(out[-1]) + 1 + len(part) <= limit:
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


def split_for_tts(text: str, limit: int = 300) -> list[str]:
    """Split text into pieces of at most `limit` characters.

    Breaks at sentence ends first, inside an over-long sentence at commas,
    semicolons and colons, and between words only when nothing else fits.
    An engine with a fixed generation length cuts a longer piece off without
    saying so, which is why this exists. No character is dropped: joining
    the pieces with a space gives the text back (whitespace runs aside).
    """
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text] if text else []
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if len(sentence) <= limit:
            pieces.append(sentence)
            continue
        for clause in _pack(_CLAUSE_END.split(sentence), limit):
            if len(clause) <= limit:
                pieces.append(clause)
                continue
            words: list[str] = []
            for word in clause.split(" "):
                # A single word longer than the limit is cut hard.
                while len(word) > limit:
                    words.append(word[:limit])
                    word = word[limit:]
                words.append(word)
            pieces.extend(_pack(words, limit))
    return _pack([p for p in pieces if p], limit)
