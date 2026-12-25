"""Cast bootstrap: read a book and draft (or extend) its cast.yaml.

An LLM pass reads the chapter texts and lists the speaking characters with
their other names, gender, age and a short note. The script then gives every
character a Kokoro voice: the characters with the most lines get a voice of
their own, the rest share a small pool.

Series use: pass the cast file of the earlier books with --cast. Its entries
are kept exactly as they are (a voice never changes between books) and only
characters that are new in this book are added.

Pronunciations the model suggests for invented names are written under
`pronunciation_candidates`, which the renderer ignores. Move the ones that
are right into `pronunciations` (or the series lexicon) after listening.

Usage:
    audiobooker-cast BOOKDIR [BOOKDIR...] --out cast.yaml [--cast series.yaml]
                     [--main 12] [--narrator-voice am_michael] [--model ID]

BOOKDIR is the output directory of audiobooker-epub (book.yaml + chapters/).
Plain chapter .txt files are accepted too.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from audiobooker.api import LLMClient
from audiobooker.config import DEFAULT_KOKORO, DEFAULT_LLM, CastConfig
from audiobooker.parser import _parse_json_with_recovery

# Kokoro English voices, the better-sounding ones first. Voices the local
# voices file does not have are left out at run time.
MALE_VOICES = [
    "am_michael", "bm_george", "am_fenrir", "bm_fable", "am_puck", "bm_lewis",
    "am_onyx", "bm_daniel", "am_eric", "am_liam", "am_echo", "am_adam",
]
FEMALE_VOICES = [
    "af_heart", "af_bella", "bf_emma", "af_nicole", "af_aoede", "af_kore",
    "af_sarah", "bf_isabella", "af_nova", "af_sky", "af_alloy", "af_jessica",
    "af_river", "bf_alice", "bf_lily",
]

_SURVEY_SYSTEM = """You read a passage of a novel and list who SPEAKS in it, for casting an audiobook.

Return ONLY a JSON array, no markdown fences, no explanation. Two kinds of items:

{"kind": "character", "name": "...", "aliases": ["..."], "gender": "male|female|unknown", "age": "child|young|adult|old|unknown", "lines": 12, "notes": "..."}
{"kind": "word", "word": "...", "say": "..."}

Rules for characters:
- Only characters with at least one line of quoted speech in THIS passage.
- "name" is the name the narration uses most for that person in this passage.
- "aliases" are other names or titles the same person is called by in this passage. Only list one when the text makes it clear it is the same person.
- "lines" is the number of quoted speeches by that character in this passage.
- "notes" is one short phrase on voice and manner (for example "gruff old storyteller, dry humour").
- An unnamed speaker gets a short description as name ("Innkeeper", "Guard").

Rules for words:
- Invented names of people, places and peoples whose pronunciation is not obvious. "say" is a plain respelling a text-to-speech engine would read correctly (for example "Ctuchik" -> "Kuh-TOO-chik"). Skip ordinary English words and names."""

_MERGE_SYSTEM = """You get a list of speaking characters collected from the passages of one novel. The same person may appear several times under different names (a nickname, a title, a name revealed later).

Group the entries that are the same person. Return ONLY a JSON array, no markdown fences, no explanation:

[{"name": "...", "members": ["...", "..."], "gender": "male|female|unknown", "age": "child|young|adult|old|unknown", "notes": "..."}]

Rules:
- "members" lists every entry name from the input that belongs to this person, the chosen name included. Every input name must appear in exactly one group.
- Merge two entries only when you are sure they are the same person. When in doubt, keep them apart.
- "name": when one of the members is in the EXISTING CAST list, use that existing name exactly. Otherwise use the name the narration uses most.
- Generic unnamed speakers ("Guard", "Farmer") stay separate entries."""


# --- Reading the book ---------------------------------------------------


def collect_chapters(sources: list[str]) -> list[Path]:
    """Chapter text files of the given book directories or files, in order."""
    files: list[Path] = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            manifest = p / "book.yaml"
            if manifest.is_file():
                book = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
                for ch in book.get("chapters", []) or []:
                    if ch.get("text"):
                        files.append(p / ch["text"])
            else:
                files.extend(sorted((p / "chapters").glob("*.txt")) or sorted(p.glob("*.txt")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"not a book directory or chapter file: {src}")
    if not files:
        raise FileNotFoundError("no chapter text files found")
    return files


def _passages(text: str, target_words: int = 5000) -> list[str]:
    out, current, words = [], [], 0
    for para in text.split("\n\n"):
        current.append(para)
        words += len(para.split())
        if words >= target_words:
            out.append("\n\n".join(current))
            current, words = [], 0
    if current:
        out.append("\n\n".join(current))
    return out


# --- Survey and merge ---------------------------------------------------


def _key(name: str) -> str:
    return " ".join(str(name).lower().split())


def survey(client: LLMClient, files: list[Path], log=print) -> tuple[dict[str, dict], dict[str, str]]:
    """Ask the model who speaks in every passage. Returns (characters, words)."""
    characters: dict[str, dict] = {}
    words: dict[str, str] = {}
    for n, path in enumerate(files, 1):
        text = path.read_text(encoding="utf-8")
        for passage in _passages(text):
            try:
                items = _parse_json_with_recovery(client.chat(_SURVEY_SYSTEM, passage))
            except Exception as e:  # noqa: BLE001
                # A passage the survey misses only costs a few speakers, who
                # then show up in the QA report as not in the cast.
                log(f"  WARNING: cast survey skipped a passage of {path.name}: {e}")
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("kind") == "word" and item.get("word") and item.get("say"):
                    words.setdefault(str(item["word"]), str(item["say"]))
                elif item.get("name"):
                    k = _key(item["name"])
                    entry = characters.setdefault(k, {
                        "name": str(item["name"]).strip(), "aliases": set(),
                        "genders": [], "ages": [], "lines": 0, "notes": "",
                    })
                    entry["aliases"].update(
                        str(a).strip() for a in item.get("aliases") or [] if str(a).strip()
                    )
                    entry["genders"].append(str(item.get("gender") or "unknown"))
                    entry["ages"].append(str(item.get("age") or "unknown"))
                    try:
                        entry["lines"] += int(item.get("lines") or 1)
                    except (TypeError, ValueError):
                        entry["lines"] += 1
                    note = str(item.get("notes") or "")
                    if len(note) > len(entry["notes"]):
                        entry["notes"] = note
        log(f"  Cast survey: {n}/{len(files)} chapters, {len(characters)} names so far")
    return characters, words


def _most(values: list[str]) -> str:
    known = [v for v in values if v and v != "unknown"]
    return max(set(known), key=known.count) if known else "unknown"


def merge_people(
    client: LLMClient,
    characters: dict[str, dict],
    existing: dict[str, list[str]],
    log=print,
) -> list[dict[str, Any]]:
    """Fold entries that are the same person into one, with the model's help.

    existing: cast names of the earlier books -> their aliases.
    """
    listing = [
        {"name": c["name"], "aliases": sorted(c["aliases"]), "lines": c["lines"],
         "notes": c["notes"]}
        for c in characters.values()
    ]
    prompt = (
        "EXISTING CAST (name [aliases]):\n"
        + ("\n".join(f"- {n} [{', '.join(a)}]" for n, a in existing.items()) or "(none)")
        + "\n\nENTRIES:\n" + json.dumps(listing, ensure_ascii=False, indent=1)
    )
    groups: list[dict] = []
    try:
        groups = [g for g in _parse_json_with_recovery(client.chat(_MERGE_SYSTEM, prompt))
                  if isinstance(g, dict) and g.get("name")]
    except Exception as e:  # noqa: BLE001
        log(f"  WARNING: merging names failed ({e}); every name stays its own entry")

    people: list[dict[str, Any]] = []
    used: set[str] = set()
    for g in groups:
        members = [characters[_key(m)] for m in [g["name"]] + list(g.get("members") or [])
                   if _key(m) in characters and _key(m) not in used]
        seen = set()
        members = [m for m in members if not (_key(m["name"]) in seen or seen.add(_key(m["name"])))]
        if not members:
            continue
        used.update(_key(m["name"]) for m in members)
        name = str(g["name"]).strip()
        aliases = set()
        for m in members:
            aliases.add(m["name"])
            aliases.update(m["aliases"])
        aliases = {a for a in aliases if _key(a) != _key(name)}
        people.append({
            "name": name,
            "aliases": sorted(aliases),
            "gender": g.get("gender") if g.get("gender") in ("male", "female")
            else _most(sum((m["genders"] for m in members), [])),
            "age": g.get("age") or _most(sum((m["ages"] for m in members), [])),
            "lines": sum(m["lines"] for m in members),
            "notes": str(g.get("notes") or max((m["notes"] for m in members), key=len)),
        })
    for k, c in characters.items():
        if k in used:
            continue
        people.append({
            "name": c["name"], "aliases": sorted(c["aliases"]),
            "gender": _most(c["genders"]), "age": _most(c["ages"]),
            "lines": c["lines"], "notes": c["notes"],
        })
    people.sort(key=lambda p: -p["lines"])
    return people


# --- Voices -------------------------------------------------------------


def available_voices(voices_path: str | None) -> set[str] | None:
    """Voice names in the Kokoro voices file, or None when it cannot be read."""
    try:
        import numpy as np

        return set(np.load(voices_path or DEFAULT_KOKORO["voices"]).keys())
    except Exception:  # noqa: BLE001
        return None


def assign_voices(
    people: list[dict[str, Any]],
    taken: set[str],
    *,
    main: int = 12,
    have: set[str] | None = None,
) -> None:
    """Give every person a "kokoro_voice".

    The `main` people with the most lines get a voice nobody else has while
    such voices last. Everyone after that takes turns over the voices that do
    not belong to the leading half of them.
    """
    pools = {
        "male": [v for v in MALE_VOICES if have is None or v in have],
        "female": [v for v in FEMALE_VOICES if have is None or v in have],
    }
    used = set(taken)
    stars: set[str] = set()
    turn = {"male": 0, "female": 0}
    for rank, person in enumerate(people):
        gender = person["gender"] if person["gender"] in pools else "male"
        pool = pools[gender]
        if not pool:
            continue
        free = [v for v in pool if v not in used]
        if rank < main and free:
            person["kokoro_voice"] = free[0]
            used.add(free[0])
            if rank < max(1, main // 2):
                stars.add(free[0])
        else:
            # Small parts take turns over every voice the leads do not have,
            # so two minor characters in one scene rarely sound the same.
            shared = [v for v in pool if v not in stars and v not in taken] or free or pool
            person["kokoro_voice"] = shared[turn[gender] % len(shared)]
            turn[gender] += 1


# --- Writing ------------------------------------------------------------


def _clean_aliases(raw: list[Any]) -> list[str]:
    """Names from a hand-written list: "A / B (why)" becomes A and B.

    Only capitalised names are kept. A description ("the old man") or a form
    of address ("my rabbit") fits more than one person over a book, so it is
    left to the reader of each scene.
    """
    out: list[str] = []
    for item in raw:
        for part in re.sub(r"\([^)]*\)", "", str(item)).split(" / "):
            name = part.strip(" ,;")
            if name and name[0].isupper() and name not in out:
                out.append(name)
    return out


_LINE_BANDS = {"1-5": 3, "5-20": 12, "20-100": 60, "100+": 150}


def _drop_shared_aliases(people: list[dict[str, Any]]) -> None:
    """A name two characters are both called ("the king", "cousin") tells
    nobody apart, so neither keeps it."""
    owners: dict[str, int] = {}
    for person in people:
        for a in {_key(x) for x in [person["name"]] + person["aliases"]}:
            owners[a] = owners.get(a, 0) + 1
    for person in people:
        person["aliases"] = [a for a in person["aliases"] if owners[_key(a)] == 1]


def load_characters(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Read a character list someone (a person or an assistant that read the
    book) wrote by hand, in place of the model survey.

    The file has `characters:` (name, aliases, gender, age, lines, notes) and
    optionally `pronunciations:` as a mapping or a list of {word, say}.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    people = []
    for c in data.get("characters") or []:
        if not isinstance(c, dict) or not str(c.get("name") or "").strip():
            continue
        lines = c.get("lines_approx", c.get("lines", 0))
        if not isinstance(lines, int):
            digits = re.findall(r"\d+", str(lines))
            lines = _LINE_BANDS.get(str(lines).strip(), int(digits[0]) if digits else 0)
        gender = str(c.get("gender") or "unknown").strip().lower()
        people.append({
            "name": str(c["name"]).strip(),
            "aliases": _clean_aliases(c.get("aliases") or []),
            "gender": gender if gender in ("male", "female") else "unknown",
            "age": str(c.get("age") or "unknown").strip().lower(),
            "lines": lines,
            "notes": str(c.get("notes") or "").strip(),
        })
    people.sort(key=lambda x: -x["lines"])
    _drop_shared_aliases(people)
    words: dict[str, str] = {}

    def gather(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                gather(item)
        elif isinstance(node, dict):
            if "word" in node and ("say" in node or "respelling" in node):
                words[str(node["word"])] = str(node.get("say") or node.get("respelling"))
                return
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    gather(v)
                elif k != "note" and v:
                    words[str(k)] = str(v)

    gather(data.get("pronunciations") or {})
    return people, words


def build_cast(
    client: LLMClient | None,
    sources: list[str],
    out_path: str | Path,
    *,
    base_cast: str | Path | None = None,
    main: int = 12,
    narrator_voice: str = "am_michael",
    characters_file: str | Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Draft a cast file from the books in `sources`, or add to an existing one.

    Returns {"added": [...], "kept": int, "path": Path}.
    """
    out_path = Path(out_path)
    base = Path(base_cast) if base_cast else (out_path if out_path.is_file() else None)
    data: dict[str, Any] = {}
    if base and base.is_file():
        data = yaml.safe_load(base.read_text(encoding="utf-8")) or {}
    cast: dict[str, Any] = data.get("cast") or {}

    existing = {
        n: [str(a) for a in (v or {}).get("aliases") or []]
        for n, v in cast.items() if n != "narrator" and not n.startswith("_")
    }
    if characters_file:
        people, words = load_characters(characters_file)
        log(f"Cast from the character list {characters_file}: {len(people)} characters, no model call")
    else:
        files = collect_chapters(sources)
        log(f"Cast survey over {len(files)} chapters with {client.model}...")
        characters, words = survey(client, files, log=log)
        people = merge_people(client, characters, existing, log=log)
        _drop_shared_aliases(people)

    known = {_key(n): n for n in existing}
    for n, aliases in existing.items():
        for a in aliases:
            known.setdefault(_key(a), n)

    new_people = []
    for person in people:
        name = person["name"]
        if _key(name) == "narrator" or name.startswith("_"):
            # These entries are the cast file's own; a speaker the survey
            # calls by such a name must not replace one.
            log(f"  Cast: the surveyed speaker {name!r} is left out, the name is reserved")
            continue
        match = known.get(_key(person["name"])) or next(
            (known[_key(a)] for a in person["aliases"] if _key(a) in known), None
        )
        if match:
            # Same person as an earlier book: only new aliases are added.
            entry = cast[match]
            have_aliases = {_key(a) for a in entry.get("aliases") or []} | {_key(match)}
            extra = [a for a in [person["name"]] + person["aliases"] if _key(a) not in have_aliases]
            if extra:
                entry["aliases"] = list(entry.get("aliases") or []) + extra
        else:
            new_people.append(person)

    if "narrator" not in cast:
        cast = {"narrator": {"kokoro_voice": narrator_voice, "speed": 1.0}, **cast}
    taken = {str(v.get("kokoro_voice")) for v in cast.values() if isinstance(v, dict)}
    kokoro_voices = (data.get("kokoro") or {}).get("voices")
    assign_voices(new_people, taken, main=main, have=available_voices(kokoro_voices))

    for person in new_people:
        entry: dict[str, Any] = {}
        if person.get("kokoro_voice"):
            entry["kokoro_voice"] = person["kokoro_voice"]
        if person["gender"] in ("male", "female"):
            entry["gender"] = person["gender"]
        if person["aliases"]:
            entry["aliases"] = person["aliases"]
        entry["lines"] = person["lines"]
        note = ", ".join(x for x in (person["age"] if person["age"] != "unknown" else "",
                                     person["notes"]) if x)
        if note:
            entry["notes"] = note
        cast[person["name"]] = entry
    cast.setdefault("_male_fallback", {"kokoro_voice": "am_liam"})
    cast.setdefault("_female_fallback", {"kokoro_voice": "af_jessica"})

    data["cast"] = cast
    data.setdefault("engine_defaults", {}).setdefault("llm", {}).setdefault(
        "model", DEFAULT_LLM["model"]
    )
    data.setdefault("pronunciations", {})
    candidates = data.get("pronunciation_candidates") or {}
    active = {_key(w) for w in data["pronunciations"]}
    for word, say in words.items():
        if _key(word) not in active:
            candidates.setdefault(word, say)
    if candidates:
        data["pronunciation_candidates"] = dict(sorted(candidates.items()))

    if out_path.is_file():
        shutil.copy2(out_path, out_path.with_suffix(out_path.suffix + ".bak"))
    header = (
        "# Cast drafted by audiobooker-cast. Review before rendering:\n"
        "#   - voices: the characters with the most lines have a voice of their own\n"
        "#   - aliases: every name one character goes by must be listed with them\n"
        "#   - pronunciation_candidates is NOT used; move the right ones into\n"
        "#     pronunciations after a test listen\n"
        "#   - lines and notes are for the reader, the renderer ignores them\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )
    return {"added": [p["name"] for p in new_people], "kept": len(existing), "path": out_path}


def main():
    ap = argparse.ArgumentParser(description="Draft or extend a cast.yaml from a book's text")
    ap.add_argument("--characters", help="A character list written by hand (YAML) to use in "
                    "place of the model survey; no API call is made")
    ap.add_argument("sources", nargs="*", help="Book directories (from audiobooker-epub) or chapter files")
    ap.add_argument("--out", required=True, help="Cast file to write")
    ap.add_argument("--cast", help="Existing cast file to extend (a series cast); its entries are kept")
    ap.add_argument("--main", type=int, default=12,
                    help="How many characters get a voice of their own (default 12)")
    ap.add_argument("--narrator-voice", default="am_michael", help="Kokoro voice of the narrator")
    ap.add_argument("--model", help="LLM model, overriding the default")
    args = ap.parse_args()

    if not args.characters and not args.sources:
        ap.error("give the book directories, or --characters FILE")
    cfg = CastConfig()
    if args.cast and Path(args.cast).is_file():
        raw = yaml.safe_load(Path(args.cast).read_text(encoding="utf-8")) or {}
        cfg.llm.update((raw.get("engine_defaults") or {}).get("llm") or {})
    client = None if args.characters else LLMClient(
        base_url=cfg.llm["base_url"], model=args.model or cfg.llm["model"],
        api_key=cfg.get_api_key("llm"), compat=cfg.llm.get("compat", "anthropic"),
        max_tokens=int(cfg.llm.get("max_tokens", 16384)), effort=cfg.llm.get("effort"),
    )
    try:
        result = build_cast(client, args.sources, args.out, base_cast=args.cast,
                            main=args.main, narrator_voice=args.narrator_voice,
                            characters_file=args.characters)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {result['path']}: {len(result['added'])} characters added, "
          f"{result['kept']} kept from before")
    if client:
        print(f"LLM usage: {client.usage['input_tokens']} input, "
              f"{client.usage['output_tokens']} output tokens in {client.usage['calls']} calls")


if __name__ == "__main__":
    main()
