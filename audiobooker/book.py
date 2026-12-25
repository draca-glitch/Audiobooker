"""Whole-book run: EPUB in, one M4B with chapter marks out.

Stages, each resumable. A rerun of the same command picks up where the last
one stopped:

  1. ingest   EPUB -> chapters/*.txt + book.yaml           (audiobooker-epub)
  2. cast     draft cast.yaml when there is none           (audiobooker-cast)
  3. parse    every chapter -> segments/NNN.json, plus qa-report.md
  4. render   every chapter -> audio/NNN.m4b (per-segment cache underneath)
  5. assemble one M4B: chapter marks, cover, tags

A chapter that cannot be parsed or rendered fails alone. The run goes on
with the other chapters, reports the failures and skips the final assemble.

While rendering, a file named PAUSE in the work directory holds the run
until it is removed (`touch DIR/PAUSE`, `rm DIR/PAUSE`).

Usage:
    audiobooker-book book.epub --workdir DIR [--cast cast.yaml]
                     [--output book.m4b] [--chapters 1-3]
                     [--stop-after ingest|cast|parse] [--dry-run]
                     [--reparse 14] [--update-cast] [--nice] [--threads N]
                     [--model ID] [--aac-profile he --bitrate 80k --ffmpeg PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from audiobooker import __version__, label
from audiobooker.tts import WorkerDown
from audiobooker.assemble import AssembleError, assemble_book
from audiobooker.castgen import build_cast
from audiobooker.config import CastConfig, load_cast
from audiobooker.epub import _int_set, ingest
from audiobooker.gen import (
    add_output_args,
    apply_output_args,
    encoder_problem,
    make_chatterbox,
    make_verifier,
    make_engines,
    make_fallback_client,
    make_llm_client,
    parse_with_cast,
    render_chapter_audio,
)
from audiobooker.parser import _alnum_len, chunk_text

# USD per million tokens (input, output), Anthropic list prices as of
# 2026-11. Only used for the estimate that --dry-run prints.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


_NARRATOR_TAGS = {"kokoro": "Audiobooker (Kokoro)", "chatterbox": "Audiobooker (Chatterbox)"}


class Log:
    """Timestamped lines to the terminal and to a file."""

    def __init__(self, path: Path | None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def parse_chapter_selection(spec: str | None, count: int) -> list[int]:
    """"1-3,7" -> [1, 2, 3, 7]. No spec means every chapter."""
    if not spec:
        return list(range(1, count + 1))
    picked: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError(f"bad chapter selection {part!r} (use 3 or 1-3)")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        picked.update(range(lo, hi + 1))
    out = sorted(n for n in picked if 1 <= n <= count)
    if not out:
        raise ValueError(f"chapter selection {spec!r} matches none of the {count} chapters")
    return out


def _fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    return f"{h} h {rem // 60:02d} min" if h else f"{rem // 60} min"


# --- Estimate -----------------------------------------------------------


def estimate(texts: list[str], chunk_words: int, with_cast_survey: bool) -> dict[str, Any]:
    """Rough size of the job: words, parser calls, tokens, listening time."""
    words = sum(len(t.split()) for t in texts)
    chunks = sum(len(chunk_text(t, chunk_words)) for t in texts)
    # About 1.4 tokens per word of prose, plus the instructions and the
    # context excerpt that go with every call.
    tokens_in = int(words * 1.4) + chunks * 1300
    # The answer repeats the text inside JSON, and the model thinks first.
    tokens_out = int(words * 1.4 * 1.6) + chunks * 600
    if with_cast_survey:
        tokens_in += int(words * 1.4) + (words // 5000 + 1) * 500
        tokens_out += (words // 5000 + 1) * 1500
    return {
        "words": words, "chunks": chunks, "tokens_in": tokens_in, "tokens_out": tokens_out,
        "audio_seconds": words / 155 * 60,
    }


def print_estimate(est: dict[str, Any], model: str, log: Log) -> None:
    log(f"Estimate: {est['words']} words in {est['chunks']} parser calls, "
        f"about {_fmt_duration(est['audio_seconds'])} of audio")
    log(f"  Parser tokens, roughly: {est['tokens_in']:,} in, {est['tokens_out']:,} out "
        f"(output depends on how much the model thinks)")
    for name, (p_in, p_out) in PRICES.items():
        cost = est["tokens_in"] / 1e6 * p_in + est["tokens_out"] / 1e6 * p_out
        mark = "  <- selected" if name == model else ""
        log(f"  {name}: about ${cost:.2f}{mark}")
    if model not in PRICES:
        log(f"  {model}: no list price known here")


# --- QA report ----------------------------------------------------------


def chapter_qa(text: str, segments: list[dict[str, Any]], cfg: CastConfig) -> dict[str, Any]:
    speakers: dict[str, int] = {}
    outside: dict[str, dict[str, Any]] = {}
    unattributed = 0
    for seg in segments:
        if seg.get("type") != "dialogue":
            continue
        raw = str(seg.get("character") or "").strip()
        if not raw or raw.lower() in ("unknown", "unnamed", "none", "?"):
            unattributed += 1
            raw = raw or "Unknown"
        name = cfg.canonical(raw)
        speakers[name] = speakers.get(name, 0) + 1
        if name not in cfg.cast:
            entry = outside.setdefault(name, {"lines": 0, "sample": str(seg.get("text", ""))[:90],
                                              "gender": seg.get("gender")})
            entry["lines"] += 1
    src = _alnum_len(text)
    got = sum(_alnum_len(str(s.get("text") or "")) for s in segments)
    return {
        "segments": len(segments),
        "speakers": dict(sorted(speakers.items(), key=lambda kv: -kv[1])),
        "not_in_cast": outside,
        "unattributed": unattributed,
        "coverage": round(got / src, 3) if src else 1.0,
    }


def write_qa_report(path: Path, rows: list[dict[str, Any]], failed: dict[int, str]) -> None:
    lines = ["# Speaker attribution report", ""]
    book_outside: dict[str, dict[str, Any]] = {}
    for row in rows:
        for name, info in row["qa"]["not_in_cast"].items():
            agg = book_outside.setdefault(name, {"lines": 0, "sample": info["sample"],
                                                 "gender": info.get("gender"), "chapters": []})
            agg["lines"] += info["lines"]
            agg["chapters"].append(row["n"])
    if failed:
        lines += ["## Chapters that failed to parse", ""]
        lines += [f"- Chapter {n}: {err}" for n, err in sorted(failed.items())]
        lines.append("")
    lines += ["## Speakers not in the cast (they get the fallback voice of their gender)", ""]
    if book_outside:
        lines += ["| Speaker | Lines | Gender | Chapters | First line |", "|---|---|---|---|---|"]
        for name, info in sorted(book_outside.items(), key=lambda kv: -kv[1]["lines"]):
            chapters = ", ".join(str(c) for c in info["chapters"][:8])
            sample = str(info["sample"]).replace("|", "/")
            lines.append(f"| {name} | {info['lines']} | {info.get('gender') or ''} | {chapters} | {sample} |")
    else:
        lines.append("None.")
    lines += ["", "## Per chapter", ""]
    for row in rows:
        qa = row["qa"]
        lines.append(f"### {row['n']}. {row['title']}")
        lines.append(f"- {qa['segments']} segments, text coverage {qa['coverage']:.0%}, "
                     f"{qa['unattributed']} lines with no speaker")
        top = ", ".join(f"{n} {c}" for n, c in list(qa["speakers"].items())[:12])
        lines.append(f"- Lines by speaker: {top or 'no dialogue'}")
        diffs = row.get("differences") or []
        if diffs:
            lines.append(f"- The two readings disagree on {len(diffs)} quotes "
                         "(the first reading is used):")
            lines += [f"  - quote {d['quote']}, paragraph {d['paragraph']}: {d['first']} / "
                      f"{d['second']}: \"{d['text']}\"" for d in diffs]
        if row.get("named"):
            lines.append(f"- {len(row['named'])} labels differ from the speaker the text "
                         "names beside the quote:")
        for d in row.get("named") or []:
            lines.append(f"  - quote {d['quote']}, paragraph {d['paragraph']}: labelled "
                         f"{d['labelled'] or '(none)'}, but the text beside it names "
                         f"{d['named']}: \"{d['text']}\"")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --- The run ------------------------------------------------------------


def _cast_for_readers(cfg: CastConfig) -> list[dict[str, Any]]:
    return [{"name": n, "gender": cfg.cast[n].gender, "aliases": cfg.cast[n].aliases,
             "notes": cfg.cast[n].notes} for n in cfg.character_names()]


LABEL_SYSTEM = ("You attribute the quoted speech of a novel to its speakers. "
                "You answer with one JSON object and nothing else.")


def label_chapter(n: int, title: str, text: str, cfg: CastConfig, labels_dir: Path,
                  mode: str, client_for, previous_tail: str, log: Log) -> tuple[list, list, list]:
    """Segments for one chapter by the label method.

    Writes NNN.task.md. In "external" mode NNN.labels.json must already be
    there; in "labels" mode a missing one is asked of the model. Returns
    (segments, differences from a second reading if one exists, quotes whose
    label differs from the speaker the narration names beside them).
    """
    paras = label.split_chapter(text)
    task = label.build_task(title, paras, _cast_for_readers(cfg), previous_tail)
    (labels_dir / f"{n:03d}.task.md").write_text(task, encoding="utf-8")
    answer_path = labels_dir / f"{n:03d}.labels.json"
    pauses = {"scene_break_pause": float(cfg.parser.get("scene_break_pause", 2.5)),
              "title_pause": float(cfg.parser.get("title_pause", 1.2))}
    if answer_path.is_file():
        try:
            answer = label.parse_labels_text(answer_path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise label.LabelError([f"{answer_path.name} cannot be used: {e}"]) from e
        segments = label.apply_labels(paras, answer, cfg.canonical, **pauses)
    elif mode == "external":
        raise FileNotFoundError(
            f"no labels yet: read labels/{n:03d}.task.md and write labels/{answer_path.name}")
    else:
        client = client_for()
        clients = [client] + ([c for c in [make_fallback_client(cfg, client)] if c])
        errors = []
        segments = None
        for c in clients:
            log(f"  asking {c.model} who speaks in chapter {n}")
            try:
                answer = label.parse_labels_text(c.chat(LABEL_SYSTEM, task))
                segments = label.apply_labels(paras, answer, cfg.canonical, **pauses)
            except Exception as e:  # noqa: BLE001
                # A cut-off answer or an HTTP error fails this model only.
                errors.append(f"{c.model}: {e.__class__.__name__}: {e}")
                continue
            answer_path.write_text(json.dumps(answer, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
            break
        if segments is None:
            raise label.LabelError(errors)
    second = labels_dir / f"{n:03d}.labels.b.json"
    differences = []
    if second.is_file():
        try:
            differences = label.compare_labels(
                paras, answer, label.parse_labels_text(second.read_text(encoding="utf-8")),
                cfg.canonical)
        except ValueError as e:
            differences = [{"quote": 0, "paragraph": 0, "first": "", "second": "",
                            "text": f"{second.name} could not be read: {e}"}]
    names = {n: n for n in cfg.character_names()}
    for n in cfg.character_names():
        for alias in cfg.cast[n].aliases:
            names.setdefault(str(alias), n)
    return segments, differences, label.named_speaker_conflicts(paras, answer, names)


def _md5(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.md5(blob).hexdigest()


def run(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log = Log(Path(args.log) if args.log else workdir / "run.log")
    log(f"audiobooker-book {__version__}, work directory {workdir}")

    if args.nice:
        try:
            os.nice(19)
        except (OSError, AttributeError):  # no os.nice on Windows
            log("--nice does nothing on this system; set the priority in the Task Manager")
        else:
            ionice = shutil.which("ionice") if os.name == "posix" else None
            if ionice:
                subprocess.run([ionice, "-c3", "-p", str(os.getpid())], capture_output=True)
            log("Running at the lowest CPU and disk priority")

    # 1. Ingest
    manifest_path = workdir / "book.yaml"
    if args.epub and (args.reingest or not manifest_path.is_file()):
        if not Path(args.epub).is_file():
            log(f"ERROR: EPUB not found: {args.epub}")
            return 1
        book = ingest(
            args.epub, workdir, parts=args.parts, min_words=args.min_words,
            force_skip=_int_set(args.skip), force_include=_int_set(args.include),
        )
        log(f"Ingested {book['title']!r}: {len(book['chapters'])} chapters, "
            f"{sum(c['words'] for c in book['chapters'])} words "
            f"(what was skipped: {workdir / 'ingest-manifest.yaml'})")
    if not manifest_path.is_file():
        log("ERROR: no book.yaml in the work directory; pass an EPUB to ingest")
        return 1
    book = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    chapters = book.get("chapters") or []
    for ch in chapters:
        if not ch.get("text") or not (workdir / ch["text"]).is_file():
            log(f"ERROR: chapter text missing for {ch.get('title')!r}: {ch.get('text')}")
            return 1
    try:
        selected = parse_chapter_selection(args.chapters, len(chapters))
    except ValueError as e:
        log(f"ERROR: {e}")
        return 1
    texts = {n: (workdir / chapters[n - 1]["text"]).read_text(encoding="utf-8") for n in selected}
    all_texts = [(workdir / c["text"]).read_text(encoding="utf-8") for c in chapters]
    profile = label.style_profile(all_texts)
    (workdir / "style-report.md").write_text(label.profile_markdown(profile), encoding="utf-8")
    log(f"Speech style: {profile['dialogue_share']:.0%} of the words are quoted speech, "
        f"{profile['quotes']} quotes, {profile['broken']} paragraphs with damaged quoting; "
        f"label method fits: {'yes' if profile['fits_labels'] else 'NO'} "
        f"({workdir / 'style-report.md'})")
    if args.parser != "api" and not profile["fits_labels"]:
        log("ERROR: this book does not suit --parser " + args.parser + ": "
            + "; ".join(profile["reasons"]) + ". Use --parser api for it.")
        return 1
    if args.stop_after == "ingest":
        log("Stopped after ingest, as asked")
        return 0

    cast_path = Path(args.cast) if args.cast else workdir / "cast.yaml"
    need_cast = not cast_path.is_file() or args.update_cast

    if args.dry_run and args.parser == "external":
        words = sum(len(t.split()) for t in texts.values())
        log(f"Estimate: {words} words, about {_fmt_duration(words / 155 * 60)} of audio")
        log("  --parser external: 0 LLM tokens, the labels come from files")
        log("Dry run: nothing was sent to a model, nothing rendered")
        return 0
    if args.dry_run and args.parser == "labels":
        words = sum(len(t.split()) for t in texts.values())
        tokens_in = int(words * 1.5) + len(texts) * 2500
        tokens_out = profile["quotes"] * 14 + len(texts) * 3000
        log(f"Estimate: {words} words in {len(texts)} label calls, "
            f"about {_fmt_duration(words / 155 * 60)} of audio")
        log(f"  Tokens, roughly: {tokens_in:,} in, {tokens_out:,} out (plus the cast survey "
            "if there is no cast file)")
        for name, (p_in, p_out) in PRICES.items():
            log(f"  {name}: about ${tokens_in / 1e6 * p_in + tokens_out / 1e6 * p_out:.2f}")
        log("Dry run: nothing was sent to the model, nothing rendered")
        return 0
    if args.dry_run:
        model = args.model
        chunk_words = 1200
        if cast_path.is_file():
            cfg = load_cast(cast_path)
            apply_output_args(cfg, args)
            model, chunk_words = cfg.llm["model"], int(cfg.parser["chunk_words"])
        model = model or os.environ.get("AUDIOBOOKER_LLM_MODEL") or CastConfig().llm["model"]
        print_estimate(estimate(list(texts.values()), chunk_words, need_cast), model, log)
        log("Dry run: nothing was sent to the model, nothing rendered")
        return 0

    # 2. Cast
    characters_file = workdir / "characters.yaml"
    if need_cast and characters_file.is_file():
        result = build_cast(None, [], cast_path, narrator_voice=args.narrator_voice,
                            main=args.main, characters_file=characters_file, log=log)
        log(f"Cast file {cast_path}: {len(result['added'])} characters added, "
            f"{result['kept']} kept. Review it before a long render.")
    elif need_cast and args.parser == "external":
        log(f"ERROR: --parser external makes no model call, so the cast cannot be drafted. "
            f"Write {characters_file} (see docs/labels.md) or give --cast.")
        return 1
    elif need_cast:
        base = CastConfig()
        if cast_path.is_file():
            base = load_cast(cast_path)
        apply_output_args(base, args)
        client = make_llm_client(base)
        result = build_cast(client, [str(workdir)], cast_path,
                            narrator_voice=args.narrator_voice, main=args.main, log=log)
        log(f"Cast file {cast_path}: {len(result['added'])} characters added, "
            f"{result['kept']} kept. Review it before a long render.")
        log(f"Cast survey usage: {client.usage['input_tokens']:,} input, "
            f"{client.usage['output_tokens']:,} output tokens in {client.usage['calls']} calls")
    cfg = load_cast(cast_path)
    apply_output_args(cfg, args)
    problem = encoder_problem(cfg.output)
    if problem:
        log(f"ERROR: {problem}")
        return 1
    if args.stop_after == "cast":
        log("Stopped after the cast step, as asked")
        return 0

    # 3. Parse
    seg_dir = workdir / "segments"
    seg_dir.mkdir(exist_ok=True)
    reparse = _int_set(args.reparse)
    known = [(n, cfg.cast[n].aliases) for n in cfg.character_names()]
    client = None
    parsed: dict[int, list[dict[str, Any]]] = {}
    failed: dict[int, str] = {}
    qa_rows = []
    labels_dir = workdir / "labels"
    differences: dict[int, list] = {}
    named: dict[int, list] = {}
    if args.parser != "api":
        labels_dir.mkdir(exist_ok=True)

        def client_for():
            nonlocal client
            if client is None:
                client = make_llm_client(cfg)
            return client

        for n in selected:
            title = chapters[n - 1]["title"]
            tail = " ".join(all_texts[n - 2].split()[-150:]) if n > 1 else ""
            try:
                parsed[n], differences[n], named[n] = label_chapter(
                    n, title, texts[n], cfg, labels_dir, args.parser, client_for, tail, log)
            except (label.LabelError, FileNotFoundError) as e:
                failed[n] = str(e)
                log(f"  chapter {n} ({title}): {failed[n]}")
                continue
            except Exception as e:  # noqa: BLE001
                failed[n] = f"{e.__class__.__name__}: {e}"
                log(f"  FAILED chapter {n} ({title}): {failed[n]}")
                continue
            (seg_dir / f"{n:03d}.json").write_text(
                json.dumps({"key": "labels", "title": title, "segments": parsed[n]},
                           indent=1, ensure_ascii=False), encoding="utf-8")
            qa = chapter_qa(texts[n], parsed[n], cfg)
            qa_rows.append({"n": n, "title": title, "qa": qa, "differences": differences[n],
                            "named": named[n]})
            top = ", ".join(f"{k} {v}" for k, v in list(qa["speakers"].items())[:8])
            log(f"  chapter {n} ({title}): labels fit, every word kept. {top}"
                + (f". Two readings differ on {len(differences[n])} quotes"
                   if differences[n] else "")
                + (f". {len(named[n])} labels differ from the speaker the text names"
                   if named[n] else ""))
        waiting = [n for n, why in failed.items() if why.startswith("no labels yet")]
        if waiting:
            log(f"{len(waiting)} chapters wait for labels. The task files are in {labels_dir}; "
                "the answer format is at the top of each.")
    # ElevenLabs acts on the "delivery" hint of a segment, so the parser is
    # asked for it when that engine will speak.
    parse_engine = "elevenlabs" if args.engine in ("elevenlabs", "hybrid") else "kokoro"
    for n in selected if args.parser == "api" else []:
        title = chapters[n - 1]["title"]
        # Each of these is added to the key only where it changes the parse,
        # so segments parsed before stay valid.
        base = [texts[n], known, cfg.features, cfg.parser,
                *(["speech not in double quotes"]
                  if profile["speech_not_in_double_quotes"] else [])]
        with_delivery = _md5(*base, "delivery")
        key = with_delivery if parse_engine == "elevenlabs" else _md5(*base)
        seg_path = seg_dir / f"{n:03d}.json"
        cached = None
        if seg_path.is_file() and n not in reparse:
            try:
                cached = json.loads(seg_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                cached = None
        # Segments that carry delivery hints serve the other engines too.
        if cached and cached.get("key") in (key, with_delivery):
            parsed[n] = cached["segments"]
        else:
            if client is None:
                client = make_llm_client(cfg)
            log(f"Parsing chapter {n}/{len(chapters)}: {title} "
                f"({len(texts[n].split())} words, {client.model})")
            try:
                parsed[n] = parse_with_cast(texts[n], cfg, client, parse_engine, style=profile)
            except Exception as e:  # noqa: BLE001
                failed[n] = f"{e.__class__.__name__}: {e}"
                log(f"  FAILED chapter {n}: {failed[n]}")
                continue
            tmp = seg_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"key": key, "title": title, "segments": parsed[n]},
                                      indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, seg_path)
        qa_rows.append({"n": n, "title": title, "qa": chapter_qa(texts[n], parsed[n], cfg)})
    if client is not None:
        log(f"Parser usage: {client.usage['input_tokens']:,} input, "
            f"{client.usage['output_tokens']:,} output tokens in {client.usage['calls']} calls")
    qa_path = workdir / "qa-report.md"
    write_qa_report(qa_path, qa_rows, failed)
    outside = {name for row in qa_rows for name in row["qa"]["not_in_cast"]}
    log(f"Parsed {len(parsed)}/{len(selected)} chapters; {len(outside)} speakers are not "
        f"in the cast. Report: {qa_path}")
    if args.stop_after == "parse":
        log("Stopped after parsing, as asked")
        return 1 if failed else 0

    # 4. Render
    audio_dir = workdir / "audio"
    audio_dir.mkdir(exist_ok=True)
    cast_bytes = cast_path.read_bytes()
    chatterbox = make_chatterbox(cfg, args.engine)
    # What a chapter's audio depends on besides its segments. For Chatterbox
    # that includes the reference clips themselves and the model version, so
    # a new clip under an old file name renders the chapters again.
    # Also what the cast file only points at: the series lexicon, and where
    # this machine keeps Kokoro.
    key_parts: list[Any] = [hashlib.md5(cast_bytes).hexdigest(), cfg.output, args.engine,
                            cfg.pronunciations, cfg.kokoro, cfg.sample_rate]
    if chatterbox is not None:
        try:
            key_parts += [chatterbox.voices(), chatterbox.model_version()]
        except RuntimeError as e:
            log(f"ERROR: {e}")
            return 1
    todo = []
    for n in sorted(parsed):
        out = workdir / chapters[n - 1]["file"]
        key = _md5(parsed[n], *key_parts)
        marker = out.with_suffix(".json")
        done = False
        if out.is_file() and marker.is_file():
            try:
                done = json.loads(marker.read_text(encoding="utf-8")).get("key") == key
            except json.JSONDecodeError:
                done = False
        if not done:
            todo.append((n, out, marker, key))
    words_left = sum(len(texts[n].split()) for n, *_ in todo)
    log(f"Rendering {len(todo)} chapters ({words_left} words); "
        f"{len(parsed) - len(todo)} are already done")
    render_failed: dict[int, str] = {}
    if todo:
        kokoro, el_engine = make_engines(cfg, args.engine, threads=args.threads)
        verifier = make_verifier(cfg, args.engine)
        workers = 4 if args.engine in ("elevenlabs", "hybrid") else 1
        pause_file = workdir / "PAUSE"
        started = time.time()
        words_done = 0
        state = {"last": 0.0}

        for n, out, marker, key in todo:
            title = chapters[n - 1]["title"]
            log(f"Rendering chapter {n}/{len(chapters)}: {title} ({len(parsed[n])} segments)")

            def before_segment(done: int, total: int, _n=n) -> None:
                if pause_file.exists():
                    log(f"Paused: {pause_file} exists. Remove it to go on.")
                    while pause_file.exists():
                        time.sleep(5)
                    log("Resumed")
                if time.time() - state["last"] >= 60:
                    state["last"] = time.time()
                    log(f"  chapter {_n}: segment {done}/{total}")

            t0 = time.time()
            try:
                render_chapter_audio(
                    parsed[n], cfg.for_chapter(n), args.engine,
                    workdir / "render" / f"{n:03d}", out,
                    kokoro, el_engine, workers=workers, before_segment=before_segment,
                    chatterbox=chatterbox, verifier=verifier,
                )
            except WorkerDown as e:
                render_failed[n] = str(e)
                log(f"  STOPPED at chapter {n}: {e}")
                break
            except Exception as e:  # noqa: BLE001
                render_failed[n] = f"{e.__class__.__name__}: {e}"
                log(f"  FAILED chapter {n}: {render_failed[n]}")
                continue
            marker.write_text(json.dumps({"key": key}), encoding="utf-8")
            words_done += len(texts[n].split())
            words_left -= len(texts[n].split())
            rate = words_done / max(1.0, time.time() - started)
            log(f"  chapter {n} done in {_fmt_duration(time.time() - t0)}; "
                f"about {_fmt_duration(words_left / rate)} left for the rest")

    if failed or render_failed:
        log("Not assembling: " + ", ".join(
            [f"chapter {n} failed to parse" for n in sorted(failed)]
            + [f"chapter {n} failed to render" for n in sorted(render_failed)]
        ) + ". Fix or rerun, finished chapters are kept.")
        return 1

    # 5. Assemble
    # The tags name the engine of this run. A value an earlier run put there
    # is replaced; anything else in book.yaml was written by hand and stays.
    if book.get("narrator") in (None, "Audiobooker", *_NARRATOR_TAGS.values()):
        book["narrator"] = _NARRATOR_TAGS.get(args.engine, "Audiobooker")
    if re.fullmatch(r"(Narrated by audiobooker \S+ / \w+)?", str(book.get("comment") or "")):
        book["comment"] = f"Narrated by audiobooker {__version__} / {args.engine}"
    manifest_path.write_text(yaml.safe_dump(book, sort_keys=False, allow_unicode=True),
                             encoding="utf-8")
    safe_title = re.sub(r'[\\/:*?"<>|]+', " ", str(book.get("title") or "book")).strip()
    subset = len(selected) != len(chapters)
    output = Path(args.output) if args.output else workdir / (
        f"{safe_title} (chapters {args.chapters}).m4b" if subset else f"{safe_title}.m4b"
    )
    try:
        assemble_book(str(manifest_path), str(output), ffmpeg=cfg.output["ffmpeg"],
                      ffprobe=cfg.output["ffprobe"], only=selected if subset else None)
    except AssembleError as e:
        log(f"ERROR: {e}")
        return 1
    log(f"Done: {output}")
    return 0


def check_main():
    """audiobooker-check: validate the labels of a work directory, no model."""
    ap = argparse.ArgumentParser(
        description="Check the labels in a work directory against the text and the cast, "
                    "write segments and qa-report.md. No model is called, nothing is rendered.")
    ap.add_argument("workdir")
    ap.add_argument("--cast", help="Cast file (default: <workdir>/cast.yaml)")
    ap.add_argument("--chapters", help="Only these chapters, for example 1-3")
    a = ap.parse_args()
    sys.exit(main(["--workdir", a.workdir, "--parser", "external", "--stop-after", "parse"]
                  + (["--cast", a.cast] if a.cast else [])
                  + (["--chapters", a.chapters] if a.chapters else [])))


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Turn an EPUB into a finished multi-voice M4B audiobook",
    )
    ap.add_argument("--version", action="version", version=f"audiobooker {__version__}")
    ap.add_argument("epub", nargs="?", help="The .epub file (not needed once it is ingested)")
    ap.add_argument("--workdir", required=True, help="Work directory of this book (resumable)")
    ap.add_argument("--cast", help="Cast file (default: <workdir>/cast.yaml, drafted when missing)")
    ap.add_argument("--update-cast", action="store_true",
                    help="Add this book's new characters to an existing cast file (series use)")
    ap.add_argument("--output", help="Output M4B (default: <workdir>/<title>.m4b)")
    ap.add_argument("--chapters", help="Only these chapters, for example 1-3 or 1,4-6")
    ap.add_argument("--stop-after", choices=["ingest", "cast", "parse"],
                    help="Stop after that stage, to review before going on")
    ap.add_argument("--dry-run", action="store_true",
                    help="Ingest, then print words, parser calls and an LLM cost estimate")
    ap.add_argument("--parser", choices=["api", "labels", "external"], default="api",
                    help="api: the model rewrites each chapter as segments. labels: the text "
                         "is split here and the model only names the speaker of each quote. "
                         "external: as labels, but the answers come from files in "
                         "<workdir>/labels and no model is called")
    ap.add_argument("--reparse", help="Chapter numbers to parse again, comma separated")
    ap.add_argument("--reingest", action="store_true", help="Read the EPUB again")
    ap.add_argument("--engine", choices=["kokoro", "elevenlabs", "hybrid", "chatterbox"],
                    default="kokoro")
    ap.add_argument("--nice", action="store_true",
                    help="Lowest CPU and disk priority, for a machine with other work")
    ap.add_argument("--log", help="Log file (default: <workdir>/run.log)")
    ap.add_argument("--narrator-voice", default="am_michael",
                    help="Narrator voice when a cast is drafted")
    ap.add_argument("--main", type=int, default=12,
                    help="Characters with a voice of their own when a cast is drafted")
    ap.add_argument("--parts", choices=["announce", "chapter", "drop"], default="announce")
    ap.add_argument("--min-words", type=int, default=20)
    ap.add_argument("--skip", help="Spine indexes the ingest must skip")
    ap.add_argument("--include", help="Spine indexes the ingest must keep")
    add_output_args(ap)
    args = ap.parse_args(argv)
    if argv is not None:
        return run(args)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
