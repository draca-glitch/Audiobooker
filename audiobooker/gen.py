"""Main audiobook generator entry point.

Pipeline:
  1. Read chapter text
  2. Parse into segments via LLM (using cast.yaml features)
  3. Render each segment via Kokoro / ElevenLabs / Chatterbox / hybrid, with effects
  4. Concatenate WAVs via ffmpeg
  5. Re-encode to AAC M4B (default) or keep WAV
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from audiobooker import __version__
from audiobooker.api import LLMClient
from urllib.parse import urlparse

from audiobooker.config import CastConfig, find_program, load_cast
from audiobooker.effects import EffectRegistry, level_speech, resample
from audiobooker.parser import parse_chapter
from audiobooker.verify import Verifier, Whisper, last_sentence, split_tag  # noqa: I001
from audiobooker.text import expand_regnal, fix_pronunciation, pick_gap, split_for_tts
from audiobooker.tts import (
    ChatterboxEngine,
    ElevenLabsEngine,
    KokoroEngine,
    WorkerDown,
    adjust_settings_for_delivery,
)


# --- Helpers ------------------------------------------------------------


def hash_content(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def make_llm_client(cfg: CastConfig, model: str | None = None) -> LLMClient:
    return LLMClient(
        base_url=cfg.llm["base_url"],
        model=model or cfg.llm["model"],
        api_key=cfg.get_api_key("llm"),
        compat=cfg.llm.get("compat", "anthropic"),
        max_tokens=int(cfg.llm.get("max_tokens", 16384)),
        effort=cfg.llm.get("effort"),
    )


def make_fallback_client(cfg: CastConfig, client: LLMClient) -> LLMClient | None:
    """The second model a failed passage is retried on, if one is configured."""
    fallback = cfg.llm.get("fallback_model")
    if not fallback or fallback == client.model:
        return None
    return client.with_model(fallback)


def parse_with_cast(
    chapter_text: str,
    cfg: CastConfig,
    client: LLMClient,
    parse_engine: str = "kokoro",
    on_chunk: Any = None,
    style: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """parse_chapter with everything the cast file knows about the characters."""
    known = [(n, cfg.cast[n].aliases) for n in cfg.character_names()]
    return parse_chapter(
        chapter_text,
        client,
        cfg.features,
        engine=parse_engine,
        known=known,
        alias_map=cfg.alias_map(),
        chunk_words=int(cfg.parser.get("chunk_words", 1200)),
        scene_break_pause=float(cfg.parser.get("scene_break_pause", 2.5)),
        title_pause=float(cfg.parser.get("title_pause", 1.2)),
        fallback_client=make_fallback_client(cfg, client),
        on_chunk=on_chunk,
        style=style,
    )


def is_kokoro_segment(seg: dict) -> bool:
    """In hybrid mode: Kokoro renders narration, HUD, and Entity dialogue."""
    if seg["type"] in ("narration", "hud"):
        return True
    if seg["type"] == "dialogue" and seg.get("character") == "Entity":
        return True
    return False


def concatenate_wavs(wav_paths: list[str], output_path: str, ffmpeg: str = "ffmpeg") -> bool:
    """Concatenate WAV files using ffmpeg.

    All inputs must share a sample rate and channel count. `_render_one`
    guarantees this by keeping track of the per-engine rate and writing
    segments consistently.
    """
    if not wav_paths:
        print("ERROR: No WAV segments to concatenate", file=sys.stderr)
        return False

    list_path = output_path + ".filelist.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for p in wav_paths:
            # Use absolute paths because ffmpeg concat resolves relative paths
            # relative to the file list location, not the working directory.
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    try:
        result = subprocess.run(
            [
                ffmpeg, "-y", "-f", "concat", "-safe", "0",
                "-i", list_path, "-c:a", "pcm_s16le", output_path,
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    finally:
        try:
            os.unlink(list_path)
        except OSError:
            pass

    if result.returncode != 0:
        print(f"ERROR: ffmpeg failed: {result.stderr}", file=sys.stderr)
        return False
    return True


def _has_encoder(ffmpeg: str, encoder: str) -> bool:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    except OSError:
        return False
    return any(line.split()[1:2] == [encoder] for line in out.splitlines() if line.strip())


def encoder_problem(output: dict[str, Any]) -> str | None:
    """Why the configured encode cannot work on this machine, or None.

    Checked before a render starts, so a missing encoder costs seconds and
    not the hours of rendering that come before the encode.
    """
    ffmpeg = output.get("ffmpeg", "ffmpeg")
    profile = output.get("profile", "lc")
    if profile not in ("lc", "he"):
        return f"unknown AAC profile {profile!r} (use lc or he)"
    codec = "libfdk_aac" if profile == "he" else output.get("codec", "aac")
    if not _has_encoder(ffmpeg, codec):
        hint = " HE-AAC needs an ffmpeg built with libfdk_aac." if profile == "he" else ""
        return (f"{ffmpeg} has no {codec} encoder.{hint} Point --ffmpeg (or AUDIOBOOKER_FFMPEG "
                f"on this machine) at a build that has it.")
    return None


def reencode_to_aac(
    wav_path: str,
    output_path: str,
    bitrate: str = "64k",
    *,
    codec: str = "aac",
    profile: str = "lc",
    channels: int = 2,
    sample_rate: int | None = None,
    ffmpeg: str = "ffmpeg",
) -> bool:
    """Re-encode a WAV file to AAC in an M4B (audiobook) container via ffmpeg.

    M4B is the standard audiobook format: same AAC codec and MP4 container as
    M4A, but the .m4b extension tells media players to treat it as an audiobook
    with bookmark support, position resume, and library categorization.

    profile "lc" is plain AAC and works with ffmpeg's own encoder. profile
    "he" is HE-AAC v1, which only libfdk_aac can produce, so it needs an
    ffmpeg built with that encoder (pass its path as `ffmpeg`).
    """
    problem = encoder_problem({"ffmpeg": ffmpeg, "profile": profile, "codec": codec})
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return False
    if profile == "he":
        codec = "libfdk_aac"
    cmd = [ffmpeg, "-y", "-i", wav_path, "-c:a", codec]
    if profile == "he":
        cmd += ["-profile:a", "aac_he"]
    cmd += ["-b:a", str(bitrate), "-ac", str(int(channels))]
    if sample_rate:
        cmd += ["-ar", str(int(sample_rate))]
    cmd.append(output_path)
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(f"ERROR: AAC encode failed: {result.stderr}", file=sys.stderr)
        return False
    return True


# --- Unified per-segment renderer ---------------------------------------


def _hybrid_engine(seg: dict[str, Any], cfg: CastConfig) -> str:
    """Which engine renders a segment in hybrid mode.

    A cast entry's `engine` decides when it is set. Otherwise narration, HUD
    and Entity lines stay on Kokoro, and a character goes to the best engine
    it has a voice for: ElevenLabs, then Chatterbox, then Kokoro. So only the
    characters given a paid or a cloned voice leave Kokoro.
    """
    entry = cfg.entry_for(seg)
    if entry is not None and entry.engine:
        return entry.engine
    if is_kokoro_segment(seg):
        return "kokoro"
    if entry is not None:
        if entry.elevenlabs_voice:
            return "elevenlabs"
        if entry.chatterbox_voice:
            return "chatterbox"
        if entry.kokoro_voice:
            return "kokoro"
    return "elevenlabs"


def _verify_seeds(cfg: CastConfig) -> list[int]:
    seeds = [int(cfg.chatterbox["seed"])]
    for s in cfg.verify.get("extra_seeds") or []:
        if int(s) not in seeds:
            seeds.append(int(s))
    return seeds


def _plan_segment(seg: dict[str, Any], cfg: CastConfig, engine: str,
                  chatterbox: ChatterboxEngine | None = None,
                  prev_seg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Decide how one segment should be rendered.

    Returns a dict capturing engine + all its inputs so it can be hashed
    into a stable cache key and handed to a worker thread.
    """
    if engine == "hybrid":
        active = _hybrid_engine(seg, cfg)
    elif engine == "chatterbox" and getattr(cfg.entry_for(seg), "engine", None) == "kokoro":
        # A cast entry may stay on Kokoro in a Chatterbox render.
        active = "kokoro"
    else:
        active = engine

    plan: dict[str, Any] = {"engine": active}
    if active == "kokoro":
        plan["voice"] = cfg.resolve_voice(seg, "kokoro")
        plan["speed"] = cfg.resolve_speed(seg)
    elif active == "chatterbox":
        plan["voice"] = cfg.resolve_voice(seg, "chatterbox")
        plan["seed"] = int(cfg.chatterbox["seed"])
        plan["max_chars"] = int(cfg.chatterbox["max_chars"])
        plan["pron"] = cfg.chatterbox["pronunciations"]
        if chatterbox is not None:
            # The clip's hash and the model version are part of the cache
            # key: a new clip under an old file name must render again.
            plan["voice_sha"] = chatterbox.voice_sha(plan["voice"])
            plan["model"] = chatterbox.model_version()
            speed = cfg.resolve_speed(seg)
            if abs(speed - 1.0) > 1e-6 and chatterbox.has_speed():
                plan["speed"] = speed
        if cfg.verify.get("enabled"):
            # Part of the cache key: switching the check on renders again.
            plan["verify"] = [float(cfg.verify["threshold"]), _verify_seeds(cfg),
                              int(cfg.verify.get("strict_words") or 0)]
            text = (seg.get("text") or "").lstrip()
            # A take chosen by hand for a piece of this segment: in the key, so
            # this segment renders again and no other does.
            takes = cfg.verify.get("takes") or {}
            if takes:
                limit = plan["max_chars"]
                pieces = set(split_for_tts(text, limit))
                tag, after = split_tag(text)
                pieces |= {tag, *split_for_tts(after, limit)}
                chosen = {" ".join(str(k).split()): int(v) for k, v in takes.items()}
                chosen = {k: v for k, v in chosen.items() if k in pieces}
                if chosen:
                    plan["takes"] = chosen
            if (
                cfg.verify.get("tags_in_context")
                and seg.get("type") == "narration"
                and prev_seg is not None and prev_seg.get("type") == "dialogue"
                and text[:1].islower()
            ):
                lead = last_sentence(prev_seg.get("text") or "")
                if lead:
                    plan["context"] = lead
                    plan["tag_threshold"] = float(cfg.verify["tag_threshold"])
    elif active == "elevenlabs":
        plan["voice_id"] = cfg.resolve_voice(seg, "elevenlabs")
        base = cfg.resolve_elevenlabs_settings(seg)
        delivery = seg.get("delivery", "")
        plan["settings"] = adjust_settings_for_delivery(base, delivery)
        plan["delivery"] = delivery
    else:
        raise ValueError(f"unknown engine {active!r}")
    if not cfg.features.get("regnal_numerals", True):
        plan["regnal"] = False
    entry = cfg.entry_for(seg)
    if entry is not None and entry.pronunciations:
        # Respellings of this voice alone, over the engine's.
        plan["pron"] = {**plan.get("pron", {}), **entry.pronunciations}
    plan["effect"] = cfg.resolve_effect_name(seg)
    if cfg.output.get("level_dbfs") is not None:
        plan["level_dbfs"] = float(cfg.output["level_dbfs"])
    return plan


def _segment_cache_key(
    seg: dict[str, Any],
    plan: dict[str, Any],
    effect_spec: Any,
    pronunciations: dict[str, str],
    gap: float = 0.0,
) -> str:
    """Stable hash of everything that goes into one segment's audio output.

    Changing any of: text, engine, voice, speed, settings, effect chain,
    pronunciation rules, or trailing gap → new key → segment re-renders.
    The gap matters because it is baked into the segment WAV and depends on
    the NEIGHBORING segments; without it in the key, editing a neighbor
    reuses this segment's cached audio with a now-wrong pause.
    """
    payload = {
        "text": seg["text"],
        "plan": plan,
        "effect_spec": effect_spec,
        "pron": pronunciations,
        "gap": round(float(gap), 4),
    }
    if plan.get("regnal", True) and expand_regnal(seg["text"], pronunciations) != seg["text"]:
        # Audio rendered before regnal numbers were spelled out is stale.
        payload["regnal"] = 1
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.md5(blob).hexdigest()[:16]


def _render_one(
    text: str,
    plan: dict[str, Any],
    cfg: CastConfig,
    kokoro: KokoroEngine | None,
    el_engine: ElevenLabsEngine | None,
    effects: EffectRegistry,
    kokoro_lock: threading.Lock,
    target_sr: int,
    chatterbox: ChatterboxEngine | None = None,
    verifier: Verifier | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize one segment and return (samples, target_sr).

    Engines may return audio at whatever sample rate they prefer (Kokoro
    is 24 kHz; ElevenLabs follows `output_format`). We resample everything
    to a single `target_sr` so all segment WAVs share parameters — without
    this, ffmpeg's concat demuxer silently reinterprets the second input
    at the first input's rate, pitch-shifting the later engine's output.
    """
    pronunciations = cfg.pronunciations
    if plan.get("pron"):
        pronunciations = {**cfg.pronunciations, **plan["pron"]}
    tts_text = fix_pronunciation(text, pronunciations, plan.get("regnal", True))
    if plan["engine"] == "kokoro":
        assert kokoro is not None
        # ONNX Runtime sessions are not guaranteed re-entrant across Python
        # threads; serialize Kokoro calls so hybrid mode stays safe.
        with kokoro_lock:
            samples, sr = kokoro.synth(
                tts_text, voice=plan["voice"], speed=plan["speed"]
            )
    elif plan["engine"] == "chatterbox":
        assert chatterbox is not None
        # One model on one GPU: calls go to the worker one at a time.
        with kokoro_lock:
            if verifier is not None and plan.get("verify"):
                samples, sr = _chatterbox_checked(text, plan, pronunciations, chatterbox, verifier)
            else:
                samples, sr = chatterbox.synth(tts_text, plan["voice"], plan.get("speed", 1.0))
    else:
        assert el_engine is not None
        samples, sr = el_engine.synth(tts_text, plan["voice_id"], plan["settings"])
    samples = effects.apply(plan["effect"], samples, sr)
    if plan.get("level_dbfs") is not None:
        samples = level_speech(samples, plan["level_dbfs"], sr)
    samples = resample(samples, sr, target_sr)
    return samples, target_sr


def _chatterbox_checked(text: str, plan: dict[str, Any], pronunciations: dict[str, str],
                        chatterbox: ChatterboxEngine, verifier: Verifier) -> tuple[np.ndarray, int]:
    """A Chatterbox segment with every piece checked against its text.

    The pieces are cut from the text as written, so the transcript is compared
    with what the book says and not with a respelling made for the engine.
    """
    voice, speed = plan["voice"], plan.get("speed", 1.0)

    def synth(piece: str, seed: int) -> tuple[np.ndarray, int]:
        return chatterbox.synth_piece(
            fix_pronunciation(piece, pronunciations, plan.get("regnal", True)), voice, speed, seed)

    parts: list[np.ndarray] = []
    sr = 24000
    rest = text
    if plan.get("context"):
        tag, after = split_tag(text)
        got = verifier.tag_in_context(plan["context"], tag, synth)
        if got is not None:
            parts.append(got[0])
            sr = got[1]
            rest = after
    for piece in split_for_tts(rest, chatterbox.max_chars):
        samples, sr = verifier.best_take(piece, synth)
        if parts:
            parts.append(np.zeros(int(sr * chatterbox.join_pause), dtype=np.float32))
        parts.append(samples)
    return np.concatenate(parts), sr


def _verify_model(cfg: CastConfig, key: str, env: str) -> str:
    model = cfg.verify.get(key)
    if not model or not Path(model).is_file():
        raise RuntimeError(
            f"verify.{key} does not point at a whisper.cpp model file (got {model!r}); "
            f"set it or {env}"
        )
    return model


def make_verifier(cfg: CastConfig, engine: str) -> Verifier | None:
    """The Whisper check, when the cast file switches it on and Chatterbox is in use."""
    if make_chatterbox(cfg, engine) is None:
        return None
    if not cfg.verify.get("enabled"):
        # Chatterbox samples: without the check a wrong take goes into the book unseen.
        print("WARNING: rendering with Chatterbox and verify.enabled is off: takes that say "
              "something other than the text will not be caught. See docs/engines.md.",
              file=sys.stderr)
        return None
    if not cfg.verify.get("tags_in_context"):
        print("NOTE: verify.tags_in_context is off: a tag after dialogue (\"he said.\") is "
              "read on its own, which Chatterbox gets wrong more often.", file=sys.stderr)
    model = _verify_model(cfg, "whisper_model", "AUDIOBOOKER_WHISPER_MODEL")
    # The program to run comes from this machine's environment, never from the
    # cast file: a cast file may come from someone else.
    binary = find_program(os.environ.get("AUDIOBOOKER_WHISPER_BIN") or "whisper-cli")
    whisper = Whisper(binary, model, threads=int(cfg.verify["threads"]))
    recheck = None
    if cfg.verify.get("recheck_model"):
        second = _verify_model(cfg, "recheck_model", "AUDIOBOOKER_WHISPER_RECHECK_MODEL")
        if os.path.abspath(second) != os.path.abspath(model):
            recheck = Whisper(binary, second, threads=int(cfg.verify["threads"]))
    return Verifier(whisper, _verify_seeds(cfg), threshold=float(cfg.verify["threshold"]),
                    tag_threshold=float(cfg.verify["tag_threshold"]),
                    heard_as=cfg.verify.get("heard_as") or {},
                    strict_words=int(cfg.verify.get("strict_words") or 0),
                    recheck=recheck, takes=cfg.verify.get("takes") or {})


def _write_atomic(path: Path, text: str) -> None:
    """Whole file or the old one, never half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_verify_report(seg_dir: Path, verifier: Verifier,
                         rendered: set[int] | None = None) -> None:
    """Merge this run's checks into seg_dir/verify-report.json and print the count.

    An earlier entry goes when its segment was rendered again; the others
    still describe the audio in the cache."""
    path = seg_dir / "verify-report.json"
    old: list[dict[str, Any]] = []
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = []
    seen = {(e["kind"], e["text"]) for e in verifier.log}
    again = rendered or set()
    merged = [e for e in old
              if (e["segment"] not in again if "segment" in e
                  else (e.get("kind"), e.get("text")) not in seen)] + verifier.log
    _write_atomic(path, json.dumps(merged, indent=1, ensure_ascii=False))
    s = verifier.summary()
    print(f"  Verify: {s['pieces']} pieces checked, {s['retried']} fixed by another seed, "
          f"{s['unresolved']} still differ, {s['chosen']} chosen by hand; tags read in context: "
          f"{s['tags_in_context']}, rendered alone: {s['tags_plain']}. Report: {path}")
    for e in verifier.log:
        if e["kind"] == "piece" and not e["passed"]:
            print(f"    differs ({e['score']}): {e['text'][:70]!r} heard {e['heard'][:70]!r}")
            if e.get("suspect"):
                print(f"      wrong in every take: {', '.join(e['suspect'])}. Another seed will "
                      "not fix that; try a respelling (pronunciations, for the book, the "
                      "engine or this voice).")
    still = sum(1 for e in merged if e.get("kind") == "piece" and not e.get("passed"))
    if still > s["unresolved"]:
        print(f"    with earlier runs, {still} pieces of this chapter still differ; see the report")
    verifier.log.clear()


def render_segments(
    segments: list[dict[str, Any]],
    seg_dir: Path,
    cfg: CastConfig,
    engine: str,
    kokoro: KokoroEngine | None,
    el_engine: ElevenLabsEngine | None,
    effects: EffectRegistry,
    *,
    force: bool = False,
    workers: int = 1,
    before_segment: Any = None,
    chatterbox: ChatterboxEngine | None = None,
    verifier: Verifier | None = None,
) -> list[str]:
    """Render all segments to seg_dir/NNNN.wav, return their paths in order.

    Caching: each segment has a sidecar NNNN.meta.json storing a hash of its
    render inputs. On rerun, segments whose hash matches the sidecar are
    skipped. Changing text / voice / cast / effects invalidates the entry.

    before_segment(done, total), when given, runs before every segment that
    has to be rendered: a whole-book run uses it to pause and to log progress.

    Parallelism: ElevenLabs calls are HTTP-bound and parallelize well. Kokoro
    calls are ONNX CPU work and run under a lock (already multi-threaded
    internally). In hybrid mode both engines share the pool; Kokoro work
    serializes naturally through the lock.
    """
    seg_dir.mkdir(parents=True, exist_ok=True)
    n = len(segments)
    paths: list[str | None] = [None] * n
    target_sr = int(cfg.sample_rate)

    to_render: list[tuple[int, dict[str, Any], dict[str, Any], str]] = []
    cached_count = 0
    skipped_empty = 0

    for i, seg in enumerate(segments):
        text = seg.get("text") or ""  # tolerate text=None from the LLM
        if not text.strip():
            skipped_empty += 1
            continue
        prev_seg = segments[i - 1] if i > 0 else None
        plan = _plan_segment(seg, cfg, engine, chatterbox, prev_seg)

        next_seg = segments[i + 1] if i < n - 1 else None
        gap_duration = pick_gap(seg, next_seg, prev_seg, cfg.gaps)
        # A scene break after this segment (set by the parser).
        try:
            pause = float(seg.get("pause_after") or 0.0)
        except (TypeError, ValueError):
            pause = 0.0
        if pause == pause:  # not NaN
            gap_duration = max(gap_duration, min(pause, 30.0))

        effect_spec = cfg.effects.get(plan["effect"]) if plan["effect"] else None
        key = _segment_cache_key(seg, plan, effect_spec, cfg.pronunciations,
                                 gap=gap_duration)
        seg_path = seg_dir / f"{i:04d}.wav"
        meta_path = seg_dir / f"{i:04d}.meta.json"

        if not force and seg_path.exists() and meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                # Also require the cached file to be at the current target
                # sample rate; changing cfg.sample_rate should invalidate.
                if existing.get("key") == key and existing.get("sr") == target_sr:
                    paths[i] = str(seg_path)
                    cached_count += 1
                    continue
            except (json.JSONDecodeError, OSError):
                pass
        to_render.append((i, seg, plan, key, gap_duration))

    if cached_count:
        print(f"  Cached: {cached_count}/{n} segments reused")
    if skipped_empty:
        print(f"  Skipped: {skipped_empty} empty segments")

    for _, _seg, _plan, *_ in to_render:
        missing = {"kokoro": kokoro, "elevenlabs": el_engine, "chatterbox": chatterbox}
        if missing[_plan["engine"]] is None:
            raise RuntimeError(
                f"a segment needs the {_plan['engine']} engine, which is not set up for "
                f"--engine {engine} (segment: {_seg.get('character') or _seg['type']})"
            )
    if any(
        plan["engine"] == "chatterbox" and "speed" not in plan
        and abs(cfg.resolve_speed(seg) - 1.0) > 1e-6
        for _, seg, plan, *_ in to_render
    ):
        print("  NOTE: the worker's Chatterbox build has no speed control (upstream), the "
              "cast file's `speed` is ignored on its segments", file=sys.stderr)

    kokoro_lock = threading.Lock()
    stats = {"kokoro_chars": 0, "elevenlabs_chars": 0, "chatterbox_chars": 0}
    stats_lock = threading.Lock()

    def _task(i: int, seg: dict[str, Any], plan: dict[str, Any], key: str,
              gap_duration: float) -> tuple[int, str]:
        char = f" - {seg.get('character')}" if seg.get("character") else ""
        if plan["engine"] == "kokoro":
            label = f"KO:{plan['voice']} @{plan['speed']}x"
        elif plan["engine"] == "chatterbox":
            label = f"CB:{plan['voice']}" + (f" @{plan['speed']}x" if "speed" in plan else "")
        else:
            delivery_label = f" [{plan['delivery']}]" if plan.get("delivery") else ""
            label = (
                f"EL:{plan['voice_id'][:8]} "
                f"stab={plan['settings']['stability']:.2f}{delivery_label}"
            )
        print(
            f"  [{i + 1}/{n}] {seg['type']}{char} -> {label} "
            f"({len(seg['text'])} chars) gap={gap_duration:.2f}s"
        )

        if verifier is not None:
            verifier.at(i)
        samples, sr = _render_one(
            seg["text"], plan, cfg, kokoro, el_engine, effects,
            kokoro_lock, target_sr, chatterbox, verifier,
        )
        # All segments now share target_sr (resampled in _render_one). Gap
        # is sized from that same rate, so ffmpeg concat stays consistent.
        gap = np.zeros(int(sr * gap_duration), dtype=np.float32)
        samples = np.concatenate([samples, gap])

        seg_path = seg_dir / f"{i:04d}.wav"
        meta_path = seg_dir / f"{i:04d}.meta.json"
        # A run killed here must not leave half a file under a valid key.
        tmp_path = seg_dir / f"{i:04d}.tmp.wav"
        sf.write(str(tmp_path), samples, sr)
        os.replace(tmp_path, seg_path)
        _write_atomic(meta_path, json.dumps({"key": key, "sr": sr}))

        with stats_lock:
            stats[f"{plan['engine']}_chars"] += len(seg["text"])
        return i, str(seg_path)

    failed: list[int] = []
    down: WorkerDown | None = None
    if workers > 1 and to_render:
        started = [0]

        def _held(i, seg, plan, key, gap):
            if before_segment is not None:
                with stats_lock:
                    started[0] += 1
                    at = cached_count + started[0] - 1
                before_segment(at, n)
            return _task(i, seg, plan, key, gap)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_held, i, seg, plan, key, gap): i
                for (i, seg, plan, key, gap) in to_render
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    i, path = fut.result()
                    paths[i] = path
                except WorkerDown as e:
                    down = e
                    failed.append(idx)
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                except Exception as e:  # noqa: BLE001
                    failed.append(idx)
                    print(
                        f"  ERROR: segment {idx} failed: {e}",
                        file=sys.stderr,
                    )
    else:
        for done, (i, seg, plan, key, gap) in enumerate(to_render):
            if before_segment is not None:
                before_segment(cached_count + done, n)
            try:
                _, path = _task(i, seg, plan, key, gap)
                paths[i] = path
            except WorkerDown as e:
                # Every later segment would wait out the same timeouts.
                down = e
                failed.append(i)
                break
            except Exception as e:  # noqa: BLE001
                failed.append(i)
                print(f"  ERROR: segment {i} failed: {e}", file=sys.stderr)

    if verifier is not None and verifier.log:
        _write_verify_report(
            seg_dir, verifier, {i for (i, *_rest) in to_render if i not in failed})

    if down is not None:
        raise down
    if failed:
        # A missing segment is a missing sentence in the finished audiobook.
        # Concatenating around it would produce a structurally valid file
        # with content silently absent, so the run must fail instead.
        # Successfully rendered segments stay cached; a rerun resumes there.
        raise RuntimeError(
            f"{len(failed)} segment(s) failed to render: "
            f"{sorted(failed)[:20]}{'...' if len(failed) > 20 else ''}. "
            f"Rerun to retry (cached segments are reused)."
        )

    if engine == "hybrid":
        print(
            f"  Kokoro: {stats['kokoro_chars']} chars | "
            f"ElevenLabs: {stats['elevenlabs_chars']} chars | "
            f"Chatterbox: {stats['chatterbox_chars']} chars"
        )
    elif engine == "elevenlabs":
        print(f"  Total characters sent to ElevenLabs: {stats['elevenlabs_chars']}")

    return [p for p in paths if p is not None]


# --- Chapter audio ------------------------------------------------------


def make_engines(cfg: CastConfig, engine: str, threads: int | None = None):
    """Build the TTS engines an engine choice needs: (kokoro, elevenlabs)."""
    kokoro: KokoroEngine | None = None
    el_engine: ElevenLabsEngine | None = None
    if engine in ("kokoro", "hybrid") or (
        engine == "chatterbox" and cfg.names_engine("kokoro")
    ):
        kokoro = KokoroEngine(
            cfg.kokoro["model"], cfg.kokoro["voices"],
            cfg.kokoro.get("language", "en-us"),
            threads=threads or cfg.kokoro.get("threads"),
        )
    # Hybrid only needs ElevenLabs (and its API key) when the cast uses it.
    if engine == "elevenlabs" or (engine == "hybrid" and cfg.uses_engine("elevenlabs")):
        el_engine = ElevenLabsEngine(
            api_url=cfg.elevenlabs["api_url"],
            model=cfg.elevenlabs["model"],
            api_key=cfg.get_api_key("elevenlabs"),
            output_format=cfg.elevenlabs["output_format"],
        )
    return kokoro, el_engine


def make_chatterbox(cfg: CastConfig, engine: str) -> ChatterboxEngine | None:
    """The Chatterbox client, when the engine choice needs one."""
    if engine != "chatterbox" and not (engine == "hybrid" and cfg.uses_engine("chatterbox")):
        return None
    cb = cfg.chatterbox
    # Kept out of the cast file, like the other secrets.
    token = os.environ.get("AUDIOBOOKER_CHATTERBOX_TOKEN") or None
    host = (urlparse(cb["url"]).hostname or "").lower()
    chosen_here = os.environ.get("AUDIOBOOKER_CHATTERBOX_URL") == cb["url"]
    if token and not chosen_here and host not in ("127.0.0.1", "localhost", "::1"):
        # The address came from the cast file, which may be someone else's:
        # the token would go to whatever host it names.
        raise RuntimeError(
            f"chatterbox.url in the cast file points at {host or cb['url']!r} and "
            "AUDIOBOOKER_CHATTERBOX_TOKEN is set. Set AUDIOBOOKER_CHATTERBOX_URL on this "
            "machine to that address if the token should be sent there."
        )
    return ChatterboxEngine(
        cb["url"], seed=int(cb["seed"]), max_chars=int(cb["max_chars"]),
        join_pause=float(cb["join_pause"]), timeout=float(cb["timeout"]), token=token,
    )


def render_chapter_audio(
    segments: list[dict[str, Any]],
    cfg: CastConfig,
    engine: str,
    seg_dir: Path,
    output_path: Path,
    kokoro: KokoroEngine | None,
    el_engine: ElevenLabsEngine | None,
    *,
    fmt: str = "aac",
    force: bool = False,
    workers: int = 1,
    before_segment: Any = None,
    chatterbox: ChatterboxEngine | None = None,
    verifier: Verifier | None = None,
) -> None:
    """Segments to one audio file: render, concatenate, encode.

    Raises RuntimeError when a segment, the concatenation or the encode
    fails. Rendered segments stay cached in seg_dir, so a rerun resumes.
    """
    out = cfg.output
    effects = EffectRegistry(cfg.effects)
    wav_paths = render_segments(
        segments, seg_dir, cfg, engine, kokoro, el_engine, effects,
        force=force, workers=workers, before_segment=before_segment,
        chatterbox=chatterbox, verifier=verifier,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wav_output = output_path.with_name(output_path.name + ".concat.wav")
    if not concatenate_wavs(wav_paths, str(wav_output), ffmpeg=out["ffmpeg"]):
        raise RuntimeError("concatenating the segments failed")
    if fmt == "aac":
        tmp_output = output_path.with_name(output_path.stem + ".part" + output_path.suffix)
        ok = reencode_to_aac(
            str(wav_output), str(tmp_output), str(out["bitrate"]),
            codec=out["codec"], profile=out["profile"],
            channels=int(out["channels"]), sample_rate=out.get("sample_rate"),
            ffmpeg=out["ffmpeg"],
        )
        wav_output.unlink(missing_ok=True)
        if not ok:
            tmp_output.unlink(missing_ok=True)
            raise RuntimeError("AAC encode failed")
        os.replace(tmp_output, output_path)
    else:
        os.replace(wav_output, output_path)


# --- CLI ----------------------------------------------------------------


def add_output_args(parser: argparse.ArgumentParser) -> None:
    """Flags shared by the chapter and the whole-book command."""
    parser.add_argument("--model", help="LLM model for the parser, overriding the cast file")
    parser.add_argument("--threads", type=int,
                        help="Cap on ONNX Runtime threads for Kokoro (default: all cores)")
    parser.add_argument("--aac-profile", choices=["lc", "he"],
                        help="AAC profile: lc (default) or he (HE-AAC v1, needs libfdk_aac)")
    parser.add_argument("--bitrate", help="AAC bitrate, for example 64k or 80k")
    parser.add_argument("--channels", type=int, choices=[1, 2], help="1 = mono, 2 = stereo")
    parser.add_argument("--ffmpeg", help="Path of the ffmpeg binary to use")


def apply_output_args(cfg: CastConfig, args: argparse.Namespace) -> None:
    if getattr(args, "model", None):
        cfg.llm["model"] = args.model
    if getattr(args, "aac_profile", None):
        cfg.output["profile"] = args.aac_profile
    if getattr(args, "bitrate", None):
        cfg.output["bitrate"] = args.bitrate
    if getattr(args, "channels", None):
        cfg.output["channels"] = args.channels
    if getattr(args, "ffmpeg", None):
        cfg.output["ffmpeg"] = find_program(args.ffmpeg)


def _validate_output_extension(output: Path, fmt: str) -> None:
    """Warn if --output's extension doesn't match --format."""
    ext = output.suffix.lower()
    if fmt == "aac" and ext not in (".m4b", ".m4a", ".aac"):
        print(
            f"WARNING: --format aac but --output is '{ext}'. The file will be "
            f"AAC-encoded regardless of its extension; pick .m4b for audiobook "
            f"players to recognize it.",
            file=sys.stderr,
        )
    elif fmt == "wav" and ext != ".wav":
        print(
            f"WARNING: --format wav but --output is '{ext}'. The file will be "
            f"PCM WAV regardless of its extension.",
            file=sys.stderr,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Multi-voice audiobook generator (audiobooker)",
    )
    parser.add_argument(
        "--version", action="version", version=f"audiobooker {__version__}"
    )
    parser.add_argument("chapter_file", help="Path to a chapter .txt file")
    parser.add_argument("--cast", required=True, help="Path to cast.yaml")
    parser.add_argument("--output", help="Output path (default: <output_dir>/<hash>.<format>)")
    parser.add_argument("--force", action="store_true", help="Regenerate even if cached")
    parser.add_argument(
        "--format",
        choices=["wav", "aac"],
        default="aac",
        help="Output format: aac (default, M4B audiobook container, "
             "~10-15x smaller) or wav (raw PCM)",
    )
    parser.add_argument(
        "--segments-only",
        action="store_true",
        help="Only generate segment JSON, skip audio rendering",
    )
    parser.add_argument(
        "--engine",
        choices=["kokoro", "elevenlabs", "hybrid", "chatterbox"],
        default="kokoro",
        help="TTS engine: kokoro (local, free), elevenlabs (cloud, premium), "
             "hybrid (kokoro for narration/HUD/Entity + elevenlabs for character dialogue), "
             "chatterbox (local GPU, voices cloned from reference clips, needs the worker)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel workers for rendering. Defaults to 4 when ElevenLabs is "
             "in use (HTTP-bound, parallelizes well) and 1 for Kokoro-only "
             "(CPU-bound, already multi-threaded internally).",
    )
    parser.add_argument(
        "--chapter", type=int,
        help="This chapter's number in the book, for cast entries with a `chapters` table",
    )
    add_output_args(parser)
    args = parser.parse_args()

    chapter_path = Path(args.chapter_file)
    if not chapter_path.is_file():
        print(f"ERROR: chapter file not found: {chapter_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_cast(args.cast)
    apply_output_args(cfg, args)
    if args.chapter is not None:
        cfg = cfg.for_chapter(args.chapter)
    chapter_text = chapter_path.read_text(encoding="utf-8")
    content_hash = hash_content(chapter_text)

    output_dir = Path(cfg.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = {"kokoro": "", "elevenlabs": "-el", "hybrid": "-hy",
              "chatterbox": "-cb"}[args.engine]
    ext = "m4b" if args.format == "aac" else "wav"
    output_path = (
        Path(args.output) if args.output
        else output_dir / f"{content_hash}{suffix}.{ext}"
    )
    if args.output:
        _validate_output_extension(output_path, args.format)

    segments_path = output_dir / f"{content_hash}-segments.json"
    el_segments_path = output_dir / f"{content_hash}-el-segments.json"
    active_segments_path = (
        el_segments_path if args.engine in ("elevenlabs", "hybrid") else segments_path
    )

    # Step 1: parse chapter
    print(f"audiobooker {__version__}")
    print(f"Parsing chapter: {chapter_path.name} (hash: {content_hash})")
    if active_segments_path.exists() and not args.force:
        print(f"Using cached segments: {active_segments_path}")
        segments = json.loads(active_segments_path.read_text(encoding="utf-8"))
    else:
        client = make_llm_client(cfg)
        parse_engine = "elevenlabs" if args.engine in ("elevenlabs", "hybrid") else "kokoro"
        t0 = time.time()
        try:
            segments = parse_with_cast(chapter_text, cfg, client, parse_engine)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: parsing failed: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"Parsed {len(segments)} segments in {time.time()-t0:.1f}s")
        active_segments_path.write_text(
            json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Segments saved: {active_segments_path}")

    if args.segments_only:
        print(json.dumps(segments, indent=2, ensure_ascii=False))
        return

    # Cache hit? The output is current only for these segments, this cast
    # file and this engine; the name of the file says none of that.
    chatterbox = make_chatterbox(cfg, args.engine)
    def _key(*parts: Any) -> str:
        return hashlib.md5(
            json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()
        ).hexdigest()

    marker = {"key": _key(
        segments, hashlib.md5(Path(args.cast).read_bytes()).hexdigest(), cfg.output,
        args.engine, args.format, args.chapter, cfg.pronunciations, cfg.kokoro, cfg.sample_rate,
    )}
    if chatterbox is not None:
        # The worker's clips and model count as well. With the worker off
        # they cannot be asked, and a finished chapter is still a finished one.
        try:
            marker["worker"] = _key(chatterbox.voices(), chatterbox.model_version())
        except RuntimeError:
            pass
    marker_path = output_dir / f"{hash_content(str(output_path.resolve()))}.rendered.json"
    if output_path.exists() and not args.force:
        try:
            was = json.loads(marker_path.read_text(encoding="utf-8"))
            done = was.get("key") == marker["key"] and (
                "worker" not in marker or was.get("worker") == marker["worker"])
        except (OSError, ValueError, AttributeError):
            done = False
        if done:
            print(f"CACHED: {output_path}")
            print(output_path)
            return

    # Step 2: render audio
    if args.format == "aac":
        problem = encoder_problem(cfg.output)
        if problem:
            print(f"ERROR: {problem}", file=sys.stderr)
            sys.exit(1)
    workers = args.workers
    if workers is None:
        workers = 4 if args.engine in ("elevenlabs", "hybrid") else 1
    print(
        f"Generating audio ({len(segments)} segments) with engine={args.engine}, "
        f"workers={workers}..."
    )
    seg_dir = output_dir / f"{content_hash}{suffix}-segments"
    kokoro, el_engine = make_engines(cfg, args.engine, threads=args.threads)

    t0 = time.time()
    try:
        render_chapter_audio(
            segments, cfg, args.engine, seg_dir, output_path, kokoro, el_engine,
            fmt=args.format, force=args.force, workers=workers, chatterbox=chatterbox,
            verifier=make_verifier(cfg, args.engine),
        )
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    _write_atomic(marker_path, json.dumps(marker))
    print(f"Rendered and encoded in {time.time()-t0:.1f}s")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Done: {output_path} ({size_mb:.1f} MB)")
    print(output_path)


if __name__ == "__main__":
    main()
