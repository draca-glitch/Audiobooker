"""Cast configuration loader.

The cast.yaml file is the centerpiece of audiobooker. Everything project-specific
lives there: voice assignments per character, pronunciation overrides, audio
effects, LLM endpoint, output paths, optional features (HUD brackets, Entity).

A minimal cast.yaml only needs a `cast` table with at least one entry named
`narrator`. Everything else has sensible defaults.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


# --- Defaults -----------------------------------------------------------

DEFAULT_OUTPUT_DIR = "./out"
DEFAULT_SAMPLE_RATE = 24000

DEFAULT_GAPS = {
    "dialogue_tag": 0.25,
    "dialogue_continuation": 0.35,
    "default": 0.55,
    "speaker_change": 0.75,
    "narration": 1.0,
    "paragraph": 1.3,
}

DEFAULT_LLM = {
    "base_url": "https://api.anthropic.com/v1",
    "model": "claude-opus-5-5",
    # Tried once when the main model declines a passage or returns unusable
    # output. Empty string disables the second attempt.
    "fallback_model": "claude-sonnet-5-5",
    "api_key_env": "ANTHROPIC_API_KEY",
    "max_tokens": 16384,
    "compat": "anthropic",  # "anthropic" | "openai"
    # Optional output_config.effort for Anthropic models (low | medium |
    # high | xhigh | max). None leaves the model's own default.
    "effort": None,
}

DEFAULT_PARSER = {
    # Long chapters are parsed in chunks of about this many words. A chunk
    # never ends inside a dialogue exchange when a calmer boundary is near.
    "chunk_words": 1200,
    # Pause after a scene break, in seconds.
    "scene_break_pause": 2.5,
    # Pause after a chapter heading that opens the text, in seconds.
    "title_pause": 1.2,
}

DEFAULT_OUTPUT = {
    # Level every segment to this speech loudness (RMS of the voiced parts,
    # in dBFS, for example -23) with a 0.95 peak ceiling. Engines differ in
    # level, so set it when a book mixes them. None leaves levels alone.
    "level_dbfs": None,
    "ffmpeg": "ffmpeg",
    "ffprobe": "ffprobe",
    "codec": "aac",       # aac (ffmpeg's own encoder) | libfdk_aac
    "profile": "lc",      # lc | he (HE-AAC v1, needs libfdk_aac)
    "bitrate": "64k",
    "channels": 2,
}

DEFAULT_KOKORO = {
    "model": "/opt/kokoro/kokoro-v1.0.onnx",
    "voices": "/opt/kokoro/voices-v1.0.bin",
    "language": "en-us",
    # ONNX Runtime threads for Kokoro. None lets ONNX Runtime take every core.
    "threads": None,
}

DEFAULT_ELEVENLABS = {
    "api_url": "https://api.elevenlabs.io/v1/text-to-speech",
    "model": "eleven_multilingual_v2",
    "api_key_env": "ELEVENLABS_API_KEY",
    "output_format": "pcm_24000",
}

DEFAULT_CHATTERBOX = {
    # Where the Chatterbox worker listens (audiobooker/chatterbox_worker.py,
    # started in Chatterbox's own environment on the machine with the GPU).
    "url": "http://127.0.0.1:8391",
    # Sampling seed: the same seed, text and clip give the same audio again.
    "seed": 42,
    # Longer segments are split at sentence ends: the model stops after a
    # fixed generation length and would cut a long segment off silently.
    "max_chars": 300,
    # Silence between the pieces of a split segment, in seconds.
    "join_pause": 0.2,
    # Seconds to wait for one piece. A cold worker loads the model first.
    "timeout": 300,
    # Respellings for this engine, laid over the shared `pronunciations`.
    "pronunciations": {},
    # A cast entry with a kokoro_voice and no chatterbox_voice gets this clip
    # name, for example "{voice}.wav": a Kokoro voice cloned from a clip of
    # itself keeps the familiar voice. None turns it off.
    "kokoro_clips": None,
}

DEFAULT_VERIFY = {
    # Transcribe every Chatterbox piece with Whisper, compare with the text,
    # and render again with another seed when they differ too much.
    "enabled": False,
    # Path of a whisper.cpp model; AUDIOBOOKER_WHISPER_MODEL fills it in.
    "whisper_model": None,
    "threads": 4,
    # A take passes from this similarity (0..1, letters only).
    "threshold": 0.85,
    # Seeds tried after chatterbox.seed, in order.
    "extra_seeds": [7, 99, 1234],
    # Read a lower-case narration tag that follows dialogue together with the
    # end of that dialogue, and cut the tag out.
    "tags_in_context": False,
    "tag_threshold": 0.9,
    # A piece of this many words or fewer must match letter for letter
    # (after heard_as); 0 switches that off.
    "strict_words": 3,
    # A second, larger whisper.cpp model that re-judges a take the first one
    # failed; AUDIOBOOKER_WHISPER_RECHECK_MODEL fills it in.
    "recheck_model": None,
    # Takes chosen by hand: the piece's text as verify-report.json shows it
    # -> the seed to use. Only the segment holding that piece renders again.
    "takes": {},
    # What Whisper writes for a name -> the name in the book, for example
    # {"Tesa": "Tessa", "Tezza": "Tessa"}. Applied to the transcript only.
    "heard_as": {},
}

DEFAULT_FEATURES = {
    "hud_brackets": False,
    "entity_italics": False,
    # Speak a Roman numeral after a name as an ordinal ("Henry V" -> "the Fifth").
    "regnal_numerals": True,
}


# The cast entry field that holds a character's voice, per engine.
VOICE_ATTR = {
    "kokoro": "kokoro_voice",
    "elevenlabs": "elevenlabs_voice",
    "chatterbox": "chatterbox_voice",
}


# --- Dataclasses --------------------------------------------------------


@dataclass
class CharacterVoice:
    """A single cast member's voice configuration."""

    name: str
    kokoro_voice: str | None = None
    elevenlabs_voice: str | None = None
    elevenlabs_settings: dict[str, float] | None = None
    chatterbox_voice: str | None = None  # reference clip in the worker's voices folder
    engine: str | None = None  # hybrid mode: render this entry on that engine
    speed: float = 1.0
    effect: str | None = None  # name from `effects` table
    gender: str | None = None  # for fallback resolution
    aliases: list[str] = field(default_factory=list)  # other names of the same character
    notes: str | None = None  # free text for humans, never used for rendering
    # Respellings for this voice only, laid over the book's and the engine's.
    pronunciations: dict[str, str] = field(default_factory=dict)
    # Other values for some chapters: "1-3" -> {field: value}, see for_chapter.
    chapters: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class CastConfig:
    """Parsed cast.yaml. The single source of project-specific configuration."""

    cast: dict[str, CharacterVoice] = field(default_factory=dict)
    pronunciations: dict[str, str] = field(default_factory=dict)
    effects: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    gaps: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GAPS))
    llm: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_LLM))
    kokoro: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_KOKORO))
    elevenlabs: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_ELEVENLABS))
    chatterbox: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CHATTERBOX))
    features: dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_FEATURES))
    parser: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARSER))
    verify: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_VERIFY))
    output: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_OUTPUT))
    output_dir: str = DEFAULT_OUTPUT_DIR
    sample_rate: int = DEFAULT_SAMPLE_RATE

    # ---- Character names -------------------------------------------------

    def character_names(self) -> list[str]:
        """Cast members that are characters (no narrator, no _special entries)."""
        return [n for n in self.cast if n != "narrator" and not n.startswith("_")]

    def alias_map(self) -> dict[str, str]:
        """Lower-cased name or alias -> the cast entry it belongs to."""
        out: dict[str, str] = {}
        for name in self.character_names():
            out[name.lower()] = name
        for name in self.character_names():
            for alias in self.cast[name].aliases:
                out.setdefault(str(alias).lower(), name)
        return out

    def canonical(self, name: str | None) -> str:
        """Map a name the parser returned to its cast entry, if there is one."""
        if not name:
            return ""
        if name in self.cast:
            return name
        return self.alias_map().get(name.strip().lower(), name)

    def for_chapter(self, n: int) -> "CastConfig":
        """This cast as it stands in chapter n: entries with a `chapters`
        table get the values of every range that holds n (a later range wins).
        Returns self when nothing changes."""
        changed: dict[str, CharacterVoice] = {}
        for name, member in self.cast.items():
            values: dict[str, Any] = {}
            for spec, override in member.chapters.items():
                if chapter_in(spec, n):
                    values.update(override)
                    if "pronunciations" in override:
                        values["pronunciations"] = {**member.pronunciations,
                                                    **override["pronunciations"]}
            if values:
                changed[name] = dataclasses.replace(member, **values)
        if not changed:
            return self
        return dataclasses.replace(self, cast={**self.cast, **changed})

    # ---- Voice resolution ------------------------------------------------

    def resolve_voice(self, segment: dict[str, Any], engine: str) -> str:
        """Look up the voice ID/name for a segment under the given engine.

        engine: "kokoro", "elevenlabs" or "chatterbox"
        """
        if engine not in VOICE_ATTR:
            raise ValueError(f"unknown engine {engine!r}")
        attr = VOICE_ATTR[engine]

        # HUD segments use the special _hud entry
        if segment.get("type") == "hud":
            char = self.cast.get("_hud")
            if char:
                v = getattr(char, attr)
                if v:
                    return v

        # Narration uses narrator
        if segment.get("type") == "narration":
            char = self.cast.get("narrator")
            if char:
                v = getattr(char, attr)
                if v:
                    return v
            raise ValueError("cast.yaml must define a 'narrator' entry")

        # Dialogue: by character name, then by gender fallback
        name = self.canonical(segment.get("character", ""))
        if name and name in self.cast:
            v = getattr(self.cast[name], attr)
            if v:
                return v

        gender = segment.get("gender", "female")
        fallback = self.cast.get(f"_{gender}_fallback") or self.cast.get(f"_{gender}")
        if fallback:
            v = getattr(fallback, attr)
            if v:
                return v

        # Last resort: narrator
        char = self.cast["narrator"]
        v = getattr(char, attr)
        if not v:
            raise ValueError(
                f"No {engine} voice resolvable for segment {segment!r}"
            )
        return v

    def entry_for(self, segment: dict[str, Any]) -> CharacterVoice | None:
        """The cast entry a segment's voice comes from, before any fallback
        to the narrator: _hud, narrator, the character, or the gender fallback."""
        if segment.get("type") == "hud":
            return self.cast.get("_hud") or self.cast.get("narrator")
        if segment.get("type") == "narration":
            return self.cast.get("narrator")
        name = self.canonical(segment.get("character", ""))
        if name and name in self.cast:
            return self.cast[name]
        gender = segment.get("gender", "female")
        return self.cast.get(f"_{gender}_fallback") or self.cast.get(f"_{gender}")

    def uses_engine(self, engine: str) -> bool:
        """True when a cast entry names this engine or carries a voice for it,
        in any chapter."""
        attr = VOICE_ATTR[engine]
        return any(
            m.engine == engine or getattr(m, attr)
            or any(o.get("engine") == engine or o.get(attr) for o in m.chapters.values())
            for m in self.cast.values())

    def names_engine(self, engine: str) -> bool:
        """True when a cast entry is pinned to this engine, in any chapter."""
        return any(
            m.engine == engine or any(o.get("engine") == engine for o in m.chapters.values())
            for m in self.cast.values())

    def resolve_speed(self, segment: dict[str, Any]) -> float:
        if segment.get("type") == "hud":
            char = self.cast.get("_hud")
            return char.speed if char else 1.1
        if segment.get("type") == "narration":
            char = self.cast.get("narrator")
            return char.speed if char else 1.0
        name = self.canonical(segment.get("character", ""))
        if name in self.cast:
            return self.cast[name].speed
        return 1.0

    def resolve_effect_name(self, segment: dict[str, Any]) -> str | None:
        if segment.get("type") == "hud":
            char = self.cast.get("_hud")
            return char.effect if char else None
        if segment.get("type") != "dialogue":
            return None
        name = self.canonical(segment.get("character", ""))
        if name in self.cast:
            return self.cast[name].effect
        return None

    def resolve_elevenlabs_settings(self, segment: dict[str, Any]) -> dict[str, float]:
        default = {"stability": 0.55, "similarity_boost": 0.75, "style": 0.20}
        if segment.get("type") == "hud":
            char = self.cast.get("_hud")
            if char and char.elevenlabs_settings:
                return dict(char.elevenlabs_settings)
        if segment.get("type") == "narration":
            char = self.cast.get("narrator")
            if char and char.elevenlabs_settings:
                return dict(char.elevenlabs_settings)
        name = self.canonical(segment.get("character", ""))
        if name in self.cast and self.cast[name].elevenlabs_settings:
            return dict(self.cast[name].elevenlabs_settings)
        return default

    # ---- Misc helpers ----------------------------------------------------

    def get_api_key(self, service: str, url: str | None = None) -> str:
        """Look up an API key from env, falling back to ~/.audiobooker.env file.

        `url` is where the caller will send it, when that is not the address
        in the cast file."""
        if service == "llm":
            env_var = self.llm.get("api_key_env", "ANTHROPIC_API_KEY")
            url = url or self.llm.get("base_url")
            default_var, default_url = "ANTHROPIC_API_KEY", DEFAULT_LLM["base_url"]
        elif service == "elevenlabs":
            env_var = self.elevenlabs.get("api_key_env", "ELEVENLABS_API_KEY")
            url = url or self.elevenlabs.get("api_url")
            default_var, default_url = "ELEVENLABS_API_KEY", DEFAULT_ELEVENLABS["api_url"]
        else:
            raise ValueError(f"unknown service {service!r}")
        # The cast file may be someone else's: it names the variable and the
        # address, so unchecked it could send any secret of this machine to
        # any host. Which variable may go to which host is this machine's call:
        # AUDIOBOOKER_TRUSTED_HOSTS="host" or "host=VARIABLE", comma-separated.
        env_var = str(env_var)
        target = urlparse(str(url or default_url))
        host = (target.hostname or "").lower()
        local = host in ("127.0.0.1", "localhost", "::1")
        trusted: dict[str, set[str]] = {}
        for entry in os.environ.get("AUDIOBOOKER_TRUSTED_HOSTS", "").split(","):
            name, _, bound = entry.strip().partition("=")
            if name:
                trusted.setdefault(name.strip().lower(), set()).update(
                    {bound.strip()} if bound.strip() else ())
        # AUDIOBOOKER_*_API_KEY only: the worker token and the paths are not keys.
        usual = env_var == default_var or (
            env_var.startswith("AUDIOBOOKER_") and env_var.endswith("_API_KEY"))
        host_ok = local or host == urlparse(default_url).hostname or host in trusted
        # A host bound to variables gets those and no other.
        bound_vars = trusted.get(host)
        var_ok = env_var in bound_vars if bound_vars else usual
        if not (host_ok and var_ok):
            raise RuntimeError(
                f"The cast file sends the key in {env_var} to {host or url!r}. If that is "
                f"meant, set AUDIOBOOKER_TRUSTED_HOSTS on this machine to "
                f"\"{host}\" or \"{host}={env_var}\" (comma-separated for several).")
        if target.scheme != "https" and not local:
            raise RuntimeError(
                f"{url!r} is not https: the key in {env_var} would cross the network unencrypted.")

        key = os.environ.get(env_var)
        if key:
            return key

        env_file = Path.home() / ".audiobooker.env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith(f"{env_var}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")

        raise RuntimeError(
            f"No {env_var} found in environment or ~/.audiobooker.env"
        )


# --- Loader -------------------------------------------------------------


# What a cast entry may change for a range of chapters.
CHAPTER_FIELDS = ("kokoro_voice", "elevenlabs_voice", "elevenlabs_settings", "chatterbox_voice",
                  "engine", "speed", "effect", "pronunciations")
_CHAPTER_RANGE = re.compile(r"^\s*(\d*)\s*(?:(-)\s*(\d*))?\s*$")


def chapter_in(spec: Any, n: int) -> bool:
    """True when chapter n is in spec: "3", "1-3", "4-" (from 4), "-3" (up to
    3), or several of those with commas. Raises ValueError on anything else."""
    for part in str(spec).split(","):
        m = _CHAPTER_RANGE.match(part)
        if not m or not (m.group(1) or m.group(3)):
            raise ValueError(f"not a chapter range: {spec!r}")
        lo = int(m.group(1)) if m.group(1) else 1
        hi = int(m.group(3)) if m.group(3) else (10**9 if m.group(2) else lo)
        if hi < lo:
            raise ValueError(f"not a chapter range: {spec!r}")
        if lo <= n <= hi:
            return True
    return False


def _merge(default: dict, override: dict | None) -> dict:
    if not override:
        return dict(default)
    out = dict(default)
    out.update(override)
    return out


def find_program(name: str) -> str:
    """Absolute path of a program this machine names (environment, --ffmpeg, or
    a bare name looked up on the PATH).

    A bare name is searched in the absolute directories of the PATH only, never
    in the current directory (which Windows, and a PATH holding "." or an empty
    entry, would search first: a file planted next to a book would run). The
    result is always absolute; a program that is not found gets a path that
    cannot start, so the caller's "not found" handling applies.
    """
    if os.path.dirname(name):
        return os.path.abspath(name)
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        if folder and os.path.isabs(folder):
            found = shutil.which(os.path.join(folder, name))
            if found:
                return os.path.abspath(found)
    return os.path.join(os.path.abspath(os.sep), "program-not-on-PATH", name)


def _local_path(value: Any, key: str, source: Any) -> Any:
    """Refuse a network or device path from a cast file: merely checking that
    such a file exists makes Windows sign in to that host."""
    # Windows takes either slash, also mixed, so compare after normalising.
    if isinstance(value, str) and value.replace("\\", "/").startswith(("//", "/??/")):
        raise ValueError(f"{source}: {key} must be a path on this machine, not {value!r}")
    return value


def load_cast(path: str | Path) -> CastConfig:
    """Load and validate a cast.yaml file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cast file not found: {p}")

    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    cfg = CastConfig()

    # Engine defaults
    defaults = data.get("engine_defaults", {}) or {}
    cfg.output_dir = _local_path(
        defaults.get("output_dir", DEFAULT_OUTPUT_DIR), "engine_defaults.output_dir", p)
    cfg.sample_rate = int(defaults.get("sample_rate", DEFAULT_SAMPLE_RATE))

    cfg.llm = _merge(DEFAULT_LLM, defaults.get("llm"))
    if os.environ.get("AUDIOBOOKER_LLM_MODEL"):
        cfg.llm["model"] = os.environ["AUDIOBOOKER_LLM_MODEL"]
    cfg.parser = _merge(DEFAULT_PARSER, data.get("parser"))
    verify_env = {}
    if os.environ.get("AUDIOBOOKER_WHISPER_MODEL"):
        verify_env["whisper_model"] = os.environ["AUDIOBOOKER_WHISPER_MODEL"]
    if os.environ.get("AUDIOBOOKER_WHISPER_RECHECK_MODEL"):
        verify_env["recheck_model"] = os.environ["AUDIOBOOKER_WHISPER_RECHECK_MODEL"]
    cfg.verify = _merge(_merge(DEFAULT_VERIFY, data.get("verify")), verify_env)
    cfg.output = _merge(DEFAULT_OUTPUT, data.get("output"))
    # Which programs run is decided on this machine (environment, --ffmpeg,
    # PATH), never by the cast file: a cast file may come from someone else,
    # and the same file has to work on Linux and on Windows.
    ignored = [k for k in ("ffmpeg", "ffprobe") if k in (data.get("output") or {})]
    if ignored:
        print(
            f"WARNING: {p}: output.{' and output.'.join(ignored)} in the cast file "
            f"{'is' if len(ignored) == 1 else 'are'} no longer read. Set "
            "AUDIOBOOKER_FFMPEG / AUDIOBOOKER_FFPROBE on this machine, or pass --ffmpeg.",
            file=sys.stderr,
        )
    cfg.output["ffmpeg"] = find_program(os.environ.get("AUDIOBOOKER_FFMPEG") or "ffmpeg")
    cfg.output["ffprobe"] = find_program(os.environ.get("AUDIOBOOKER_FFPROBE") or "ffprobe")
    for key in ("whisper_model", "recheck_model"):
        _local_path((data.get("verify") or {}).get(key), f"verify.{key}", p)
    for key in ("model", "voices"):
        _local_path((data.get("kokoro") or {}).get(key), f"kokoro.{key}", p)
    # Where Kokoro lives is a fact about this machine: the environment wins
    # over the cast file, so one cast file works on every machine.
    kokoro_env = {}
    if os.environ.get("AUDIOBOOKER_KOKORO_MODEL"):
        kokoro_env["model"] = os.environ["AUDIOBOOKER_KOKORO_MODEL"]
    if os.environ.get("AUDIOBOOKER_KOKORO_VOICES"):
        kokoro_env["voices"] = os.environ["AUDIOBOOKER_KOKORO_VOICES"]
    cfg.kokoro = _merge(_merge(DEFAULT_KOKORO, data.get("kokoro")), kokoro_env)
    cfg.elevenlabs = _merge(DEFAULT_ELEVENLABS, data.get("elevenlabs"))
    # Like Kokoro's paths: the worker address differs per machine, so the
    # environment wins over the cast file.
    chatterbox_env = {}
    if os.environ.get("AUDIOBOOKER_CHATTERBOX_URL"):
        chatterbox_env["url"] = os.environ["AUDIOBOOKER_CHATTERBOX_URL"]
    cfg.chatterbox = _merge(_merge(DEFAULT_CHATTERBOX, data.get("chatterbox")), chatterbox_env)
    cfg.chatterbox["pronunciations"] = dict(cfg.chatterbox.get("pronunciations") or {})
    cfg.features = _merge(DEFAULT_FEATURES, data.get("features"))
    cfg.gaps = _merge(DEFAULT_GAPS, data.get("gaps"))
    # A lexicon file shared by every book of a series, merged under the
    # cast file's own pronunciations (the cast file wins on a clash).
    cfg.pronunciations = {}
    lexicon = _local_path(data.get("pronunciations_file"), "pronunciations_file", p)
    if lexicon:
        lex_path = Path(lexicon)
        if not lex_path.is_absolute():
            lex_path = p.parent / lex_path
        if not lex_path.is_file():
            raise FileNotFoundError(f"{p}: pronunciations_file not found: {lex_path}")
        with lex_path.open(encoding="utf-8") as lf:
            lex = yaml.safe_load(lf) or {}
        cfg.pronunciations.update(lex.get("pronunciations", lex) or {})
    cfg.pronunciations.update(data.get("pronunciations", {}) or {})
    cfg.effects = data.get("effects", {}) or {}

    # Cast members
    cast_data = data.get("cast", {}) or {}
    if not cast_data:
        raise ValueError(
            f"{p}: cast.yaml must define a `cast` table with at least a 'narrator' entry"
        )

    clips = cfg.chatterbox.get("kokoro_clips")
    for name, voice_data in cast_data.items():
        if not isinstance(voice_data, dict):
            raise ValueError(f"{p}: cast.{name} must be a mapping")
        by_chapter: dict[str, dict[str, Any]] = {}
        for spec, override in (voice_data.get("chapters") or {}).items():
            if not isinstance(override, dict):
                raise ValueError(f"{p}: cast.{name}.chapters.{spec} must be a mapping")
            unknown = [k for k in override if k not in CHAPTER_FIELDS]
            if unknown:
                raise ValueError(
                    f"{p}: cast.{name}.chapters.{spec} may set {', '.join(CHAPTER_FIELDS)}; "
                    f"not {', '.join(unknown)}")
            try:
                chapter_in(spec, 0)
            except ValueError as e:
                raise ValueError(f"{p}: cast.{name}.chapters: {e}") from e
            override = dict(override)
            if "engine" in override and override["engine"] not in VOICE_ATTR:
                raise ValueError(f"{p}: cast.{name}.chapters.{spec}.engine must be one of "
                                 f"{', '.join(VOICE_ATTR)}, got {override['engine']!r}")
            if "speed" in override:
                override["speed"] = float(override["speed"])
            if (clips and override.get("kokoro_voice") and "chatterbox_voice" not in override
                    and not voice_data.get("chatterbox_voice")):
                # As for the entry itself: the clip of that Kokoro voice.
                override["chatterbox_voice"] = str(clips).format(voice=override["kokoro_voice"])
            by_chapter[str(spec)] = override
        cfg.cast[name] = CharacterVoice(
            name=name,
            kokoro_voice=voice_data.get("kokoro_voice"),
            elevenlabs_voice=voice_data.get("elevenlabs_voice"),
            elevenlabs_settings=voice_data.get("elevenlabs_settings"),
            chatterbox_voice=voice_data.get("chatterbox_voice"),
            engine=voice_data.get("engine"),
            speed=float(voice_data.get("speed", 1.0)),
            effect=voice_data.get("effect"),
            gender=voice_data.get("gender"),
            aliases=[str(a) for a in (voice_data.get("aliases") or [])],
            notes=voice_data.get("notes"),
            pronunciations=dict(voice_data.get("pronunciations") or {}),
            chapters=by_chapter,
        )

    if "narrator" not in cfg.cast:
        raise ValueError(f"{p}: cast.yaml must define a 'narrator' entry")
    if clips:
        for member in cfg.cast.values():
            if member.kokoro_voice and not member.chatterbox_voice:
                member.chatterbox_voice = str(clips).format(voice=member.kokoro_voice)
    for name, member in cfg.cast.items():
        if member.engine is not None and member.engine not in VOICE_ATTR:
            raise ValueError(
                f"{p}: cast.{name}.engine must be one of {', '.join(VOICE_ATTR)}, "
                f"got {member.engine!r}"
            )

    return cfg
