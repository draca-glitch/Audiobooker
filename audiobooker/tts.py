"""Thin wrappers around the Kokoro, ElevenLabs and Chatterbox TTS engines."""

from __future__ import annotations

import io
from typing import Any

import httpx
import numpy as np

from audiobooker.retry import with_retry
from audiobooker.text import split_for_tts


# --- Kokoro -------------------------------------------------------------


class KokoroEngine:
    """Lazy-loaded Kokoro ONNX TTS engine."""

    def __init__(self, model_path: str, voices_path: str, language: str = "en-us",
                 threads: int | None = None):
        self.model_path = model_path
        self.voices_path = voices_path
        self.language = language
        self.threads = int(threads) if threads else None
        self._kokoro = None

    def _load(self):
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            if self.threads:
                # A capped session, so a render can share the machine with
                # other work (a media server, for one).
                import onnxruntime as rt

                opts = rt.SessionOptions()
                opts.intra_op_num_threads = self.threads
                opts.inter_op_num_threads = 1
                session = rt.InferenceSession(
                    self.model_path, sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._kokoro = Kokoro.from_session(session, self.voices_path)
            else:
                self._kokoro = Kokoro(self.model_path, self.voices_path)
        return self._kokoro

    def voices(self) -> list[str]:
        return sorted(self._load().get_voices())

    def synth(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        kokoro = self._load()
        samples, sample_rate = kokoro.create(
            text, voice=voice, speed=speed, lang=self.language
        )
        return samples, sample_rate


# --- ElevenLabs ---------------------------------------------------------


class ElevenLabsEngine:
    """Stateless ElevenLabs HTTP client."""

    def __init__(
        self,
        api_url: str,
        model: str,
        api_key: str,
        output_format: str = "pcm_24000",
    ):
        self.api_url = api_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.output_format = output_format
        # pcm_24000 → 24kHz, pcm_16000 → 16kHz, etc.
        self.sample_rate = int(output_format.split("_")[-1]) if "_" in output_format else 24000

    def synth(
        self,
        text: str,
        voice_id: str,
        settings: dict[str, float],
    ) -> tuple[np.ndarray, int]:
        url = f"{self.api_url}/{voice_id}"

        def _call() -> bytes:
            resp = httpx.post(
                url,
                params={"output_format": self.output_format},
                headers={
                    "xi-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": self.model,
                    "voice_settings": {
                        "stability": settings.get("stability", 0.55),
                        "similarity_boost": settings.get("similarity_boost", 0.75),
                        "style": settings.get("style", 0.20),
                        "use_speaker_boost": True,
                    },
                },
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0),
            )
            if resp.status_code == 401:
                raise RuntimeError("ElevenLabs: invalid API key")
            # 429 deliberately NOT special-cased: raise_for_status turns it
            # into HTTPStatusError, which with_retry backs off and retries.
            # Converting it to RuntimeError here used to bypass retry
            # entirely, so one rate-limit blip permanently failed a segment.
            resp.raise_for_status()
            return resp.content

        pcm_bytes = with_retry(_call, what="elevenlabs tts")
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, self.sample_rate


# --- Chatterbox ---------------------------------------------------------

# Speech runs at roughly 15 characters a second. Audio shorter than a third
# of that for its text means the model stopped early.
_MIN_SECONDS_PER_CHAR = 1.0 / 45.0
_SHORT_TEXT = 40  # below this the ratio says nothing


class WorkerDown(RuntimeError):
    """The Chatterbox worker cannot be reached. Nothing after this can render."""


class ChatterboxEngine:
    """Client of the Chatterbox worker (audiobooker/chatterbox_worker.py).

    The model runs in its own environment, usually on another machine's GPU,
    and this class only speaks HTTP to it. A voice is the file name of a
    reference clip in the worker's voices folder.
    """

    def __init__(self, url: str, seed: int = 42, max_chars: int = 300,
                 join_pause: float = 0.2, timeout: float = 300.0,
                 token: str | None = None):
        self.url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.seed = int(seed)
        self.max_chars = int(max_chars)
        self.join_pause = float(join_pause)
        self.timeout = float(timeout)
        self._info: dict[str, Any] | None = None
        self._voices: dict[str, dict[str, str]] | None = None

    def _get(self, path: str) -> dict[str, Any]:
        def _call() -> dict[str, Any]:
            resp = httpx.get(f"{self.url}{path}", headers=self._headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()

        try:
            return with_retry(_call, what=f"chatterbox {path}")
        except (httpx.HTTPError, ValueError) as e:
            raise RuntimeError(
                f"Chatterbox worker at {self.url} did not answer {path} "
                f"({e.__class__.__name__}: {e}). Start chatterbox_worker.py, or set "
                f"chatterbox.url in the cast file."
            ) from e

    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = self._get("/health")
        return self._info

    def has_speed(self) -> bool:
        """True when the worker's Chatterbox build has a speed control."""
        return bool(self.info().get("speed"))

    def model_version(self) -> str:
        info = self.info()
        return f"{info.get('model', 'chatterbox')}@{info.get('version', 'unknown')}"

    def voices(self) -> dict[str, dict[str, str]]:
        if self._voices is None:
            self._voices = self._get("/voices").get("voices") or {}
        return self._voices

    def voice_sha(self, voice: str) -> str:
        """SHA-256 of a voice's reference clip, as the worker has it."""
        entry = self.voices().get(voice)
        if not entry:
            raise RuntimeError(
                f"Chatterbox worker at {self.url} has no reference clip {voice!r}; "
                f"it has: {', '.join(sorted(self.voices())) or 'none'}"
            )
        return entry["sha256"]

    def synth_piece(self, text: str, voice: str, speed: float = 1.0,
                    seed: int | None = None) -> tuple[np.ndarray, int]:
        """One request to the worker, no splitting. seed defaults to the engine's."""
        seed = self.seed if seed is None else int(seed)
        import soundfile as sf

        def _call() -> bytes:
            resp = httpx.post(
                f"{self.url}/synth",
                json={"text": text, "voice": voice, "seed": seed, "speed": speed},
                headers=self._headers,
                timeout=httpx.Timeout(connect=15.0, read=self.timeout, write=15.0, pool=15.0),
            )
            if resp.status_code in (400, 422):
                try:
                    detail = resp.json().get("error", resp.text)
                except ValueError:
                    detail = resp.text
                raise RuntimeError(f"Chatterbox worker refused the request: {detail}")
            resp.raise_for_status()
            sha = resp.headers.get("X-Voice-Sha256")
            known = (self._voices or {}).get(voice, {}).get("sha256")
            if sha and known and sha != known:
                raise RuntimeError(
                    f"the worker's reference clip {voice!r} changed during the run; "
                    "start the run again so every segment uses the same clip")
            return resp.content

        try:
            data = with_retry(_call, what="chatterbox tts")
        except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError,
                httpx.ReadTimeout) as e:
            # Behind an SSH tunnel the port still accepts when the worker is
            # gone, and a hung worker only times out. After the retries each
            # of these means every later segment would fail the same way.
            raise WorkerDown(
                f"Chatterbox worker at {self.url} is not reachable or stopped answering "
                f"({e.__class__.__name__}: {e}). Start it and rerun; segments already "
                "rendered are kept.") from e
        samples, sr = sf.read(io.BytesIO(data), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if len(text) >= _SHORT_TEXT and len(samples) / sr < len(text) * _MIN_SECONDS_PER_CHAR / max(speed, 1.0):
            # Text that is not spoken is a hole in the book: fail the segment
            # so the run stops, never write the short audio.
            raise RuntimeError(
                f"Chatterbox returned {len(samples) / sr:.1f}s of audio for "
                f"{len(text)} characters, the output was cut off"
            )
        return samples, int(sr)

    def synth(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        pieces = split_for_tts(text, self.max_chars)
        if not pieces:
            raise ValueError("empty text")
        out: list[np.ndarray] = []
        sr = 24000
        for n, piece in enumerate(pieces):
            samples, sr = self.synth_piece(piece, voice, speed)
            if n:
                out.append(np.zeros(int(sr * self.join_pause), dtype=np.float32))
            out.append(samples)
        return np.concatenate(out), sr


# --- Delivery → settings adjuster ---------------------------------------


_INTENSE_WORDS = (
    "shout", "scream", "angry", "furious", "desperate",
    "panicked", "terrified", "anguished", "explosive",
)
_SOFT_WORDS = (
    "whisper", "quiet", "gentle", "hushed", "barely audible",
    "murmur", "soft", "tender",
)
_COLD_WORDS = ("cold", "threatening", "menacing", "ominous", "sinister")
_SARCASTIC_WORDS = ("sarcastic", "teasing", "mocking", "dry", "ironic")


def adjust_settings_for_delivery(
    base: dict[str, float],
    delivery: str | None,
) -> dict[str, float]:
    """Nudge ElevenLabs voice_settings based on the parser-supplied delivery hint."""
    if not delivery:
        return dict(base)

    settings = dict(base)
    d = delivery.lower()

    if any(w in d for w in _INTENSE_WORDS):
        settings["stability"] = max(0.20, settings["stability"] - 0.20)
        settings["style"] = min(1.0, settings["style"] + 0.25)
    if any(w in d for w in _SOFT_WORDS):
        settings["stability"] = min(0.85, settings["stability"] + 0.15)
        settings["style"] = max(0.0, settings["style"] - 0.10)
    if any(w in d for w in _COLD_WORDS):
        settings["stability"] = max(0.35, settings["stability"] - 0.10)
        settings["style"] = min(1.0, settings["style"] + 0.15)
    if any(w in d for w in _SARCASTIC_WORDS):
        settings["stability"] = max(0.30, settings["stability"] - 0.15)
        settings["style"] = min(1.0, settings["style"] + 0.20)

    return settings
