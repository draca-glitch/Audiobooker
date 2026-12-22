"""Chatterbox Turbo worker: keeps the model loaded and answers over HTTP.

Chatterbox pins its own torch, transformers and numpy, so it lives in a
separate virtual environment and audiobooker talks to it over HTTP. This
file is self-contained (standard library plus torch and chatterbox-tts) and
is started with that environment's interpreter, on the machine that has
the GPU:

    /path/to/chatterbox/venv/bin/python chatterbox_worker.py --voices-dir voices/

Endpoints:
    GET  /health   model, package version, device, sample rate
    GET  /voices   reference clips in the voices folder, with their SHA-256
    POST /synth    {"text": ..., "voice": "mera.wav", "seed": 42, "speed": 1.0} -> audio/wav

With the eastblue fork of Chatterbox installed, `speed` is applied and a piece
the model cut short is answered with 422. Upstream 0.1.7 ignores speed.

A voice is a reference clip (longer than 5 seconds) in the voices folder,
named by its file name. The default bind address is 127.0.0.1: reach a worker
on another machine through an SSH tunnel. Requests must name a known host
(loopback, or the --host address) and must not come from a web page, which
keeps a browser on the same machine from being used to reach the worker.
Binding to anything but loopback requires a token (--token or
AUDIOBOOKER_CHATTERBOX_TOKEN), sent by the client as a bearer token.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import struct
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_NAME = "chatterbox-turbo"
CLIP_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
MAX_TEXT_CHARS = 2000
PEAK_LIMIT = 0.98


def clip_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def list_voices(voices_dir: Path) -> dict[str, dict[str, str]]:
    """Reference clips directly in voices_dir: file name -> {"sha256": ...}."""
    out: dict[str, dict[str, str]] = {}
    for p in sorted(voices_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES:
            out[p.name] = {"sha256": clip_sha256(p)}
    return out


def resolve_voice(voices_dir: Path, name: str) -> Path:
    """The clip a voice name stands for. Only a plain file name is accepted."""
    if not name or name != Path(name).name or name.startswith("."):
        raise ValueError(f"voice must be a file name in the voices folder, got {name!r}")
    path = voices_dir / name
    if not path.is_file() or path.suffix.lower() not in CLIP_SUFFIXES:
        raise FileNotFoundError(f"no reference clip {name!r} in {voices_dir}")
    return path


def limit_peak(samples: list[float], limit: float = PEAK_LIMIT) -> list[float]:
    """Scale the whole clip down when its peak would clip in 16-bit PCM."""
    peak = max((abs(s) for s in samples), default=0.0)
    if peak <= limit or peak == 0.0:
        return samples
    scale = limit / peak
    return [s * scale for s in samples]


def wav_bytes(samples: list[float], sample_rate: int) -> bytes:
    """Mono 16-bit PCM WAV."""
    pcm = struct.pack(
        f"<{len(samples)}h",
        *(max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm)
    return buf.getvalue()


class CutOff(RuntimeError):
    """The model stopped before the text was finished."""


class Synth:
    """The loaded model plus one prepared voice per reference clip."""

    def __init__(self, voices_dir: Path, device: str = "cuda"):
        self.voices_dir = voices_dir
        self.device = device
        self._model = None
        self._conds: dict[tuple[str, str], object] = {}
        self._lock = threading.Lock()
        self._extras: frozenset[str] | None = None

    def extras(self) -> frozenset[str]:
        """Arguments the installed generate() takes beyond upstream 0.1.7.
        The eastblue fork adds speed and on_truncation; upstream has neither."""
        if self._extras is None:
            import inspect

            params = inspect.signature(self.load().generate).parameters
            self._extras = frozenset({"speed", "on_truncation"} & set(params))
        return self._extras

    def load(self):
        if self._model is None:
            from chatterbox.tts_turbo import ChatterboxTurboTTS

            self._model = ChatterboxTurboTTS.from_pretrained(device=self.device)
        return self._model

    @staticmethod
    def package_version() -> str:
        from importlib import metadata

        try:
            return metadata.version("chatterbox-tts")
        except metadata.PackageNotFoundError:
            return "unknown"

    def health(self) -> dict[str, object]:
        model = self.load()
        return {
            "ok": True,
            "model": MODEL_NAME,
            "version": self.package_version(),
            "device": self.device,
            "sample_rate": int(model.sr),
            "speed": "speed" in self.extras(),
        }

    def synth(self, text: str, voice: str, seed: int, speed: float = 1.0) -> tuple[bytes, str]:
        """Render text in a voice. Returns (WAV bytes, SHA-256 of the clip).

        Raises CutOff when the model reports that it stopped before the end of
        the text (fork only; upstream cannot tell)."""
        import torch

        clip = resolve_voice(self.voices_dir, voice)
        sha = clip_sha256(clip)
        with self._lock:
            model = self.load()
            key = (voice, sha)
            # inference_mode matters for the cached voices: without it each
            # one keeps its autograd graph on the GPU (chatterbox-tts 0.1.7),
            # and about ten voices run a 6 GB card out of memory.
            with torch.inference_mode():
                if key not in self._conds:
                    model.prepare_conditionals(str(clip))
                    self._conds[key] = model.conds
                model.conds = self._conds[key]
                # Sampling is random: the same seed gives the same audio again.
                torch.manual_seed(int(seed))
                if self.device.startswith("cuda"):
                    torch.cuda.manual_seed_all(int(seed))
                kwargs: dict[str, object] = {}
                if "speed" in self.extras():
                    kwargs["speed"] = float(speed)
                if "on_truncation" in self.extras():
                    kwargs["on_truncation"] = "raise"
                try:
                    audio = model.generate(text, **kwargs)
                except RuntimeError as e:
                    if "cut off" in str(e):
                        raise CutOff(str(e)) from e
                    raise
                samples = audio.squeeze().detach().cpu().float().tolist()
            sr = int(model.sr)
        return wav_bytes(limit_peak(samples), sr), sha


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def host_name(header: str) -> str:
    """The host part of a Host header, without port or IPv6 brackets."""
    header = (header or "").strip().lower()
    if header.startswith("["):
        return header[1:].split("]", 1)[0]
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def make_handler(synth: Synth, allowed_hosts: frozenset[str] = LOOPBACK_HOSTS,
                 token: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "audiobooker-chatterbox/1"
        # A connection that sends nothing must not hold the worker.
        timeout = 30

        def _refused(self) -> bool:
            """Answer and return True when the request may not be served."""
            # A page in a browser can aim a request at a local port (directly,
            # or through a host name rebound to 127.0.0.1). Such a request
            # carries the page's Origin or a foreign Host; ours carry neither.
            if host_name(self.headers.get("Host", "")) not in allowed_hosts:
                self._json(403, {"error": "unknown Host"})
                return True
            if self.headers.get("Origin"):
                self._json(403, {"error": "requests from web pages are refused"})
                return True
            if token is not None:
                sent = self.headers.get("Authorization", "")
                if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
                    self._json(401, {"error": "missing or wrong token"})
                    return True
            return False

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self._refused():
                return
            try:
                if self.path == "/health":
                    self._json(200, synth.health())
                elif self.path == "/voices":
                    self._json(200, {"voices": list_voices(synth.voices_dir)})
                else:
                    self._json(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": f"{e.__class__.__name__}: {e}"})

        def do_POST(self):  # noqa: N802
            if self._refused():
                return
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() \
                    != "application/json":
                self._json(415, {"error": "Content-Type must be application/json"})
                return
            if self.path != "/synth":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 1 << 20:
                    raise ValueError("request body missing or too large")
                req = json.loads(self.rfile.read(length))
                text = str(req.get("text") or "").strip()
                if not text:
                    raise ValueError("text is empty")
                if len(text) > MAX_TEXT_CHARS:
                    raise ValueError(f"text longer than {MAX_TEXT_CHARS} characters")
                voice = str(req.get("voice") or "")
                seed = int(req.get("seed", 42))
                speed = float(req.get("speed", 1.0))
                if not 0.5 <= speed <= 2.0:
                    raise ValueError("speed must be between 0.5 and 2.0")
                # Checked before the model is touched, so a bad name is a 4xx.
                resolve_voice(synth.voices_dir, voice)
            except (ValueError, FileNotFoundError, json.JSONDecodeError) as e:
                self._json(400, {"error": str(e)})
                return
            try:
                body, sha = synth.synth(text, voice, seed, speed)
            except CutOff as e:
                # Not a server fault and not worth a retry: same seed, same result.
                self._json(422, {"error": str(e)})
                return
            except Exception as e:  # noqa: BLE001
                self._json(500, {"error": f"{e.__class__.__name__}: {e}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Voice-Sha256", sha)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):  # quiet: one line per request is noise
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chatterbox Turbo worker for audiobooker")
    ap.add_argument("--voices-dir", required=True, help="Folder with the reference clips")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8391)
    ap.add_argument("--device", default="cuda", help="cuda, cuda:0 or cpu")
    ap.add_argument("--token", default=os.environ.get("AUDIOBOOKER_CHATTERBOX_TOKEN"),
                    help="Bearer token clients must send. Required unless --host is loopback. "
                         "Prefer the environment variable: an argument shows in the process list")
    args = ap.parse_args(argv)

    if host_name(args.host) not in LOOPBACK_HOSTS and not args.token:
        print("ERROR: --host is not loopback, so a token is required "
              "(--token or AUDIOBOOKER_CHATTERBOX_TOKEN)", file=sys.stderr)
        return 1

    voices_dir = Path(args.voices_dir).expanduser().resolve()
    if not voices_dir.is_dir():
        print(f"ERROR: voices folder not found: {voices_dir}", file=sys.stderr)
        return 1
    synth = Synth(voices_dir, device=args.device)
    print(f"Loading {MODEL_NAME} on {args.device}...", flush=True)
    info = synth.health()
    print(f"Ready: chatterbox-tts {info['version']}, {info['sample_rate']} Hz, "
          f"{len(list_voices(voices_dir))} voice clips in {voices_dir}", flush=True)
    allowed = LOOPBACK_HOSTS | {host_name(args.host)}
    # A thread per connection, so an idle one holds nothing; the model itself
    # takes one request at a time (Synth's lock).
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((args.host, args.port),
                        make_handler(synth, allowed, args.token or None))
    print(f"Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
