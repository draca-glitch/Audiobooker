"""Chatterbox engine: the worker's HTTP layer, the client and the render path.

The model itself is not loaded here. A stand-in for the worker's Synth class
returns a tone whose length follows the text, behind the real HTTP handler.
"""

from __future__ import annotations

import math
import threading
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import pytest

from audiobooker import chatterbox_worker as worker
from audiobooker.config import load_cast
from audiobooker.effects import EffectRegistry
from audiobooker.gen import _plan_segment, _segment_cache_key, make_chatterbox, render_segments
from audiobooker.text import split_for_tts
from audiobooker.tts import ChatterboxEngine


class FakeSynth(worker.Synth):
    """Synth without a model: 0.06 s of tone per character, or less when told."""

    def __init__(self, voices_dir: Path, seconds_per_char: float = 0.06):
        super().__init__(voices_dir, device="cpu")
        self.seconds_per_char = seconds_per_char
        self.requests: list[tuple[str, str, int]] = []
        self.speeds: list[float] = []
        self.has_speed = False
        self.cut_off = False

    def health(self):
        return {"ok": True, "model": worker.MODEL_NAME, "version": "0.0-test",
                "device": "cpu", "sample_rate": 24000, "speed": self.has_speed}

    def synth(self, text: str, voice: str, seed: int, speed: float = 1.0):
        clip = worker.resolve_voice(self.voices_dir, voice)
        self.requests.append((text, voice, seed))
        self.speeds.append(speed)
        if self.cut_off:
            raise worker.CutOff("the audio is cut off")
        n = int(24000 * self.seconds_per_char * len(text) / speed)
        samples = [1.5 * math.sin(i / 20.0) for i in range(n)]  # peaks above 1.0
        return worker.wav_bytes(worker.limit_peak(samples), 24000), worker.clip_sha256(clip)


@pytest.fixture
def voices_dir(tmp_path):
    d = tmp_path / "voices"
    d.mkdir()
    (d / "narrator.wav").write_bytes(b"narrator clip")
    (d / "alice.wav").write_bytes(b"alice clip")
    (d / "notes.txt").write_text("not a clip")
    return d


@pytest.fixture
def served(voices_dir):
    synth = FakeSynth(voices_dir)
    server = HTTPServer(("127.0.0.1", 0), worker.make_handler(synth))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield synth, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def cast_cfg(tmp_path):
    p = tmp_path / "cast.yaml"
    p.write_text("""
chatterbox:
  seed: 7
  pronunciations:
    Aeshadun: Eye-shah-doon
pronunciations:
  Aeshadun: Ay-sha-doon
  Khalthis: Kal-thiss
cast:
  narrator:
    kokoro_voice: am_michael
    chatterbox_voice: narrator.wav
    speed: 0.95
  Alice:
    kokoro_voice: af_bella
    chatterbox_voice: alice.wav
  Bob:
    kokoro_voice: am_liam
""")
    return load_cast(p)


# --- Splitting ----------------------------------------------------------


def test_split_keeps_short_text_whole():
    assert split_for_tts("One short line.", 300) == ["One short line."]
    assert split_for_tts("   ", 300) == []


def test_split_breaks_at_sentence_ends_and_loses_nothing():
    text = ("The inn had been quiet since dusk. Rain ran down the shutters. "
            '"You came a long way," he said. "I came for the truth," she answered. ') * 6
    pieces = split_for_tts(text, 120)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)
    assert " ".join(pieces) == " ".join(text.split())
    assert all(p[-1] in '.!?"' for p in pieces)


def test_split_long_sentence_at_clauses_then_words():
    sentence = "word " * 30 + "and then, after a while, " + "more " * 30 + "end."
    pieces = split_for_tts(sentence, 80)
    assert all(len(p) <= 80 for p in pieces)
    assert " ".join(pieces) == " ".join(sentence.split())
    assert "".join(split_for_tts("x" * 250, 100)) == "x" * 250


# --- Worker helpers -----------------------------------------------------


def test_worker_lists_only_clips(voices_dir):
    voices = worker.list_voices(voices_dir)
    assert sorted(voices) == ["alice.wav", "narrator.wav"]
    assert len(voices["alice.wav"]["sha256"]) == 64


@pytest.mark.parametrize("name", ["", "../secret.wav", "/etc/passwd", "sub/alice.wav", ".hidden.wav"])
def test_worker_refuses_paths_as_voice(voices_dir, name):
    with pytest.raises(ValueError):
        worker.resolve_voice(voices_dir, name)


def test_worker_unknown_clip(voices_dir):
    with pytest.raises(FileNotFoundError):
        worker.resolve_voice(voices_dir, "nobody.wav")
    with pytest.raises(FileNotFoundError):
        worker.resolve_voice(voices_dir, "notes.txt")


def test_limit_peak_scales_only_when_needed():
    assert worker.limit_peak([0.1, -0.5]) == [0.1, -0.5]
    out = worker.limit_peak([0.53, -1.06])
    assert max(abs(s) for s in out) == pytest.approx(worker.PEAK_LIMIT)
    assert out[0] / out[1] == pytest.approx(0.53 / -1.06)


# --- Client against the HTTP handler ------------------------------------


def test_client_reads_info_and_voices(served):
    _, url = served
    engine = ChatterboxEngine(url)
    assert engine.model_version() == "chatterbox-turbo@0.0-test"
    assert len(engine.voice_sha("alice.wav")) == 64
    with pytest.raises(RuntimeError, match="no reference clip"):
        engine.voice_sha("nobody.wav")


def test_client_synth_returns_unclipped_audio(served):
    synth, url = served
    samples, sr = ChatterboxEngine(url, seed=7).synth("Hello there, how are you today?", "alice.wav")
    assert sr == 24000
    assert samples.dtype == np.float32
    assert float(np.abs(samples).max()) <= 1.0
    assert synth.requests == [("Hello there, how are you today?", "alice.wav", 7)]


def test_client_splits_long_text_and_joins_with_pause(served):
    synth, url = served
    text = "This is one sentence of the passage. " * 12
    engine = ChatterboxEngine(url, max_chars=100, join_pause=0.5)
    samples, sr = engine.synth(text, "narrator.wav")
    sent = [r[0] for r in synth.requests]
    assert len(sent) > 1 and all(len(t) <= 100 for t in sent)
    assert " ".join(sent) == " ".join(text.split())
    spoken = sum(int(24000 * 0.06 * len(t)) for t in sent)
    assert len(samples) == spoken + (len(sent) - 1) * int(sr * 0.5)


def test_client_fails_on_cut_off_audio(served):
    synth, url = served
    synth.seconds_per_char = 0.005  # far too short for the text
    with pytest.raises(RuntimeError, match="cut off"):
        ChatterboxEngine(url).synth("A sentence long enough that the length check applies.", "alice.wav")


def test_client_reports_refused_request(served):
    _, url = served
    with pytest.raises(RuntimeError, match="refused"):
        ChatterboxEngine(url).synth("Hello.", "../alice.wav")


def test_client_names_the_worker_when_it_is_down():
    engine = ChatterboxEngine("http://127.0.0.1:9", timeout=1)
    with pytest.raises(RuntimeError, match="did not answer"):
        engine.info()


# --- Config and render path ---------------------------------------------


def test_cast_loads_chatterbox_fields(cast_cfg, monkeypatch, tmp_path):
    assert cast_cfg.cast["Alice"].chatterbox_voice == "alice.wav"
    assert cast_cfg.chatterbox["seed"] == 7
    assert cast_cfg.chatterbox["url"] == "http://127.0.0.1:8391"
    assert make_chatterbox(cast_cfg, "kokoro") is None
    assert make_chatterbox(cast_cfg, "chatterbox").seed == 7
    monkeypatch.setenv("AUDIOBOOKER_CHATTERBOX_URL", "http://gpu-box:8391")
    p = tmp_path / "c.yaml"
    p.write_text("cast:\n  narrator:\n    chatterbox_voice: n.wav\n")
    assert load_cast(p).chatterbox["url"] == "http://gpu-box:8391"


def test_voice_falls_back_to_narrator_clip(cast_cfg):
    bob = {"type": "dialogue", "character": "Bob", "gender": "male", "text": "Hi."}
    assert cast_cfg.resolve_voice(bob, "chatterbox") == "narrator.wav"
    with pytest.raises(ValueError):
        cast_cfg.resolve_voice(bob, "nonsense")


def test_plan_carries_clip_hash_and_model(served, cast_cfg):
    _, url = served
    engine = ChatterboxEngine(url, seed=7)
    seg = {"type": "dialogue", "character": "Alice", "text": "Hello."}
    plan = _plan_segment(seg, cast_cfg, "chatterbox", engine)
    assert plan["engine"] == "chatterbox" and plan["voice"] == "alice.wav"
    assert plan["seed"] == 7 and plan["model"] == "chatterbox-turbo@0.0-test"
    other = dict(plan, voice_sha="0" * 64)
    assert _segment_cache_key(seg, plan, None, {}) != _segment_cache_key(seg, other, None, {})


def test_render_uses_chatterbox_and_its_pronunciations(served, cast_cfg, tmp_path, voices_dir):
    synth, url = served
    engine = ChatterboxEngine(url, seed=7)
    segments = [
        {"type": "narration", "text": "Aeshadun lay ahead, past Khalthis."},
        {"type": "dialogue", "character": "Alice", "text": "We made it."},
    ]
    effects = EffectRegistry(cast_cfg.effects)
    seg_dir = tmp_path / "segs"
    paths = render_segments(segments, seg_dir, cast_cfg, "chatterbox", None, None,
                            effects, chatterbox=engine)
    assert len(paths) == 2
    assert [r[1] for r in synth.requests] == ["narrator.wav", "alice.wav"]
    # The engine's own respelling wins, the shared one still applies.
    assert "Eye-shah-doon" in synth.requests[0][0] and "Kal-thiss" in synth.requests[0][0]

    # Unchanged inputs: nothing is rendered again.
    render_segments(segments, seg_dir, cast_cfg, "chatterbox", None, None,
                    effects, chatterbox=engine)
    assert len(synth.requests) == 2

    # A new clip under the same file name renders that voice again.
    (voices_dir / "alice.wav").write_bytes(b"a different alice clip")
    render_segments(segments, seg_dir, cast_cfg, "chatterbox", None, None,
                    effects, chatterbox=ChatterboxEngine(url, seed=7))
    assert [r[1] for r in synth.requests[2:]] == ["alice.wav"]


# --- Hybrid with Chatterbox, and levelling ------------------------------


@pytest.fixture
def hybrid_cfg(tmp_path):
    p = tmp_path / "hybrid.yaml"
    p.write_text("""
output:
  level_dbfs: -23
cast:
  narrator:
    kokoro_voice: am_michael
    chatterbox_voice: narrator.wav
  Alice:
    kokoro_voice: af_bella
    chatterbox_voice: alice.wav
  Bob:
    kokoro_voice: am_liam
  Carol:
    kokoro_voice: af_sky
    chatterbox_voice: alice.wav
    elevenlabs_voice: voice-carol
  Dave:
    kokoro_voice: am_adam
    chatterbox_voice: alice.wav
    engine: kokoro
  _male_fallback:
    kokoro_voice: am_liam
""")
    return load_cast(p)


def _who(cfg, name, **extra):
    seg = {"type": "dialogue", "character": name, "text": "x", **extra}
    return _plan_segment(seg, cfg, "hybrid")["engine"]


def test_hybrid_routes_each_character_to_its_best_voice(hybrid_cfg):
    assert _plan_segment({"type": "narration", "text": "x"}, hybrid_cfg, "hybrid")["engine"] == "kokoro"
    assert _who(hybrid_cfg, "Alice") == "chatterbox"
    assert _who(hybrid_cfg, "Bob") == "kokoro"
    assert _who(hybrid_cfg, "Carol") == "elevenlabs"
    assert _who(hybrid_cfg, "Dave") == "kokoro"  # the entry's own choice wins
    # Nobody in the cast: the gender fallback's voice decides, here Kokoro.
    assert _who(hybrid_cfg, "A stranger", gender="male") == "kokoro"


def test_narrator_can_be_moved_to_chatterbox(hybrid_cfg):
    hybrid_cfg.cast["narrator"].engine = "chatterbox"
    plan = _plan_segment({"type": "narration", "text": "x"}, hybrid_cfg, "hybrid")
    assert plan["engine"] == "chatterbox" and plan["voice"] == "narrator.wav"


def test_unknown_engine_in_cast_is_refused(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("cast:\n  narrator:\n    kokoro_voice: am_michael\n    engine: festival\n")
    with pytest.raises(ValueError, match="engine must be one of"):
        load_cast(p)


def test_hybrid_builds_only_the_engines_the_cast_uses(hybrid_cfg, monkeypatch):
    from audiobooker import gen

    assert hybrid_cfg.uses_engine("chatterbox") and hybrid_cfg.uses_engine("elevenlabs")
    assert make_chatterbox(hybrid_cfg, "hybrid") is not None
    del hybrid_cfg.cast["Carol"]
    assert not hybrid_cfg.uses_engine("elevenlabs")
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(gen, "KokoroEngine", lambda *a, **k: object())
    monkeypatch.setattr(hybrid_cfg, "get_api_key", lambda service: (_ for _ in ()).throw(RuntimeError))
    kokoro, el = gen.make_engines(hybrid_cfg, "hybrid")
    assert kokoro is not None and el is None  # no API key needed


class _Kokoro:
    def __init__(self, amplitude):
        self.amplitude = amplitude
        self.calls = 0

    def synth(self, text, voice, speed=1.0):
        self.calls += 1
        t = np.arange(12000, dtype=np.float32)
        return (self.amplitude * np.sin(t / 15.0)).astype(np.float32), 24000


def test_hybrid_render_mixes_engines_at_one_level(served, hybrid_cfg, tmp_path):
    import soundfile as sf

    synth, url = served
    del hybrid_cfg.cast["Carol"]
    kokoro = _Kokoro(amplitude=0.02)  # far quieter than the Chatterbox stand-in
    segments = [
        {"type": "narration", "text": "The road ran on past the mill."},
        {"type": "dialogue", "character": "Alice", "text": "We made it, at last."},
        {"type": "dialogue", "character": "Bob", "text": "So we did."},
    ]
    paths = render_segments(segments, tmp_path / "segs", hybrid_cfg, "hybrid", kokoro, None,
                            EffectRegistry(hybrid_cfg.effects),
                            chatterbox=ChatterboxEngine(url))
    assert kokoro.calls == 2 and [r[1] for r in synth.requests] == ["alice.wav"]

    def voiced_dbfs(path):
        x, _ = sf.read(path, dtype="float32")
        x = x[np.abs(x) > 1e-4]
        return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    levels = [voiced_dbfs(p) for p in paths]
    assert max(levels) - min(levels) < 1.0
    assert all(abs(lv + 23) < 1.0 for lv in levels)


def test_hybrid_segment_without_its_engine_fails_before_rendering(hybrid_cfg, tmp_path):
    seg = [{"type": "dialogue", "character": "Alice", "text": "Hello."}]
    with pytest.raises(RuntimeError, match="needs the chatterbox engine"):
        render_segments(seg, tmp_path / "s", hybrid_cfg, "hybrid", _Kokoro(0.1), None,
                        EffectRegistry(hybrid_cfg.effects))


def test_level_speech_ignores_pauses_and_respects_the_peak():
    from audiobooker.effects import level_speech

    tone = (0.05 * np.sin(np.arange(24000) / 15.0)).astype(np.float32)
    padded = np.concatenate([tone, np.zeros(48000, dtype=np.float32)])
    a, b = level_speech(tone, -23, 24000), level_speech(padded, -23, 24000)
    assert np.abs(a).max() == pytest.approx(np.abs(b).max(), rel=0.01)
    assert np.abs(level_speech(tone, 0, 24000)).max() <= 0.95 + 1e-6
    silence = np.zeros(2400, dtype=np.float32)
    assert np.array_equal(level_speech(silence, -23, 24000), silence)


# --- Worker request checks ----------------------------------------------


def _serve(voices_dir, **kw):
    server = HTTPServer(("127.0.0.1", 0), worker.make_handler(FakeSynth(voices_dir), **kw))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_worker_refuses_foreign_host_origin_and_content_type(voices_dir):
    import httpx

    server, url = _serve(voices_dir)
    try:
        body = {"text": "Hello.", "voice": "alice.wav"}
        assert httpx.get(f"{url}/health").status_code == 200
        assert httpx.get(f"{url}/health", headers={"Host": "localhost:1234"}).status_code == 200
        assert httpx.get(f"{url}/voices", headers={"Host": "evil.example"}).status_code == 403
        assert httpx.post(f"{url}/synth", json=body,
                          headers={"Origin": "https://evil.example"}).status_code == 403
        assert httpx.post(f"{url}/synth", content='{"text":"x","voice":"alice.wav"}',
                          headers={"Content-Type": "text/plain"}).status_code == 415
        assert httpx.post(f"{url}/synth", json=body).status_code == 200
    finally:
        server.shutdown()
        server.server_close()


def test_worker_token(voices_dir):
    server, url = _serve(voices_dir, token="s3cret")
    try:
        with pytest.raises(RuntimeError, match="did not answer"):
            ChatterboxEngine(url, timeout=5).info()
        engine = ChatterboxEngine(url, token="s3cret")
        assert engine.info()["ok"]
        assert engine.synth("Hello there.", "alice.wav")[1] == 24000
    finally:
        server.shutdown()
        server.server_close()


def test_worker_wants_a_token_off_loopback(voices_dir, monkeypatch, capsys):
    monkeypatch.delenv("AUDIOBOOKER_CHATTERBOX_TOKEN", raising=False)
    assert worker.main(["--voices-dir", str(voices_dir), "--host", "0.0.0.0"]) == 1
    assert "token is required" in capsys.readouterr().err
    assert worker.host_name("[::1]:8391") == "::1" and worker.host_name("Localhost:80") == "localhost"


# --- Fork features, Kokoro clones, staying on Kokoro --------------------


def test_speed_reaches_a_worker_that_has_it(served, cast_cfg, tmp_path):
    synth, url = served
    seg = [{"type": "narration", "text": "The road ran on past the mill and over the hill."}]
    effects = EffectRegistry(cast_cfg.effects)

    # Upstream build: no speed, the plan leaves it out.
    engine = ChatterboxEngine(url)
    assert "speed" not in _plan_segment(seg[0], cast_cfg, "chatterbox", engine)
    render_segments(seg, tmp_path / "a", cast_cfg, "chatterbox", None, None, effects, chatterbox=engine)
    assert synth.speeds == [1.0]

    # Fork build: the narrator's 0.95 is sent and is part of the cache key.
    synth.has_speed = True
    engine = ChatterboxEngine(url)
    assert _plan_segment(seg[0], cast_cfg, "chatterbox", engine)["speed"] == 0.95
    render_segments(seg, tmp_path / "a", cast_cfg, "chatterbox", None, None, effects, chatterbox=engine)
    assert synth.speeds == [1.0, 0.95]


def test_cut_off_reported_by_the_worker_fails_the_segment(served):
    synth, url = served
    synth.cut_off = True
    with pytest.raises(RuntimeError, match="cut off"):
        ChatterboxEngine(url).synth("Hello there.", "alice.wav")
    assert len(synth.requests) == 1  # no retry: the same seed gives the same result


def test_kokoro_voices_get_clone_clips_by_default(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("""
chatterbox:
  kokoro_clips: "{voice}.wav"
cast:
  narrator:
    kokoro_voice: am_michael
    chatterbox_voice: michael_ref.wav
  John:
    kokoro_voice: am_fenrir
  Mera:
    kokoro_voice: af_bella
    chatterbox_voice: mera_british.flac
  _hud:
    kokoro_voice: af_nova
    engine: kokoro
""")
    cfg = load_cast(p)
    assert cfg.cast["narrator"].chatterbox_voice == "michael_ref.wav"
    assert cfg.cast["John"].chatterbox_voice == "am_fenrir.wav"
    assert cfg.cast["Mera"].chatterbox_voice == "mera_british.flac"
    # An entry pinned to Kokoro stays there in a Chatterbox render.
    plan = lambda seg: _plan_segment(seg, cfg, "chatterbox")
    assert plan({"type": "hud", "text": "Level up."}) == {
        "engine": "kokoro", "voice": "af_nova", "speed": 1.0, "effect": cfg.resolve_effect_name({"type": "hud"})}
    assert plan({"type": "dialogue", "character": "John", "text": "x"})["voice"] == "am_fenrir.wav"


def test_a_worker_that_drops_the_connection_is_down(monkeypatch):
    import socket

    from audiobooker import retry
    from audiobooker.tts import WorkerDown

    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    # What a dead worker behind an SSH tunnel looks like: the port still
    # accepts, then the connection is closed with nothing sent.
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    stop = threading.Event()

    def accept_and_close():
        listener.settimeout(0.1)
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except OSError:
                continue
            conn.recv(65536)
            conn.close()

    thread = threading.Thread(target=accept_and_close, daemon=True)
    thread.start()
    try:
        engine = ChatterboxEngine(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=5)
        with pytest.raises(WorkerDown, match="rerun"):
            engine.synth_piece("Hello there.", "a.wav")
    finally:
        stop.set()
        thread.join()
        listener.close()


@pytest.mark.parametrize("error", ["ReadTimeout", "ReadError"])
def test_a_worker_that_stops_answering_is_down(monkeypatch, error):
    import httpx

    from audiobooker import retry, tts
    from audiobooker.tts import WorkerDown

    calls = []

    def post(*a, **kw):
        calls.append(1)
        raise getattr(httpx, error)("no answer")

    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    monkeypatch.setattr(tts.httpx, "post", post)
    with pytest.raises(WorkerDown):
        ChatterboxEngine("http://127.0.0.1:9").synth_piece("Hello there.", "a.wav")
    assert len(calls) == 3  # only after the retries
