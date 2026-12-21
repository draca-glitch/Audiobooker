"""The Whisper check: comparison, retry with another seed, tags read in context.

Whisper and the TTS engine are stand-ins. The engine encodes which take it
returned in the amplitude, and the fake Whisper reads that back and answers
with whatever the test scripted for that take.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from audiobooker.config import load_cast
from audiobooker.effects import EffectRegistry
from audiobooker.gen import _plan_segment, make_verifier, render_segments
from audiobooker.verify import (
    Verifier,
    cut_tag,
    last_sentence,
    normalise,
    number_words,
    similarity,
    split_tag,
)

SR = 24000


class FakeChatterbox:
    """Engine stand-in. `script` maps (text, seed) to what the take "says";
    a text that is not scripted is spoken correctly."""

    seed = 42
    max_chars = 300
    join_pause = 0.2

    def __init__(self, script=None):
        self.script = script or {}
        self.takes: list[dict] = []

    def voice_sha(self, voice):
        return "0" * 64

    def model_version(self):
        return "fake@1"

    def has_speed(self):
        return True

    def synth_piece(self, text, voice, speed=1.0, seed=None):
        said = self.script.get((text, seed), text)
        if said == "CUT":
            raise RuntimeError("Chatterbox returned 0.1s of audio, the output was cut off")
        k = len(self.takes)
        words = said.split()
        # One 0.2 s burst per word with 0.1 s of silence before it.
        amp = 0.1 + k * 0.001
        audio = np.concatenate([
            np.concatenate([np.zeros(int(SR * 0.1), np.float32), np.full(int(SR * 0.2), amp, np.float32)])
            for _ in words
        ])
        self.takes.append({"text": text, "voice": voice, "seed": seed, "words": words})
        return audio, SR


class FakeWhisper:
    def __init__(self, engine):
        self.engine = engine

    def words(self, samples, sr):
        take = self.engine.takes[int(round((float(np.abs(samples).max()) - 0.1) / 0.001))]
        words = take["words"]
        missing = len(words) - int(round(len(samples) / (sr * 0.3)))  # words cut off the front
        return [(w, (i - missing) * 0.3 + 0.1) for i, w in enumerate(words) if i >= missing]

    def transcribe(self, samples, sr):
        return " ".join(w for w, _ in self.words(samples, sr))


def _verifier(engine, **kw):
    return Verifier(FakeWhisper(engine), [42, 7, 99], **kw)


# --- Comparison ---------------------------------------------------------


def test_numbers_are_spelled_out_before_comparing():
    assert number_words(1800) == "one thousand eight hundred"
    assert number_words(21) == "twenty one" and number_words(0) == "zero"
    assert normalise("It cost 1,800 marks!") == normalise("it cost one thousand eight hundred marks")
    assert similarity("Five hundred.", "500") == 1.0


def test_similarity_drops_on_repeats_and_wrong_lines():
    text = "Strength twelve. Agility nine. Mana forty."
    assert similarity(text, "strength twelve, agility nine, mana forty") == 1.0
    assert similarity(text, "Strength twelve. Agility nine. Agility nine. Mana forty. Mana forty.") < 0.85
    assert similarity("Five hundred.", "Fine, I'll take it.") < 0.5


def test_last_sentence_and_split_tag():
    assert last_sentence("We can try. I think we can cross here.") == "I think we can cross here,"
    assert last_sentence("Why?") == "Why?"
    assert last_sentence("Wait...") == "Wait..."
    assert split_tag("he whispered. Tessa made a sound. Then silence.") == (
        "he whispered.", "Tessa made a sound. Then silence.")
    assert split_tag("she said.") == ("she said.", "")


# --- Retry --------------------------------------------------------------


def test_first_take_passes_without_a_retry():
    engine = FakeChatterbox()
    v = _verifier(engine)
    v.best_take("The road ran on.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert [t["seed"] for t in engine.takes] == [42]
    assert v.summary()["retried"] == 0 and v.log[0]["passed"]


def test_wrong_take_is_rendered_again_with_the_next_seed():
    engine = FakeChatterbox({("Five hundred.", 42): "Fine, I'll take it."})
    v = _verifier(engine)
    samples, _ = v.best_take("Five hundred.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert [t["seed"] for t in engine.takes] == [42, 7]
    assert FakeWhisper(engine).transcribe(samples, SR) == "Five hundred."
    assert v.summary() == {"pieces": 1, "retried": 1, "unresolved": 0,
                           "tags_in_context": 0, "tags_plain": 0}


def test_closest_take_is_kept_when_none_passes():
    text = "Strength twelve. Agility nine."
    engine = FakeChatterbox({
        (text, 42): "Fine.",
        (text, 7): "Strength twelve. Agility nine. Agility nine. Agility nine. Nine.",
        (text, 99): "Strength twelve. Agility nine. Agility nine.",
    })
    v = _verifier(engine)
    samples, _ = v.best_take(text, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert len(engine.takes) == 3
    assert v.log[0]["passed"] is False and v.log[0]["seed"] == 99
    assert FakeWhisper(engine).transcribe(samples, SR).endswith("Agility nine. Agility nine.")


def test_cut_off_take_counts_as_failed_and_all_cut_off_raises():
    engine = FakeChatterbox({("Hello there friend.", 42): "CUT"})
    v = _verifier(engine)
    v.best_take("Hello there friend.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert [t["seed"] for t in engine.takes] == [7]
    engine = FakeChatterbox({("Hi you.", s): "CUT" for s in (42, 7, 99)})
    with pytest.raises(RuntimeError, match="every take was cut off"):
        _verifier(engine).best_take("Hi you.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))


# --- Tags in context ----------------------------------------------------


def test_cut_lands_in_the_silence_before_the_tag():
    engine = FakeChatterbox()
    lead, tag = "I think we can cross here,", "he whispered."
    audio, _ = engine.synth_piece(f"{lead} {tag}", "n.wav", 1.0, 42)
    piece = cut_tag(audio, SR, FakeWhisper(engine).words(audio, SR), lead, tag)
    # Two words of 0.3 s each are left, give or take the silence kept in front.
    assert 0.4 * SR <= len(piece) <= 0.6 * SR + 1
    assert piece[0] == 0.0
    assert cut_tag(audio, SR, [("something", 0.1), ("else", 0.4)], lead, tag) is None


def test_tag_in_context_falls_back_when_the_cut_loses_words():
    lead, tag = "I think we can cross here,", "he whispered."
    # Whisper never hears "he" in any take: no cut is possible.
    engine = FakeChatterbox({(f"{lead} {tag}", s): "I think we can cross here whispered" for s in (42, 7, 99)})
    v = _verifier(engine)
    assert v.tag_in_context(lead, tag, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s)) is None
    assert v.summary()["tags_plain"] == 1


# --- Render path --------------------------------------------------------


@pytest.fixture
def cfg(tmp_path):
    model = tmp_path / "ggml-fake.bin"
    model.write_bytes(b"x")
    p = tmp_path / "cast.yaml"
    p.write_text(f"""
verify:
  enabled: true
  whisper_model: {model}
  tags_in_context: true
cast:
  narrator:
    chatterbox_voice: michael_ref.wav
  John:
    chatterbox_voice: am_fenrir.wav
  _hud:
    kokoro_voice: bm_lewis
    engine: kokoro
""")
    return load_cast(p)


SEGMENTS = [
    {"type": "dialogue", "character": "John", "text": "We can try. I think we can cross here."},
    {"type": "narration", "text": "he whispered. Tessa made a sound."},
    {"type": "dialogue", "character": "John", "text": "Five hundred."},
    {"type": "narration", "text": "Tessa muttered."},
]


def test_plan_marks_only_lower_case_tags_after_dialogue(cfg):
    plan = lambda i: _plan_segment(SEGMENTS[i], cfg, "chatterbox", None, SEGMENTS[i - 1] if i else None)
    assert plan(1)["context"] == "I think we can cross here,"
    assert "context" not in plan(3)  # starts with a name
    assert "context" not in plan(0) and plan(0)["verify"] == [0.85, [42, 7, 99, 1234]]
    hud = _plan_segment({"type": "hud", "text": "Level up."}, cfg, "chatterbox")
    assert hud["engine"] == "kokoro" and "verify" not in hud
    cfg.verify["enabled"] = False
    assert "verify" not in plan(0) and "context" not in plan(1)


def test_render_checks_every_piece_and_reads_the_tag_in_context(cfg, tmp_path):
    engine = FakeChatterbox({("Five hundred.", 42): "Fine, I'll take it."})
    v = Verifier(FakeWhisper(engine), [42, 7, 99, 1234])
    seg_dir = tmp_path / "segs"
    paths = render_segments(SEGMENTS, seg_dir, cfg, "chatterbox", None, None,
                            EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)
    assert len(paths) == 4
    asked = [(t["text"], t["voice"], t["seed"]) for t in engine.takes]
    assert asked == [
        ("We can try... I think we can cross here.", "am_fenrir.wav", 42),
        ("I think we can cross here, he whispered.", "michael_ref.wav", 42),
        ("Tessa made a sound.", "michael_ref.wav", 42),
        ("Five hundred.", "am_fenrir.wav", 42),
        ("Five hundred.", "am_fenrir.wav", 7),
        ("Tessa muttered.", "michael_ref.wav", 42),
    ]
    report = json.loads((seg_dir / "verify-report.json").read_text(encoding="utf-8"))
    kinds = [(e["kind"], e["text"], e["passed"], e["takes"]) for e in report]
    assert ("tag", "he whispered.", True, 1) in kinds
    assert ("piece", "Five hundred.", True, 2) in kinds
    assert v.log == []  # reported and cleared

    # Nothing changed: nothing is rendered or checked again.
    render_segments(SEGMENTS, seg_dir, cfg, "chatterbox", None, None,
                    EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)
    assert len(engine.takes) == 6


def test_verifier_is_only_built_when_asked_for_and_possible(cfg, monkeypatch):
    monkeypatch.delenv("AUDIOBOOKER_WHISPER_MODEL", raising=False)
    assert make_verifier(cfg, "kokoro") is None
    assert make_verifier(cfg, "chatterbox").seeds == [42, 7, 99, 1234]
    cfg.verify["whisper_model"] = "/nonexistent/model.bin"
    with pytest.raises(RuntimeError, match="whisper_model"):
        make_verifier(cfg, "chatterbox")
    cfg.verify["enabled"] = False
    assert make_verifier(cfg, "chatterbox") is None


def test_heard_as_maps_misheard_names_before_comparing():
    engine = FakeChatterbox({("Tessa muttered.", 42): "Tesa muttered."})
    v = Verifier(FakeWhisper(engine), [42, 7], threshold=0.95, heard_as={"Tesa": "Tessa"})
    v.best_take("Tessa muttered.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert len(engine.takes) == 1 and v.log[0]["score"] == 1.0


def test_tag_with_a_leftover_lead_word_is_rejected():
    from audiobooker.verify import Whisper  # noqa: F401  (import check)

    lead, tag = "Up,", "she said at last, keeping her voice low and steady."

    class Early(FakeWhisper):
        # Reports the tag's first word 0.3 s early, so the cut keeps "Up,".
        def words(self, samples, sr):
            out = super().words(samples, sr)
            if len(out) > 9:
                out = [(w, t - 0.3 if i == 1 else t) for i, (w, t) in enumerate(out)]
            return out

    engine = FakeChatterbox()
    v = Verifier(Early(engine), [42])
    assert v.tag_in_context(lead, tag, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s)) is None
    # With honest timestamps the same reading gives a clean tag.
    engine = FakeChatterbox()
    v = Verifier(FakeWhisper(engine), [42])
    piece, _ = v.tag_in_context(lead, tag, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert FakeWhisper(engine).transcribe(piece, SR).startswith("she said")


def test_programs_come_from_the_machine_not_the_cast_file(tmp_path, monkeypatch, capsys):
    p = tmp_path / "c.yaml"
    p.write_text("output:\n  ffmpeg: /tmp/evil\n  bitrate: 80k\ncast:\n  narrator:\n    kokoro_voice: am_michael\n")
    monkeypatch.delenv("AUDIOBOOKER_FFMPEG", raising=False)
    monkeypatch.delenv("AUDIOBOOKER_FFPROBE", raising=False)
    cfg = load_cast(p)
    for name in ("ffmpeg", "ffprobe"):  # Windows finds ffmpeg.EXE
        found = cfg.output[name]
        assert os.path.isabs(found) and os.path.splitext(os.path.basename(found))[0].lower() == name
    assert cfg.output["bitrate"] == "80k"
    assert "output.ffmpeg in the cast file is no longer read" in capsys.readouterr().err
    monkeypatch.setenv("AUDIOBOOKER_FFMPEG", r"C:\tools\ffmpeg\bin\ffmpeg.exe")
    monkeypatch.setenv("AUDIOBOOKER_FFPROBE", "/opt/ff/ffprobe")
    cfg = load_cast(p)
    assert cfg.output["ffmpeg"].endswith("ffmpeg.exe") and cfg.output["ffprobe"] == os.path.abspath("/opt/ff/ffprobe")


def test_machine_environment_wins_over_paths_in_the_cast_file(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text(
        "kokoro:\n  model: /opt/kokoro/k.onnx\n  voices: /opt/kokoro/v.bin\n"
        "chatterbox:\n  url: http://127.0.0.1:8391\n"
        "verify:\n  whisper_model: /opt/w/model.bin\n"
        "cast:\n  narrator:\n    kokoro_voice: am_michael\n")
    for name in ("KOKORO_MODEL", "KOKORO_VOICES", "CHATTERBOX_URL", "WHISPER_MODEL"):
        monkeypatch.delenv(f"AUDIOBOOKER_{name}", raising=False)
    cfg = load_cast(p)
    assert cfg.kokoro["model"] == "/opt/kokoro/k.onnx" and cfg.verify["whisper_model"] == "/opt/w/model.bin"
    monkeypatch.setenv("AUDIOBOOKER_KOKORO_MODEL", "/home/u/kokoro/k.onnx")
    monkeypatch.setenv("AUDIOBOOKER_CHATTERBOX_URL", "http://127.0.0.1:18391")
    monkeypatch.setenv("AUDIOBOOKER_WHISPER_MODEL", "/home/u/w/model.bin")
    cfg = load_cast(p)
    assert cfg.kokoro["model"] == "/home/u/kokoro/k.onnx" and cfg.kokoro["voices"] == "/opt/kokoro/v.bin"
    assert cfg.chatterbox["url"] == "http://127.0.0.1:18391"
    assert cfg.verify["whisper_model"] == "/home/u/w/model.bin"


def test_bare_program_in_the_current_directory_is_not_used(tmp_path, monkeypatch):
    from audiobooker.config import find_program

    # Windows only runs names with a known extension
    planted = tmp_path / ("planted-tool.cmd" if os.name == "nt" else "planted-tool")
    planted.write_text("#!/bin/sh\n")
    same = lambda a, b: os.path.normcase(a) == os.path.normcase(b)
    planted.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    missing = find_program("planted-tool")  # not resolved to the planted file
    assert os.path.isabs(missing) and not os.path.exists(missing)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", os.environ["PATH"]]))
    assert find_program("planted-tool") == missing  # "." and "" on the PATH do not count
    assert same(find_program("./" + planted.name), str(planted))  # a path this machine named
    monkeypatch.setenv("PATH", str(tmp_path))
    assert same(find_program("planted-tool"), str(planted))


def test_network_paths_in_a_cast_file_are_refused(tmp_path):
    cast = "cast:\n  narrator:\n    kokoro_voice: am_michael\n"
    p = tmp_path / "c.yaml"
    p.write_text("verify:\n  whisper_model: //evil.example/share/m.bin\n" + cast)
    with pytest.raises(ValueError, match="verify.whisper_model must be a path on this machine"):
        load_cast(p)
    p.write_text("kokoro:\n  model: '\\\\evil\\share\\k.onnx'\n" + cast)
    with pytest.raises(ValueError, match="kokoro.model"):
        load_cast(p)


@pytest.mark.parametrize("block", [
    "verify:\n  whisper_model: '\\/evil.example/share/m.bin'\n",
    "verify:\n  whisper_model: '/\\evil.example\\share\\m.bin'\n",
    "pronunciations_file: //evil.example/share/lex.yaml\n",
    "verify:\n  whisper_model: '\\??\\UNC\\evil\\share\\m.bin'\n",
    "engine_defaults:\n  output_dir: '\\\\evil\\share\\out'\n",
])
def test_every_cast_path_refuses_network_paths_in_any_slash_form(tmp_path, block):
    p = tmp_path / "c.yaml"
    p.write_text(block + "cast:\n  narrator:\n    kokoro_voice: am_michael\n")
    with pytest.raises(ValueError, match="must be a path on this machine"):
        load_cast(p)


def test_token_is_not_sent_to_an_address_from_the_cast_file(tmp_path, monkeypatch):
    from audiobooker.gen import make_chatterbox

    p = tmp_path / "c.yaml"
    cast = "cast:\n  narrator:\n    chatterbox_voice: n.wav\n"
    p.write_text("chatterbox:\n  url: http://gpu.example:8391\n" + cast)
    monkeypatch.delenv("AUDIOBOOKER_CHATTERBOX_URL", raising=False)
    monkeypatch.delenv("AUDIOBOOKER_CHATTERBOX_TOKEN", raising=False)
    assert make_chatterbox(load_cast(p), "chatterbox")._headers == {}
    monkeypatch.setenv("AUDIOBOOKER_CHATTERBOX_TOKEN", "secret")
    with pytest.raises(RuntimeError, match="AUDIOBOOKER_CHATTERBOX_URL"):
        make_chatterbox(load_cast(p), "chatterbox")
    monkeypatch.setenv("AUDIOBOOKER_CHATTERBOX_URL", "http://gpu.example:8391")
    assert make_chatterbox(load_cast(p), "chatterbox")._headers == {"Authorization": "Bearer secret"}
    monkeypatch.delenv("AUDIOBOOKER_CHATTERBOX_URL")
    p.write_text("chatterbox:\n  url: http://127.0.0.1:18391\n" + cast)
    assert make_chatterbox(load_cast(p), "chatterbox")._headers == {"Authorization": "Bearer secret"}
