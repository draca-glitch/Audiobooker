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
    assert v.summary() == {"pieces": 1, "retried": 1, "unresolved": 0, "chosen": 0,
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
    assert "context" not in plan(0) and plan(0)["verify"] == [0.85, [42, 7, 99, 1234], 3]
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


# --- Lessons from the first whole book ----------------------------------

def test_regnal_numbers_are_spoken_and_compared_as_ordinals():
    from audiobooker.text import expand_regnal, fix_pronunciation, ordinal_words
    assert expand_regnal("Ran Borune V.") == "Ran Borune the Fifth."
    assert expand_regnal("Ran Borune XXIII was") == "Ran Borune the Twenty-third was"
    assert expand_regnal("Henry VIII's wife") == "Henry the Eighth's wife"
    assert [ordinal_words(n) for n in (1, 2, 3, 12, 20, 39)] == [
        "first", "second", "third", "twelfth", "twentieth", "thirty ninth"]
    # Not people, a pronoun, a letter, a heading: left as written.
    for text in ("Chapter IV", "World War II", "And I said", "Malcolm X", "CHAPTER IV"):
        assert expand_regnal(text) == text
    assert "the Fifth" in fix_pronunciation("Ran Borune V. He ruled.", {})
    # Whisper writes the numeral back; the book may have either form.
    assert similarity("Ran Borune V.", "Ran Borune the Fifth") == 1.0
    assert similarity("Ran Borune the Fifth.", "Ran Borune V.") == 1.0


def test_a_short_piece_must_match_letter_for_letter():
    text, wrong = "Barak shrugged slowly.", "Barak shrubbed slowly."
    assert similarity(text, wrong) > 0.85  # the score alone lets it through
    engine = FakeChatterbox({(text, 42): wrong})
    v = _verifier(engine)
    v.best_take(text, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert [t["seed"] for t in engine.takes] == [42, 7] and v.log[0]["passed"]
    # Switched off, the first take passes on its score.
    engine = FakeChatterbox({(text, 42): wrong})
    v = _verifier(engine, strict_words=0)
    v.best_take(text, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert len(engine.takes) == 1
    # A longer piece keeps the score: one misheard name does not fail it.
    text = "Silk said nothing at all for a while."
    engine = FakeChatterbox({(text, 42): "Sook said nothing at all for a while."})
    v = _verifier(engine)
    v.best_take(text, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert len(engine.takes) == 1


def test_a_word_wrong_in_every_take_is_named_for_a_respelling():
    text = "Rundorig came running."
    engine = FakeChatterbox({
        (text, 42): "Runderidgee came running.",
        (text, 7): "Runderidgee came.",
        (text, 99): "Runderidgee came running.",
    })
    v = _verifier(engine)
    v.best_take(text, lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert v.log[0]["passed"] is False and v.log[0]["suspect"] == ["Rundorig"]


class _ScriptedWhisper:
    def __init__(self, heard):
        self.heard, self.calls = heard, 0

    def transcribe(self, samples, sr):
        self.calls += 1
        return self.heard


def test_second_model_rejudges_a_failed_take_before_another_seed():
    engine = FakeChatterbox()
    small, large = _ScriptedWhisper("He side."), _ScriptedWhisper("He sighed.")
    v = Verifier(small, [42, 7], recheck=large)
    v.best_take("He sighed.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert len(engine.takes) == 1 and v.log[0]["passed"] and v.log[0]["heard"] == "He sighed."
    # A take the first model passes never reaches the second.
    small, large = _ScriptedWhisper("He sighed."), _ScriptedWhisper("x")
    Verifier(small, [42], recheck=large).best_take(
        "He sighed.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert large.calls == 0


def test_a_take_chosen_by_hand_renders_only_its_own_segment(cfg, tmp_path):
    engine = FakeChatterbox()
    seg_dir = tmp_path / "segs"

    def run():
        v = make_verifier_for(cfg, engine)
        return render_segments(SEGMENTS, seg_dir, cfg, "chatterbox", None, None,
                               EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)

    def make_verifier_for(cfg, engine):
        return Verifier(FakeWhisper(engine), [42, 7, 99, 1234], takes=cfg.verify.get("takes"))

    run()
    before = len(engine.takes)
    cfg.verify["takes"] = {"Five hundred.": 99}
    run()
    new = engine.takes[before:]
    assert [(t["text"], t["seed"]) for t in new] == [("Five hundred.", 99)]
    report = json.loads((seg_dir / "verify-report.json").read_text(encoding="utf-8"))
    chosen = [e for e in report if e.get("chosen")][0]
    assert chosen["seed"] == 99 and chosen["heard"] == "Five hundred." and chosen["checks"]


def test_cache_key_does_not_depend_on_where_a_segment_stands(cfg):
    from audiobooker.gen import _segment_cache_key
    seg = dict(SEGMENTS[2])
    plan = _plan_segment(seg, cfg, "chatterbox")
    key = _segment_cache_key(seg, plan, None, cfg.pronunciations, 0.3)
    # The same line after a chapter was re-cut: other neighbours, another index.
    again = _plan_segment(dict(seg), cfg, "chatterbox", None, {"type": "narration", "text": "x"})
    assert _segment_cache_key(dict(seg), again, None, cfg.pronunciations, 0.3) == key
    assert _segment_cache_key({**seg, "text": "Six hundred."}, plan, None,
                              cfg.pronunciations, 0.3) != key


def test_chatterbox_without_the_check_warns(cfg, capsys, monkeypatch):
    monkeypatch.delenv("AUDIOBOOKER_WHISPER_MODEL", raising=False)
    cfg.verify["enabled"] = False
    assert make_verifier(cfg, "chatterbox") is None
    assert "verify.enabled is off" in capsys.readouterr().err
    assert make_verifier(cfg, "kokoro") is None
    assert capsys.readouterr().err == ""


CHAPTER_CAST = """
chatterbox:
  kokoro_clips: "kokoro/{voice}.wav"
cast:
  narrator:
    chatterbox_voice: michael_ref.wav
  Garion:
    chatterbox_voice: teen.wav
    pronunciations: {Rundorig: Rundorrig}
    chapters:
      "1-3": {chatterbox_voice: child.wav, speed: 1.1}
      "9-": {kokoro_voice: am_adam}
  Durnik:
    kokoro_voice: am_eric
    chapters:
      "2": {kokoro_voice: am_liam}
"""


def test_a_cast_entry_can_change_by_chapter(tmp_path):
    from audiobooker.config import chapter_in
    p = tmp_path / "cast.yaml"
    p.write_text(CHAPTER_CAST, encoding="utf-8")
    cfg = load_cast(p)
    seg = {"type": "dialogue", "character": "Garion", "text": "Rundorig!"}
    voice = lambda n, who="Garion": cfg.for_chapter(n).resolve_voice({**seg, "character": who}, "chatterbox")
    assert [voice(n) for n in (1, 3, 4, 8)] == ["child.wav", "child.wav", "teen.wav", "teen.wav"]
    assert cfg.for_chapter(2).resolve_speed(seg) == 1.1 and cfg.for_chapter(5).resolve_speed(seg) == 1.0
    assert cfg.for_chapter(5) is cfg and cfg.cast["Garion"].chatterbox_voice == "teen.wav"
    # An entry with its own clip keeps it when only the Kokoro voice changes;
    # one that follows kokoro_clips follows it in the range too.
    assert voice(9) == "teen.wav"
    assert [voice(n, "Durnik") for n in (1, 2)] == ["kokoro/am_eric.wav", "kokoro/am_liam.wav"]
    assert [chapter_in(s, 4) for s in ("4", "1-3", "4-", "-3", "1,4-6")] == [True, False, True, False, True]
    for bad, match in (('"x-y": {speed: 1}', "chapter range"), ('"1": {aliases: [a]}', "may set")):
        p.write_text(CHAPTER_CAST.replace('"2": {kokoro_voice: am_liam}', bad), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            load_cast(p)


def test_a_respelling_can_belong_to_one_voice(tmp_path):
    p = tmp_path / "cast.yaml"
    p.write_text(CHAPTER_CAST, encoding="utf-8")
    cfg = load_cast(p)
    engine = FakeChatterbox()
    segs = [{"type": "dialogue", "character": "Garion", "text": "Rundorig is here."},
            {"type": "narration", "text": "Rundorig nodded slowly at that."}]
    cfg.verify["enabled"] = True
    render_segments(segs, tmp_path / "s", cfg, "chatterbox", None, None,
                    EffectRegistry(cfg.effects), chatterbox=engine,
                    verifier=Verifier(FakeWhisper(engine), [42]))
    assert [t["text"] for t in engine.takes] == ["Rundorrig is here.", "Rundorig nodded slowly at that."]


def test_audit_fixes_for_the_checks():
    from audiobooker.config import chapter_in
    from audiobooker.text import expand_regnal, fix_pronunciation
    # Accents, "OK", "5th": the same letters on both sides.
    assert normalise("café") == normalise("cafe") and normalise("OK.") == normalise("Okay")
    assert normalise("Henry the 5th") == normalise("Henry V")
    # A short piece with a number is judged on its score, not letter for letter.
    v = Verifier(_ScriptedWhisper("In nineteen fifty-four."), [42, 7])
    engine = FakeChatterbox()
    v.best_take("In 1954.", lambda t, s: engine.synth_piece(t, "n.wav", 1.0, s))
    assert v.log[0]["takes"] == 1 or v.log[0]["passed"] is False  # no strict failure path
    assert Verifier(None, [42])._passes("In 1954.", "In 1954", 0.85)[0]
    # A respelling of the user's own keeps its span; the switch turns the rule off.
    assert expand_regnal("Louis XIV ruled.", {"Louis XIV": "Loo-ee"}) == "Louis XIV ruled."
    assert "Loo-ee" in fix_pronunciation("Louis XIV ruled.", {"Louis XIV": "Loo-ee"})
    assert "XIV" in fix_pronunciation("Louis XIV ruled.", {}, regnal=False)
    assert expand_regnal("Room XII and Plan V") == "Room XII and Plan V"
    for bad in ("3 5", "5-3", "", "x"):
        with pytest.raises(ValueError):
            chapter_in(bad, 4)


def test_an_engine_named_only_in_a_chapter_range_is_set_up(tmp_path):
    p = tmp_path / "cast.yaml"
    p.write_text(CHAPTER_CAST.replace('"2": {kokoro_voice: am_liam}',
                                      '"2-": {engine: kokoro, pronunciations: {Sendar: Sendarr}}')
                 .replace("    kokoro_voice: am_eric", "    kokoro_voice: am_eric\n"
                          "    pronunciations: {Algar: Algarr}"), encoding="utf-8")
    cfg = load_cast(p)
    assert cfg.names_engine("kokoro") and cfg.uses_engine("kokoro")
    assert cfg.for_chapter(2).cast["Durnik"].pronunciations == {"Algar": "Algarr", "Sendar": "Sendarr"}
    assert cfg.cast["Durnik"].pronunciations == {"Algar": "Algarr"}


def test_a_worker_that_is_gone_stops_the_run(cfg, tmp_path):
    from audiobooker.tts import WorkerDown

    class Dying(FakeChatterbox):
        def synth_piece(self, text, voice, speed=1.0, seed=None):
            if len(self.takes) >= 2:
                raise WorkerDown("Chatterbox worker at http://x is not reachable")
            return super().synth_piece(text, voice, speed, seed)

    engine = Dying()
    v = Verifier(FakeWhisper(engine), [42, 7, 99, 1234])
    seg_dir = tmp_path / "segs"
    with pytest.raises(WorkerDown):
        render_segments(SEGMENTS, seg_dir, cfg, "chatterbox", None, None,
                        EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)
    # Stopped at the first segment that could not reach it, the earlier one is kept.
    assert len(engine.takes) == 2
    assert (seg_dir / "0000.wav").exists() and not (seg_dir / "0002.wav").exists()
    assert not list(seg_dir.glob("*.tmp*"))
    report = json.loads((seg_dir / "verify-report.json").read_text(encoding="utf-8"))
    assert {e["segment"] for e in report} <= {0, 1}


def test_the_report_keeps_two_pieces_with_the_same_text(cfg, tmp_path):
    segments = SEGMENTS + [{"type": "dialogue", "character": "John", "text": "Five hundred."}]
    wrong = {("Five hundred.", s): "Fine, I'll take it." for s in (42, 7, 99, 1234)}
    engine = FakeChatterbox(wrong)
    v = Verifier(FakeWhisper(engine), [42, 7, 99, 1234])
    seg_dir = tmp_path / "segs"
    render_segments(segments, seg_dir, cfg, "chatterbox", None, None,
                    EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)
    report = json.loads((seg_dir / "verify-report.json").read_text(encoding="utf-8"))
    differ = [e["segment"] for e in report if e["kind"] == "piece" and not e["passed"]]
    assert sorted(differ) == [2, 4]
    # One of them fixed by hand: the other is still in the report.
    cfg.verify["takes"] = {}
    segments[4] = {"type": "dialogue", "character": "John", "text": "Six hundred."}
    render_segments(segments, seg_dir, cfg, "chatterbox", None, None,
                    EffectRegistry(cfg.effects), chatterbox=engine, verifier=v)
    report = json.loads((seg_dir / "verify-report.json").read_text(encoding="utf-8"))
    assert [e["segment"] for e in report if e["kind"] == "piece" and not e["passed"]] == [2]
