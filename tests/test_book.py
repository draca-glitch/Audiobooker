"""Chunking, cast-aware parsing, model fallback, config additions, whole-book run."""

import json
import types

import numpy as np
import pytest
import yaml

from audiobooker import book as book_mod
from audiobooker.api import RefusalError
from audiobooker.assemble import build_metadata
from audiobooker.book import chapter_qa, estimate, parse_chapter_selection
from audiobooker.castgen import assign_voices, build_cast
from audiobooker.config import load_cast
from audiobooker.gen import reencode_to_aac
from audiobooker.parser import ChapterParseError, chunk_text, parse_chapter
from audiobooker.text import is_scene_break

from tests.test_epub import make_epub

NARR = "The wind came down from the hills and the farm lay quiet under it all night. " * 4
TALK_A = '"Where is the boy?" Wolf asked. "He was here a moment ago."'
TALK_B = '"In the stable," Pol said. "Where else would he be?"'


class EchoClient:
    """Stands in for the LLM: returns the text to parse as segments, and records prompts."""

    def __init__(self, model="main", fail=None):
        self.model = model
        self.fail = fail
        self.prompts = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def with_model(self, model):
        return EchoClient(model)

    def chat(self, system, user):
        self.prompts.append(user)
        self.usage["calls"] += 1
        if self.fail is not None:
            raise self.fail
        text = user.split("TEXT TO PARSE:\n", 1)[1]
        segs = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            if line.startswith('"') and line.endswith('"'):
                segs.append({"type": "dialogue", "character": "Mister Wolf", "text": line.strip('"')})
            else:
                segs.append({"type": "narration", "text": line})
        return json.dumps(segs)


def test_scene_break_lines():
    assert is_scene_break("* * *") and is_scene_break("***") and is_scene_break(" --- ")
    assert not is_scene_break("* a footnote") and not is_scene_break("")


def test_chunks_do_not_split_a_dialogue_exchange():
    text = "\n\n".join([NARR] * 3 + [TALK_A, TALK_B, TALK_A, NARR, NARR])
    chunks = chunk_text(text, target_words=200)
    assert len(chunks) > 1
    for chunk, _ in chunks:
        assert (TALK_A in chunk) == (TALK_B in chunk)
    assert "\n\n".join(c for c, _ in chunks) == text


def test_chunks_end_at_scene_breaks():
    chunks = chunk_text(f"{NARR}\n\n* * *\n\n{NARR}\n\n***\n\n{NARR}", target_words=5000)
    assert [after for _, after in chunks] == [True, True, False]
    assert all("*" not in c for c, _ in chunks)


def test_parse_carries_context_names_and_pauses():
    client = EchoClient()
    text = f"{NARR}\n\n{TALK_A}\n\n* * *\n\n{NARR}\n\n{TALK_B}"
    segs = parse_chapter(
        text, client, {}, known=[("Belgarath", ["Mister Wolf"])],
        alias_map={"mister wolf": "Belgarath", "belgarath": "Belgarath"}, scene_break_pause=3.0,
    )
    assert len(client.prompts) == 2
    assert "- Belgarath [Mister Wolf]" in client.prompts[0]
    assert "PREVIOUS TEXT" not in client.prompts[0] and "PREVIOUS TEXT" in client.prompts[1]
    assert "He was here a moment ago" in client.prompts[1].split("TEXT TO PARSE")[0]
    assert {s["character"] for s in segs if s["type"] == "dialogue"} == {"Belgarath"}
    pauses = [s for s in segs if s.get("pause_after")]
    assert len(pauses) == 1 and pauses[0]["pause_after"] == 3.0
    assert pauses[0]["text"] == "He was here a moment ago."


def test_typographic_quotes_are_understood():
    segs = parse_chapter("\u201cHello,\u201d she said. " + NARR, EchoClient(), {})
    assert segs[0] == {"type": "dialogue", "character": "Mister Wolf", "text": "Hello,"}


def test_refusal_goes_to_the_fallback_model():
    main, fallback = EchoClient(fail=RefusalError("declined")), EchoClient("fallback")
    segs = parse_chapter(NARR + "\n\n" + TALK_A, main, {}, fallback_client=fallback)
    assert segs and len(fallback.prompts) == 1


def test_unparseable_text_fails_the_chapter_never_drops_it():
    main = EchoClient(fail=RefusalError("declined"))
    with pytest.raises(ChapterParseError):
        parse_chapter(NARR + "\n\n" + TALK_A, main, {}, fallback_client=EchoClient(fail=RefusalError("no")))


def _cast_file(tmp_path, extra=""):
    p = tmp_path / "cast.yaml"
    p.write_text(
        "cast:\n  narrator: {kokoro_voice: am_michael}\n"
        "  Belgarath: {kokoro_voice: bm_george, aliases: [Mister Wolf, Old Wolf]}\n"
        "  _male_fallback: {kokoro_voice: am_liam}\n" + extra
    )
    return p


def test_aliases_resolve_to_one_voice(tmp_path):
    cfg = load_cast(_cast_file(tmp_path))
    for name in ("Belgarath", "mister wolf", "Old Wolf"):
        assert cfg.resolve_voice({"type": "dialogue", "character": name, "gender": "male"}, "kokoro") == "bm_george"
    assert cfg.resolve_voice({"type": "dialogue", "character": "Durnik", "gender": "male"}, "kokoro") == "am_liam"
    assert cfg.llm["model"] == "claude-opus-5-5"


def test_lexicon_file_and_env_overrides(tmp_path, monkeypatch):
    (tmp_path / "lexicon.yaml").write_text("pronunciations: {Ctuchik: Kuh-TOO-chik, Cherek: CHAIR-ek}\n")
    monkeypatch.setenv("AUDIOBOOKER_KOKORO_MODEL", "/models/k.onnx")
    monkeypatch.setenv("AUDIOBOOKER_LLM_MODEL", "claude-sonnet-5-5")
    cfg = load_cast(_cast_file(
        tmp_path, "pronunciations_file: lexicon.yaml\npronunciations: {Cherek: CHEH-rek}\n"
                  "output: {profile: he, bitrate: 80k}\n"))
    assert cfg.pronunciations == {"Ctuchik": "Kuh-TOO-chik", "Cherek": "CHEH-rek"}
    assert cfg.kokoro["model"] == "/models/k.onnx" and cfg.kokoro["voices"].endswith("voices-v1.0.bin")
    assert cfg.llm["model"] == "claude-sonnet-5-5"
    assert cfg.output["profile"] == "he" and cfg.output["channels"] == 2


def test_he_aac_without_libfdk_is_refused(tmp_path, capsys):
    assert reencode_to_aac("in.wav", str(tmp_path / "o.m4b"), profile="he", ffmpeg="/nonexistent/ffmpeg") is False
    assert "libfdk_aac" in capsys.readouterr().err


def test_metadata_tags():
    meta = build_metadata([{"title": "One", "duration_ms": 1000}], "Pawn", "Eddings",
                          series="The Belgariad", series_index="1", narrator="Audiobooker (Kokoro)")
    assert "grouping=The Belgariad \\#1" in meta and "composer=Audiobooker (Kokoro)" in meta
    assert "START=0\nEND=1000\ntitle=One" in meta


def test_voice_assignment_keeps_main_cast_distinct():
    people = [{"name": f"M{i}", "gender": "male", "lines": 100 - i} for i in range(5)]
    people.append({"name": "F", "gender": "female", "lines": 50})
    assign_voices(people, taken={"am_michael"}, main=3)
    mains = [p["kokoro_voice"] for p in people[:3]]
    assert len(set(mains)) == 3 and "am_michael" not in mains
    assert people[5]["kokoro_voice"].startswith(("af_", "bf_"))


class CastClient(EchoClient):
    def chat(self, system, user):
        self.usage["calls"] += 1
        if "Group the entries" in system:
            return json.dumps([{"name": "Belgarath", "members": ["Mister Wolf", "Old Wolf"],
                                "gender": "male", "age": "old", "notes": "gruff"}])
        return json.dumps([
            {"kind": "character", "name": "Mister Wolf", "aliases": [], "gender": "male", "lines": 9},
            {"kind": "character", "name": "Old Wolf", "aliases": [], "gender": "male", "lines": 2},
            {"kind": "character", "name": "Garion", "aliases": [], "gender": "male", "age": "child", "lines": 5},
            {"kind": "word", "word": "Ctuchik", "say": "Kuh-TOO-chik"},
        ])


def test_series_cast_keeps_voices_and_adds_only_new_people(tmp_path):
    chapter = tmp_path / "c.txt"
    chapter.write_text(NARR)
    cast = _cast_file(tmp_path)
    result = build_cast(CastClient(), [str(chapter)], cast, log=lambda m: None)
    data = yaml.safe_load(cast.read_text(encoding="utf-8"))
    assert result["added"] == ["Garion"]
    assert data["cast"]["Belgarath"]["kokoro_voice"] == "bm_george"
    assert data["cast"]["Belgarath"]["aliases"] == ["Mister Wolf", "Old Wolf"]
    assert data["cast"]["Garion"]["kokoro_voice"] not in ("am_michael", "bm_george")
    assert data["pronunciation_candidates"] == {"Ctuchik": "Kuh-TOO-chik"} and data["pronunciations"] == {}
    assert (tmp_path / "cast.yaml.bak").is_file()
    load_cast(cast)


def test_helpers():
    assert parse_chapter_selection("1-2,4", 5) == [1, 2, 4]
    assert parse_chapter_selection(None, 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        parse_chapter_selection("9", 3)
    est = estimate([NARR * 50], 1200, True)
    assert est["words"] == len((NARR * 50).split()) and est["tokens_out"] > est["words"]


def test_qa_flags_speakers_outside_the_cast(tmp_path):
    cfg = load_cast(_cast_file(tmp_path))
    segs = [{"type": "dialogue", "character": "Old Wolf", "text": "Hm."},
            {"type": "dialogue", "character": "Durnik", "gender": "male", "text": "Aye."},
            {"type": "dialogue", "character": "Unknown", "text": "Who?"}]
    qa = chapter_qa("Hm. Aye. Who?", segs, cfg)
    assert qa["speakers"]["Belgarath"] == 1 and set(qa["not_in_cast"]) == {"Durnik", "Unknown"}
    assert qa["unattributed"] == 1 and qa["coverage"] == 1.0


class FakeKokoro:
    def synth(self, text, voice, speed=1.0):
        return np.zeros(2400, dtype=np.float32), 24000


def _args(tmp_path, **over):
    base = dict(
        epub=str(make_epub(tmp_path / "b.epub")), workdir=str(tmp_path / "work"), cast=None,
        update_cast=False, output=None, chapters=None, stop_after=None, dry_run=False,
        reparse=None, reingest=False, engine="kokoro", parser="api", nice=False, log=None,
        narrator_voice="am_michael", main=12, parts="announce", min_words=20, skip=None,
        include=None, model=None, threads=None, aac_profile=None, bitrate=None, channels=1, ffmpeg=None,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def test_whole_book_run_resumes_and_fails_per_chapter(tmp_path, monkeypatch):
    clients = []

    def fake_client(cfg, model=None):
        c = CastClient() if not clients else EchoClient()
        clients.append(c)
        return c

    monkeypatch.setattr(book_mod, "make_llm_client", fake_client)
    monkeypatch.setattr(book_mod, "make_engines", lambda cfg, engine, threads=None: (FakeKokoro(), None))
    work = tmp_path / "work"

    assert book_mod.run(_args(tmp_path, dry_run=True)) == 0
    assert not (work / "cast.yaml").exists()

    assert book_mod.run(_args(tmp_path, stop_after="parse")) == 0
    assert (work / "cast.yaml").is_file() and (work / "qa-report.md").is_file()
    assert sorted(p.name for p in (work / "segments").glob("*.json")) == ["001.json", "002.json", "003.json"]
    assert not (work / "audio").exists()

    calls_before = sum(c.usage["calls"] for c in clients)
    assert book_mod.run(_args(tmp_path)) == 0
    assert sum(c.usage["calls"] for c in clients) == calls_before  # segments came from the cache
    out = work / "Pawn of Prophecy.m4b"
    assert out.is_file() and out.stat().st_size > 0
    log = (work / "run.log").read_text(encoding="utf-8")
    assert "Rendering 3 chapters" in log and "Done:" in log

    # A second run has nothing left to render.
    assert book_mod.run(_args(tmp_path, chapters="1-2")) == 0
    assert "Rendering 0 chapters" in (work / "run.log").read_text(encoding="utf-8")
    assert (work / "Pawn of Prophecy (chapters 1-2).m4b").is_file()

    # One chapter that cannot be parsed: the others still go through, no assemble.
    def failing_client(cfg, model=None):
        return EchoClient(fail=RefusalError("declined"))

    monkeypatch.setattr(book_mod, "make_llm_client", failing_client)
    monkeypatch.setattr("audiobooker.gen.make_fallback_client", lambda cfg, c: None)
    out.unlink()
    assert book_mod.run(_args(tmp_path, reparse="2")) == 1
    assert not out.exists()
    assert "chapter 2 failed to parse" in (work / "run.log").read_text(encoding="utf-8")


def test_headings_and_pure_narration_need_no_model_call():
    client = EchoClient()
    text = f"Part One. Sendaria.\n\nChapter One.\n\n{NARR}\n\n{NARR}\n\n* * *\n\n{TALK_A}"
    segs = parse_chapter(text, client, {}, title_pause=1.5)
    assert [s["text"] for s in segs[:2]] == ["Part One. Sendaria.", "Chapter One."]
    assert segs[0]["pause_after"] == 1.5 and segs[1]["pause_after"] == 1.5
    assert [s["type"] for s in segs[2:4]] == ["narration", "narration"]
    assert segs[3]["pause_after"] == 2.5
    assert len(client.prompts) == 1 and "Where is the boy?" in client.prompts[0]


def test_model_merged_paragraphs_are_split_again():
    class Merging(EchoClient):
        def chat(self, system, user):
            text = user.split("TEXT TO PARSE:\n", 1)[1]
            return json.dumps([{"type": "narration", "text": text}])

    segs = parse_chapter(f"He said [x].\n\n{NARR}\n\n{NARR}", Merging(), {"hud_brackets": True})
    assert len(segs) == 3


def test_cast_from_a_character_list_needs_no_model(tmp_path):
    from audiobooker.castgen import build_cast
    chars = tmp_path / "characters.yaml"
    chars.write_text(yaml.safe_dump({
        "characters": [
            {"name": "Belgarath", "aliases": ["Mister Wolf", "Old Wolf"], "gender": "male",
             "age": "old", "lines": "100+", "notes": "gruff"},
            {"name": "Polgara", "aliases": ["Aunt Pol"], "gender": "female", "lines": "100+"},
            {"name": "Durnik", "gender": "male", "lines": "20-100"},
        ],
        "pronunciations": [{"word": "Polgara", "say": "pole-GAR-ah"}],
    }))
    out = tmp_path / "cast.yaml"
    result = build_cast(None, [], out, characters_file=chars)
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert result["added"] == ["Belgarath", "Polgara", "Durnik"]
    assert data["cast"]["Belgarath"]["aliases"] == ["Mister Wolf", "Old Wolf"]
    voices = [data["cast"][n]["kokoro_voice"] for n in result["added"]]
    assert len(set(voices)) == 3 and voices[1].startswith(("af_", "bf_"))
    assert data["pronunciation_candidates"] == {"Polgara": "pole-GAR-ah"}


def test_hybrid_sends_only_characters_with_an_elevenlabs_voice_there(tmp_path):
    from audiobooker.gen import _plan_segment
    cast = tmp_path / "cast.yaml"
    cast.write_text(yaml.safe_dump({"cast": {
        "narrator": {"kokoro_voice": "am_michael"},
        "Garion": {"kokoro_voice": "bm_george", "elevenlabs_voice": "voice-id-1"},
        "Faldor": {"kokoro_voice": "am_liam"},
    }}))
    cfg = load_cast(cast)
    plan = lambda who: _plan_segment({"type": "dialogue", "character": who, "text": "x"},
                                     cfg, "hybrid")
    assert plan("Garion")["engine"] == "elevenlabs" and plan("Garion")["voice_id"] == "voice-id-1"
    assert plan("Faldor") == {"engine": "kokoro", "voice": "am_liam", "speed": 1.0, "effect": None}
    assert _plan_segment({"type": "narration", "text": "x"}, cfg, "hybrid")["engine"] == "kokoro"
