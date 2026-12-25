"""Chunking, cast-aware parsing, model fallback, config additions, whole-book run."""

import json
import re
import types

import numpy as np
import pytest
import yaml

from audiobooker import book as book_mod
from audiobooker.api import RefusalError, TruncatedOutputError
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


class LabelClient(EchoClient):
    """Answers a label task: every numbered quote is Belgarath's."""

    def __init__(self, model="main", fail=None, answer=None):
        super().__init__(model, fail)
        self.answer = answer

    def with_model(self, model):
        return LabelClient(model)

    def chat(self, system, user):
        self.prompts.append(user)
        self.usage["calls"] += 1
        if self.fail is not None:
            raise self.fail
        if self.answer is not None:
            return self.answer
        ids = dict.fromkeys(re.findall(r"<q(\d+)>", user))
        return json.dumps({"quotes": {i: "Belgarath" for i in ids}})


def test_labels_mode_asks_the_model_and_writes_the_answers(tmp_path, monkeypatch):
    clients = []

    def fake_client(cfg, model=None):
        clients.append(LabelClient())
        return clients[-1]

    monkeypatch.setattr(book_mod, "make_llm_client", fake_client)
    cast = _cast_file(tmp_path)
    assert book_mod.run(_args(tmp_path, cast=str(cast), parser="labels", stop_after="parse")) == 0
    work = tmp_path / "work"
    assert sorted(p.name for p in (work / "labels").glob("*.labels.json")) == [
        "001.labels.json", "002.labels.json", "003.labels.json"]
    segs = json.loads((work / "segments" / "002.json").read_text(encoding="utf-8"))["segments"]
    assert {"type": "dialogue", "character": "Belgarath", "text": "Garion,"} in segs
    assert clients and clients[0].usage["calls"] == 3


@pytest.mark.parametrize("fail, answer", [
    (TruncatedOutputError("stopped at max_tokens"), None),
    (None, '{"quotes": ["Belgarath"]}'),
    (None, json.dumps({"quotes": {}, "repairs": {str(n): ["not an object"] for n in range(1, 9)}})),
])
def test_a_bad_label_answer_fails_its_chapter_only(tmp_path, monkeypatch, fail, answer):
    seen = []

    def fake_client(cfg, model=None):
        # The main model fails on everything; its fallback answers properly.
        seen.append(LabelClient(fail=fail, answer=answer))
        return seen[-1]

    monkeypatch.setattr(book_mod, "make_llm_client", fake_client)
    cast = _cast_file(tmp_path)
    assert book_mod.run(_args(tmp_path, cast=str(cast), parser="labels", stop_after="parse")) == 0
    assert (tmp_path / "work" / "labels" / "002.labels.json").is_file()

    # With no second model the chapters fail one by one and the run reports them.
    monkeypatch.setattr(book_mod, "make_fallback_client", lambda cfg, c: None)
    other = tmp_path / "other"
    other.mkdir()
    assert book_mod.run(_args(other, cast=str(cast), parser="labels", stop_after="parse")) == 1
    report = (other / "work" / "qa-report.md").read_text(encoding="utf-8")
    assert "Chapter 1:" in report and "Chapter 3:" in report


def test_a_hand_written_labels_file_of_the_wrong_shape_is_reported(tmp_path):
    cast = _cast_file(tmp_path)
    assert book_mod.run(_args(tmp_path, cast=str(cast), parser="external", stop_after="ingest")) == 0
    labels = tmp_path / "work" / "labels"
    labels.mkdir()
    (labels / "002.labels.json").write_text('{"quotes": ["Belgarath"]}', encoding="utf-8")
    assert book_mod.run(_args(tmp_path, cast=str(cast), parser="external", stop_after="parse")) == 1
    report = (tmp_path / "work" / "qa-report.md").read_text(encoding="utf-8")
    assert "Chapter 2: 002.labels.json" in report


SINGLE = (f"<h2>Chapter Three</h2><p>{NARR}</p><p>'Where is the boy now?' Wolf asked.</p>"
          "<p>'In the stable, of course.' Pol said.</p><p>'Then fetch him here.' he said.</p>")


def test_speech_outside_double_quotes_still_goes_to_the_model(tmp_path, monkeypatch):
    from audiobooker import label
    from tests.test_epub import _page

    text = NARR + "\n\n'Where is the boy now?' Wolf asked.\n\n'In the stable, of course.' Pol said."
    profile = label.style_profile([text])
    assert profile["speech_not_in_double_quotes"] and not profile["fits_labels"]
    client = EchoClient()
    parse_chapter(text, client, {}, style=profile)
    assert len(client.prompts) == 1 and "single quotation marks" in client.prompts[0]
    assert not label.style_profile([NARR + "\n\n" + TALK_A])["speech_not_in_double_quotes"]
    # A short line of speech at the top is not taken for a chapter heading.
    opening = EchoClient()
    segs = parse_chapter("'Where is he?' Ann asked.\n\n" + NARR, opening, {}, style=profile)
    assert "pause_after" not in segs[0] and "'Where is he?'" in opening.prompts[0]

    clients = []

    def fake_client(cfg, model=None):
        clients.append(EchoClient())
        return clients[-1]

    monkeypatch.setattr(book_mod, "make_llm_client", fake_client)
    cast = _cast_file(tmp_path)
    args = dict(epub=str(make_epub(tmp_path / "s.epub", extra={"300.xhtml": _page(SINGLE)})),
                cast=str(cast), stop_after="parse")
    # The label method refuses the book and points at api mode, which then reads all of it.
    assert book_mod.run(_args(tmp_path, parser="labels", **args)) == 1
    assert "Use --parser api" in (tmp_path / "work" / "run.log").read_text(encoding="utf-8")
    assert book_mod.run(_args(tmp_path, **args)) == 0
    asked = "\n".join(clients[0].prompts)
    assert "Where is the boy now?" in asked and "seven Gods dwelt" in asked


class SurveyClient(EchoClient):
    """A cast survey that answers a fixed list of characters and merges nothing."""

    def __init__(self, people):
        super().__init__()
        self.people = people

    def chat(self, system, user):
        if "Group the entries" in system:
            return "[]"
        return json.dumps([{"kind": "character", "gender": "female", "lines": 5, **p}
                           for p in self.people])


def test_cast_survey_never_replaces_reserved_or_existing_entries(tmp_path):
    chapter = tmp_path / "c.txt"
    chapter.write_text(NARR)
    cast = tmp_path / "cast.yaml"
    cast.write_text("cast:\n  narrator: {kokoro_voice: bm_fable, speed: 0.9}\n"
                    "  _male_fallback: {kokoro_voice: am_onyx}\n")
    client = SurveyClient([{"name": "narrator"}, {"name": "Narrator"}, {"name": "_male_fallback"},
                           {"name": "Ann"}])
    result = build_cast(client, [str(chapter)], cast, log=lambda m: None)
    data = yaml.safe_load(cast.read_text(encoding="utf-8"))["cast"]
    assert result["added"] == ["Ann"]
    assert data["narrator"] == {"kokoro_voice": "bm_fable", "speed": 0.9}
    assert data["_male_fallback"] == {"kokoro_voice": "am_onyx"} and "Narrator" not in data


def test_cast_survey_drops_an_alias_two_people_share(tmp_path):
    chapter = tmp_path / "c.txt"
    chapter.write_text(NARR)
    cast = tmp_path / "cast.yaml"
    client = SurveyClient([{"name": "Ann", "aliases": ["Father", "Annie"]},
                           {"name": "Bob", "aliases": ["Father"], "gender": "male"}])
    build_cast(client, [str(chapter)], cast, log=lambda m: None)
    data = yaml.safe_load(cast.read_text(encoding="utf-8"))["cast"]
    assert data["Ann"]["aliases"] == ["Annie"] and "aliases" not in data["Bob"]
    assert "father" not in load_cast(cast).alias_map()


def test_a_failed_assemble_leaves_the_earlier_book_alone(tmp_path, monkeypatch):
    from audiobooker import assemble

    (tmp_path / "001.m4b").write_bytes(b"chapter audio")
    manifest = tmp_path / "book.yaml"
    manifest.write_text(yaml.safe_dump({"title": "T", "chapters": [{"title": "One", "file": "001.m4b"}]}))
    out = tmp_path / "T.m4b"
    out.write_bytes(b"the good book")
    monkeypatch.setattr(assemble, "probe_duration_ms", lambda path, ffprobe="ffprobe": 1000)

    def ffmpeg(ok):
        def run(cmd, **kw):
            open(cmd[-1], "wb").write(b"new book" if ok else b"half a bo")
            return types.SimpleNamespace(returncode=0 if ok else 1, stderr="No space left on device")
        return run

    monkeypatch.setattr(assemble.subprocess, "run", ffmpeg(False))
    with pytest.raises(assemble.AssembleError, match="No space left"):
        assemble.assemble_book(str(manifest), str(out))
    assert out.read_bytes() == b"the good book"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["001.m4b", "T.m4b", "book.yaml"]

    monkeypatch.setattr(assemble.subprocess, "run", ffmpeg(True))
    assemble.assemble_book(str(manifest), str(out))
    assert out.read_bytes() == b"new book"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["001.m4b", "T.m4b", "book.yaml"]


def test_narrator_tag_follows_the_engine_of_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(book_mod, "make_llm_client", lambda cfg, model=None: EchoClient())
    monkeypatch.setattr(book_mod, "make_engines", lambda cfg, engine, threads=None: (FakeKokoro(), None))
    cast = str(_cast_file(tmp_path))
    manifest = tmp_path / "work" / "book.yaml"

    def tags(**over):
        assert book_mod.run(_args(tmp_path, cast=cast, **over)) == 0
        book = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        return book["narrator"], book["comment"]

    assert tags() == ("Audiobooker (Kokoro)", f"Narrated by audiobooker {book_mod.__version__} / kokoro")
    assert tags(engine="hybrid") == ("Audiobooker", f"Narrated by audiobooker {book_mod.__version__} / hybrid")
    # What someone wrote into book.yaml by hand stays.
    book = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    book.update(narrator="Jane Reader", comment="Read for the family")
    manifest.write_text(yaml.safe_dump(book, sort_keys=False))
    assert tags() == ("Jane Reader", "Read for the family")


def test_elevenlabs_runs_ask_the_parser_for_delivery(tmp_path, monkeypatch):
    clients = []

    def fake_client(cfg, model=None):
        clients.append(EchoClient())
        return clients[-1]

    monkeypatch.setattr(book_mod, "make_llm_client", fake_client)
    cast = str(_cast_file(tmp_path))
    run = lambda engine: book_mod.run(_args(tmp_path, cast=cast, engine=engine, stop_after="parse"))
    calls = lambda: sum(c.usage["calls"] for c in clients)

    assert run("kokoro") == 0
    assert calls() == 1 and '"delivery"' not in clients[0].prompts[0]
    # Segments parsed without delivery hints are parsed again for ElevenLabs...
    assert run("hybrid") == 0
    assert calls() == 2 and '"delivery" field' in clients[-1].prompts[0]
    # ...and those serve every engine afterwards.
    assert run("kokoro") == 0 and run("elevenlabs") == 0
    assert calls() == 2
