"""Parser JSON recovery + postprocessing regressions."""

import pytest

from audiobooker.parser import (
    _parse_json_with_recovery,
    postprocess_segments,
    presplit_quotes,
)


def test_recover_clean_json():
    raw = '[{"type": "narration", "text": "hi"}]'
    assert _parse_json_with_recovery(raw) == [{"type": "narration", "text": "hi"}]


def test_recover_with_prose_preamble():
    # LLM prepends "Here is the JSON:" despite being told not to.
    raw = 'Here is the JSON:\n[{"type": "narration", "text": "hi"}]'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "hi"}]


def test_recover_with_fences_and_prose():
    raw = '```json\n[{"type": "narration", "text": "hi"}]\n```'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "hi"}]


def test_recover_truncated():
    raw = '[{"type": "narration", "text": "a"}, {"type": "narration", "text": "b"'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "a"}]


def test_recover_trailing_prose():
    raw = '[{"type": "narration", "text": "hi"}]\n\nThat was the chapter!'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "hi"}]


def test_recover_preamble_with_stray_bracket():
    # LLM puts a [bracketed aside] before the real JSON.
    raw = 'Here is the [parsed] output:\n[{"type": "narration", "text": "hi"}]'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "hi"}]


def test_recover_text_abbreviation_in_payload():
    # Abbreviations with periods inside strings must not trip up recovery.
    raw = '[{"type": "narration", "text": "Mr. Smith spoke."}]'
    out = _parse_json_with_recovery(raw)
    assert out == [{"type": "narration", "text": "Mr. Smith spoke."}]


def test_postprocess_splits_merged_dialogue():
    # LLM produced a single dialogue segment that should have been three.
    merged = [{
        "type": "dialogue",
        "character": "A",
        "text": 'Please,",  he said. "I have nowhere',
    }]
    out = postprocess_segments(merged)
    # Expect at least one narration segment carved out.
    assert any(s["type"] == "narration" for s in out)


def test_postprocess_dedupes_only_what_the_source_has_once():
    twice = [
        {"type": "narration", "text": "same line"},
        {"type": "narration", "text": "same line"},
    ]
    assert len(postprocess_segments(twice, source="Same line. He waited.")) == 1
    assert len(postprocess_segments(twice, source="Same line. Same line. He waited.")) == 2
    # The model gave a line as narration and again as speech: one line, the speech.
    both = [{"type": "narration", "text": "Go."}, {"type": "dialogue", "character": "Ann", "text": "Go."}]
    assert postprocess_segments(both, source='"Go." She went.') == both[1:]


def test_postprocess_keeps_a_line_two_people_say():
    echo = [
        {"type": "dialogue", "character": "Ann", "text": "No."},
        {"type": "dialogue", "character": "Bob", "text": "No."},
    ]
    assert postprocess_segments(echo, source='"No."\n"No."') == echo
    # Without the source text, repeated speech is never taken for a slip of the model.
    assert postprocess_segments(echo) == echo
    assert postprocess_segments([echo[0], dict(echo[0])]) == [echo[0], echo[0]]
    # The same word elsewhere in the passage does not excuse a doubled line.
    assert len(postprocess_segments(echo, source='"No." There was no way out.')) == 1
    # Three in the text, three kept; a fourth from the model goes.
    three = [dict(echo[0]) for _ in range(4)]
    assert len(postprocess_segments(three, source='"No." "No." "No." Nobody moved.')) == 3


def test_parse_chapter_keeps_an_echoed_line():
    import json

    class Client:
        model = "m"

        def chat(self, system, user):
            return json.dumps([
                {"type": "dialogue", "character": "Ann", "text": "No."},
                {"type": "dialogue", "character": "Bob", "text": "No."},
                {"type": "narration", "text": "They glared at each other."},
            ])

    from audiobooker.parser import parse_chapter
    segs = parse_chapter('"No."\n\n"No."\n\nThey glared at each other.', Client(), {})
    assert [s.get("character") for s in segs] == ["Ann", "Bob", None]


def test_presplit_quotes():
    line = '"Hello," he said. "Bye."'
    out = presplit_quotes(line)
    lines = [ln for ln in out.split("\n") if ln.strip()]
    assert len(lines) >= 3


class _StubClient:
    """LLM stub: returns queued responses per call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, system_prompt, user_prompt):
        self.calls += 1
        return self.responses.pop(0)


def _seg_json(texts):
    import json as _json
    return _json.dumps([{"type": "narration", "text": t} for t in texts])


def test_coverage_check_catches_dropped_content():
    from audiobooker.parser import _call_parser
    text = "alpha " * 200  # 1000 alnum chars
    client = _StubClient([_seg_json(["alpha " * 40])])  # only 20% covered
    with pytest.raises(ValueError, match="content was dropped"):
        _call_parser(client, text, {}, "kokoro")


def test_parse_chapter_falls_back_to_halves_on_coverage_failure():
    from audiobooker.parser import parse_chapter
    # The quoted word makes it dialogue-bearing text, which goes to the model
    # (pure narration is segmented without a call).
    text = ("alpha bravo charlie delta echo " * 40 + "\n\n"
            + "foxtrot golf hotel india juliet " * 40 + '"kilo"')
    half_a = _seg_json(["alpha bravo charlie delta echo " * 40])
    half_b = _seg_json(["foxtrot golf hotel india juliet " * 40])
    truncated = _seg_json(["alpha bravo charlie delta echo " * 4])  # ~10%
    client = _StubClient([truncated, half_a, half_b])
    segments = parse_chapter(text, client, {}, engine="kokoro")
    assert client.calls == 3  # full attempt + two halves
    joined = " ".join(s["text"] for s in segments)
    assert "foxtrot" in joined and "alpha" in joined


def test_truncated_output_error_exists():
    from audiobooker.api import TruncatedOutputError
    assert issubclass(TruncatedOutputError, RuntimeError)


class _Fixed:
    """A model that answers the same segments whatever it is asked."""

    model = "m"

    def __init__(self, segments):
        self.segments = segments

    def chat(self, system, user):
        import json
        return json.dumps(self.segments)


SCENE = '"Where is he?" Ann asked. The yard was empty and the gate stood open to the road.'


def test_a_short_passage_the_model_drops_fails():
    from audiobooker.parser import ChapterParseError, parse_chapter
    with pytest.raises(ChapterParseError):
        parse_chapter(SCENE, _Fixed([]), {})
    with pytest.raises(ChapterParseError):
        parse_chapter(SCENE, _Fixed([{"type": "dialogue", "character": "Ann", "text": "Where is he?"}]), {})


def test_losing_a_tenth_of_a_long_passage_fails():
    from audiobooker.parser import ChapterParseError, parse_chapter
    sentences = [f"Sentence number {n} of the long road home was a quiet one." for n in range(40)]
    text = '"Go," she said. ' + " ".join(sentences)
    kept = [{"type": "dialogue", "character": "Ann", "text": "Go,"},
            {"type": "narration", "text": "she said. " + " ".join(sentences[:36])}]
    with pytest.raises(ChapterParseError):
        parse_chapter(text, _Fixed(kept), {})
    kept[1]["text"] = "she said. " + " ".join(sentences)
    assert len(parse_chapter(text, _Fixed(kept), {})) == 2


def test_coverage_limit():
    from audiobooker.parser import _check_coverage
    _check_coverage("a" * 100, [{"text": "a" * 97}])
    with pytest.raises(ValueError):
        _check_coverage("a" * 100, [{"text": "a" * 96}])


def test_coverage_counts_letters_of_every_script():
    from audiobooker.parser import ChapterParseError, parse_chapter
    text = '"Где мальчик?" спросил Волк. Двор был пуст, и ворота стояли открытыми настежь всю ночь.'
    with pytest.raises(ChapterParseError):
        parse_chapter(text, _Fixed([{"type": "dialogue", "character": "Волк", "text": "Где мальчик?"}]), {})


def test_marks_the_parser_strips_do_not_count_as_lost_text():
    from audiobooker.parser import parse_chapter
    text = "The HUD blinked: [Item: Coin Pouch]\n\n<!-- voice: Entity --> *Remain still.*"
    segs = parse_chapter(text, _Fixed([
        {"type": "narration", "text": "The HUD blinked:"},
        {"type": "hud", "text": "Item, Coin Pouch"},
        {"type": "dialogue", "character": "Entity", "text": "Remain still."},
    ]), {"hud_brackets": True, "entity_italics": True})
    assert len(segs) == 3
