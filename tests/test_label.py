"""The label method: mechanical split, a reader names speakers, exact check."""

import pytest

from audiobooker import label

CHAPTER = '''Chapter One.

The road was empty.

"Where are we going?" Garion asked. "It's late."

"North," said Wolf.

"He means it.

"He always does."

* * *

Silk whistled. That explains it," he said.

Aunt Pol moved her fingers. We leave tonight. Wolf nodded.
'''


def labels():
    return {
        "quotes": {"1": "Garion", "2": "Garion", "3": "Belgarath",
                   "4": {"speaker": "Polgara", "delivery": "quietly"}, "5": "Aunt Pol"},
        "repairs": {"8": [{"type": "narration", "text": "Silk whistled."},
                          {"type": "dialogue", "speaker": "Silk", "text": "That explains it,"},
                          {"type": "narration", "text": "he said."}]},
        "unquoted": [{"p": 9, "text": "We leave tonight.", "speaker": "Aunt Pol"}],
    }


CANON = {"belgarath": "Mister Wolf", "wolf": "Mister Wolf", "polgara": "Aunt Pol"}


def canonical(name):
    return CANON.get(name.lower(), name)


def test_split_numbers_quotes_and_flags_damage():
    paras = label.split_chapter(CHAPTER)
    assert paras[0].heading and paras[6].scene_break
    assert [s.qid for p in paras for s in p.spans if s.kind == "quote"] == [1, 2, 3, 4, 5]
    assert not paras[4].broken          # a speech that continues in the next paragraph
    assert paras[7].broken              # one stray mark
    task = label.build_task("Chapter One", paras, [{"name": "Garion", "gender": "male",
                                                    "aliases": ["Belgarion"], "notes": None}])
    assert '<q3>"North,"</q3> said Wolf.' in task
    assert "[P8] [BROKEN QUOTES] Silk whistled." in task
    assert "Garion | male | also: Belgarion" in task


def test_labels_become_segments_with_every_word_kept():
    paras = label.split_chapter(CHAPTER)
    segs = label.apply_labels(paras, labels(), canonical)
    assert segs[0] == {"type": "narration", "text": "Chapter One.", "pause_after": 1.2}
    said = [(s["character"], s["text"]) for s in segs if s["type"] == "dialogue"]
    assert said == [
        ("Garion", "Where are we going?"), ("Garion", "It's late."),
        ("Mister Wolf", "North,"), ("Aunt Pol", "He means it."),
        ("Aunt Pol", "He always does."), ("Silk", "That explains it,"),
        ("Aunt Pol", "We leave tonight."),
    ]
    assert [s for s in segs if s.get("pause_after") == 2.5][0]["text"] == "He always does."
    assert segs[-1] == {"type": "narration", "text": "Wolf nodded."}
    assert [s["delivery"] for s in segs if s.get("delivery")] == ["quietly"]


def test_whatever_does_not_fit_is_refused():
    paras = label.split_chapter(CHAPTER)
    bad = labels()
    del bad["quotes"]["2"]
    bad["repairs"]["8"][1]["text"] = "That explains everything,"
    bad["unquoted"][0]["text"] = "We leave at once."
    bad["quotes"]["77"] = "Garion"
    with pytest.raises(label.LabelError) as e:
        label.apply_labels(paras, bad, canonical)
    text = " ".join(e.value.problems)
    assert "quote 2 " in text and "repair of paragraph 8" in text
    assert "not found word for word in paragraph 9" in text and "77" in text


def test_a_repair_may_replace_a_wrongly_numbered_paragraph():
    paras = label.split_chapter('"No, Wolf said. Not yet," he added.\n\nThe end came.')
    assert not paras[0].broken          # even number of marks, yet the numbering is wrong
    answer = {"repairs": {"1": [
        {"type": "dialogue", "speaker": "Wolf", "text": "No,"},
        {"type": "narration", "text": "Wolf said."},
        {"type": "dialogue", "speaker": "Wolf", "text": "Not yet,"},
        {"type": "narration", "text": "he added."}]}}
    segs = label.apply_labels(paras, answer)
    assert [s["type"] for s in segs] == ["dialogue", "narration", "dialogue", "narration",
                                         "narration"]


def test_two_readings_are_compared_and_a_quote_can_be_the_narrators():
    paras = label.split_chapter('The sign said "Keep out" in red.\n\n"Go," said one of them.')
    a = {"quotes": {"1": "narrator", "2": "Barak"}}
    b = {"quotes": {"1": "narrator", "2": {"speaker": "Silk"}}}
    assert label.apply_labels(paras, a)[1] == {"type": "narration", "text": "Keep out"}
    diff = label.compare_labels(paras, a, b)
    assert [(d["quote"], d["first"], d["second"]) for d in diff] == [(2, "Barak", "Silk")]


def test_profile_says_when_the_method_does_not_fit():
    opening = "The morning was grey and cold and nobody in the house wanted to get up.\n\n"
    quoted = [opening + '"Hello," she said.\n\n"Hello."\n\nThey walked on.'] * 5
    assert label.style_profile(quoted)["fits_labels"]
    single = [opening + "'Hello there, my friend,' she said.\n\n'Good morning to you.'\n\nThey walked."] * 5
    p = label.style_profile(single)
    assert not p["fits_labels"] and "single" in p["reasons"][0]
    assert "NO" in label.profile_markdown(p)


def test_labels_are_checked_against_the_speaker_the_text_names():
    from audiobooker import label
    text = ("Chapter One\n\n\"Hello,\" Silk said, \"and goodbye.\"\n\n\"Where?\" asked Barak.\n\n"
            "Garion said, \"Here.\"\n\n\"No,\" he said.\n\n\"Yes,\" Aunt Pol told him.")
    paras = label.split_chapter(text)
    names = {"Silk": "Silk", "Barak": "Barak", "Garion": "Garion",
             "Aunt Pol": "Polgara", "Polgara": "Polgara", "Rose": "Rose"}
    right = {"quotes": {"1": "Silk", "2": "Silk", "3": "Barak", "4": "Garion",
                        "5": "Garion", "6": "Aunt Pol"}}
    assert label.named_speaker_conflicts(paras, right, names) == []
    # A label list that slipped by one from the third quote on.
    slipped = {"quotes": {"1": "Silk", "2": "Silk", "3": "Silk", "4": "Barak",
                          "5": "Garion", "6": "Garion"}}
    found = label.named_speaker_conflicts(paras, slipped, names)
    assert [(d["quote"], d["labelled"], d["named"]) for d in found] == [
        (3, "Silk", "Barak"), (4, "Barak", "Garion"), (6, "Garion", "Polgara")]
    # The one spoken to, a possessive and a verb that is also a name say nothing.
    text = ("Chapter One\n\nHe asked Barak, \"Where?\"\n\nSilk told Barak, \"Go.\"\n\n"
            "\"Stop,\" called Barak's friend.\n\n\"I will,\" rose said.")
    paras = label.split_chapter(text)
    other = {"quotes": {"1": "Garion", "2": "Silk", "3": "Garion", "4": "Garion"}}
    assert label.named_speaker_conflicts(paras, other, names) == []


def test_a_repair_must_keep_the_words_in_any_script():
    paras = label.split_chapter('Он сказал "стой и не двигайся.')
    assert paras[0].broken
    with pytest.raises(label.LabelError):
        label.apply_labels(paras, {"repairs": {"1": [{"type": "narration", "text": "Он сказал"}]}})
