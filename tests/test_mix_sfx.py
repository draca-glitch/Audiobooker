"""The SFX mixer reads the segment list of a chapter run and of a whole-book run."""

import json

import numpy as np
import pytest
import soundfile as sf

from audiobooker.mix_sfx import mix_chapter

SEGMENTS = [{"type": "narration", "text": f"Line {n}."} for n in range(6)]


def _seg_dir(tmp_path):
    seg_dir = tmp_path / "segs"
    seg_dir.mkdir()
    for n in range(len(SEGMENTS)):
        sf.write(str(seg_dir / f"{n:04d}.wav"), np.full(8000, 0.1, dtype=np.float32), 8000)
    (tmp_path / "sfx").mkdir()
    return seg_dir


@pytest.mark.parametrize("wrap", [False, True])
def test_every_segment_is_mixed_from_either_file_form(tmp_path, wrap):
    seg_dir = _seg_dir(tmp_path)
    listing = tmp_path / "segments.json"
    listing.write_text(json.dumps(
        {"key": "k", "title": "One", "segments": SEGMENTS} if wrap else SEGMENTS))
    mixed = mix_chapter(seg_dir, listing, tmp_path / "sfx", {}, 8000)
    assert len(mixed) == 6 * 8000


def test_a_file_that_is_no_segment_list_is_refused(tmp_path):
    seg_dir = _seg_dir(tmp_path)
    listing = tmp_path / "segments.json"
    listing.write_text(json.dumps({"key": "k", "title": "One"}))
    with pytest.raises(ValueError, match="segment"):
        mix_chapter(seg_dir, listing, tmp_path / "sfx", {}, 8000)
