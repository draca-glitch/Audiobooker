"""Check rendered speech against its text with Whisper, and retry.

A sampling TTS engine can say something other than the text without any
error: repeat a phrase, swap a short line for words from its reference clip,
drop the end. The audio has a plausible length, so only a transcript shows
it. This module transcribes a rendered piece with whisper.cpp, compares it
with the text, and renders again with another seed when they differ too much.

It also reads a narration tag in context: a tag that starts mid-sentence
after dialogue ("he whispered.") sounds odd rendered alone, so the narrator
reads the end of the dialogue plus the tag as one text, and the tag is cut
out at the quietest point before its first word. The cut piece is checked
like any other, because a cut can lose words.

Optional: needs the whisper-cli binary and a model on the machine that runs
audiobooker (not on the machine with the TTS model).
"""

from __future__ import annotations

import difflib
import json
import re
import subprocess
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np

from audiobooker.effects import resample
from audiobooker.text import _ONES, expand_regnal, number_words, ordinal_words

Synth = Callable[[str, int], tuple[np.ndarray, int]]

def _digits_to_words(match: re.Match[str]) -> str:
    digits = match.group(0).replace(",", "")
    if len(digits) > 9:
        return " ".join(_ONES[int(d)] for d in digits)
    return number_words(int(digits))


def normalise(text: str) -> str:
    """Letters only, lower case, numbers spelled out: what the comparison sees.

    Regnal numbers go the same way on both sides ("Henry V" and "Henry the
    Fifth" compare equal).

    Whisper writes "1800" or "1,800" where the text has "eighteen hundred" or
    the other way round; spelling the digits out removes most of that noise.
    """
    # Accents folded, so "café" and "cafe" are the same letters.
    text = unicodedata.normalize("NFKD", expand_regnal(text)).lower()
    text = re.sub(r"\b(\d{1,4})(?:st|nd|rd|th)\b", lambda m: ordinal_words(int(m.group(1))), text)
    text = re.sub(r"\d[\d,]*\d|\d", _digits_to_words, text)
    return re.sub(r"[^a-z]", "", re.sub(r"\bok\b", "okay", text))


def similarity(text: str, heard: str) -> float:
    """0..1, how closely a transcript matches the text."""
    a, b = normalise(text), normalise(heard)
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


class Whisper:
    """whisper.cpp through its command line tool."""

    def __init__(self, binary: str, model: str, threads: int = 4, language: str = "en"):
        self.binary = binary
        self.model = model
        self.threads = int(threads)
        self.language = language

    def words(self, samples: np.ndarray, sr: int) -> list[tuple[str, float]]:
        """The words heard, each with its start time in seconds."""
        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="audiobooker-verify-") as tmp:
            wav = Path(tmp) / "piece.wav"
            audio = resample(np.asarray(samples, dtype=np.float32), sr, 16000)
            # Whisper drops or invents words on clips with no room around the speech.
            pad = np.zeros(8000, dtype=np.float32)
            sf.write(wav, np.concatenate([pad, audio, pad]), 16000, subtype="PCM_16")
            try:
                subprocess.run(
                    [self.binary, "-m", self.model, "-l", self.language, "-np",
                     "-t", str(self.threads), "-ml", "1", "-sow", "-oj",
                     "-of", str(wav.with_suffix("")), str(wav)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600,
                )
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"verify: whisper binary {self.binary!r} not found; set AUDIOBOOKER_WHISPER_BIN"
                ) from e
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"verify: whisper failed: {e.stderr.decode(errors='replace')[-300:]}"
                ) from e
            data = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
        out = []
        for item in data.get("transcription", []):
            word = item.get("text", "").strip()
            if word and not word.startswith("["):  # [BLANK_AUDIO], [MUSIC]
                out.append((word, max(0.0, item["offsets"]["from"] / 1000.0 - 0.5)))
        return out

    def transcribe(self, samples: np.ndarray, sr: int) -> str:
        return " ".join(w for w, _ in self.words(samples, sr))


def last_sentence(text: str, limit: int = 200) -> str:
    """The end of a line of dialogue, to read ahead of a tag: its last
    sentence, with a closing full stop turned into a comma."""
    text = " ".join(text.split())
    lead = re.split(r"(?<=[.!?])\s+", text)[-1] if text else ""
    if len(lead) > limit:
        lead = lead[-limit:].split(" ", 1)[-1]
    if lead.endswith(".") and not lead.endswith(".."):
        lead = lead[:-1] + ","
    return lead


def split_tag(text: str) -> tuple[str, str]:
    """(the tag, the rest): a narration segment's first sentence and what follows."""
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()), maxsplit=1)
    return parts[0], (parts[1] if len(parts) > 1 else "")


def cut_tag(samples: np.ndarray, sr: int, words: list[tuple[str, float]],
            lead: str, tag: str) -> np.ndarray | None:
    """Cut the tag out of a reading of lead + tag. None when its start is not found."""
    heard = [(normalise(w), t) for w, t in words]
    heard = [(w, t) for w, t in heard if w]
    lead_n = [w for w in (normalise(x) for x in lead.split()) if w]
    tag_n = [w for w in (normalise(x) for x in tag.split()) if w]
    if not tag_n or not heard:
        return None
    # The tag's first word, near where the lead's word count puts it.
    hits = [k for k, (w, _) in enumerate(heard) if w == tag_n[0] and abs(k - len(lead_n)) <= 2]
    if not hits:
        return None
    k = min(hits, key=lambda k: abs(k - len(lead_n)))
    start = heard[k][1]
    earliest = start - 0.3
    if k > 0:
        # Never search back into the word before: after a one-word lead
        # ("Up,") the quietest point may otherwise lie in front of that word.
        earliest = max(earliest, heard[k - 1][1] + 0.5 * (start - heard[k - 1][1]))
    lo = max(0, int(earliest * sr))
    hi = min(len(samples), int((start + 0.12) * sr))
    win = max(1, int(sr * 0.02))
    if hi - lo < 2 * win:
        return None
    energy = np.convolve(samples[lo:hi].astype(np.float64) ** 2, np.ones(win) / win, "same")
    half = win // 2
    cut = lo + half + int(energy[half:len(energy) - half].argmin())
    out = np.array(samples[cut:], dtype=np.float32)
    fade = min(len(out), int(sr * 0.005))
    out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return out


def _words(text: str) -> list[str]:
    return [w for w in (normalise(x) for x in text.split()) if w]


class Verifier:
    """Transcribe, compare, retry. One instance per run; `log` collects what
    was checked so the run can report it."""

    def __init__(self, whisper: Any, seeds: list[int], threshold: float = 0.85,
                 tag_threshold: float = 0.9, heard_as: dict[str, str] | None = None,
                 strict_words: int = 3, recheck: Any = None,
                 takes: dict[str, int] | None = None):
        # Whisper rarely spells an invented name right ("Tesa" for Tessa), and in
        # a two-word line that alone fails the check: heard_as maps what it
        # writes to what the book says, whole words, before comparing.
        self._heard_as = [
            (re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE), v)
            for k, v in (heard_as or {}).items()
        ]
        self.whisper = whisper
        self.seeds = list(seeds)
        self.threshold = float(threshold)
        self.tag_threshold = float(tag_threshold)
        # A piece of this many words or fewer must match letter for letter: in
        # "Silk said." one wrong word ("Sook said") still scores near 0.9.
        self.strict_words = int(strict_words)
        # A second, larger Whisper model that judges a take the first one
        # failed, before another seed is spent on what was only a mishearing.
        self.recheck = recheck
        # Takes chosen by hand: piece text -> seed. Used as given, not checked.
        self.takes = {" ".join(str(k).split()): int(v) for k, v in (takes or {}).items()}
        self.log: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._where = threading.local()

    def _hear(self, heard: str) -> str:
        for pattern, name in self._heard_as:
            heard = pattern.sub(name, heard)
        return heard

    def at(self, segment: int) -> None:
        """The segment this thread is rendering, for the report."""
        self._where.segment = segment

    def _note(self, **entry: Any) -> None:
        segment = getattr(self._where, "segment", None)
        if segment is not None:
            entry["segment"] = segment
        with self._lock:
            self.log.append(entry)

    def _passes(self, text: str, heard: str, threshold: float) -> tuple[bool, float]:
        score = similarity(text, heard)
        # Not where a number is involved: "1954" is read "nineteen fifty-four"
        # and written back either way, which says nothing about the take.
        if 0 < len(_words(text)) <= self.strict_words and not re.search(r"\d", text + heard):
            return normalise(text) == normalise(heard), score
        return score >= threshold, score

    def _judge(self, text: str, samples: np.ndarray, sr: int,
               threshold: float) -> tuple[bool, float, str]:
        """(passed, score, what was heard), asking the second model when the
        first one fails the take."""
        heard = self._hear(self.whisper.transcribe(samples, sr))
        ok, score = self._passes(text, heard, threshold)
        if not ok and self.recheck is not None:
            again = self._hear(self.recheck.transcribe(samples, sr))
            ok2, score2 = self._passes(text, again, threshold)
            if ok2 or score2 > score:
                return ok2, score2, again
        return ok, score, heard

    def forced_seed(self, text: str) -> int | None:
        return self.takes.get(" ".join(text.split()))

    def best_take(self, text: str, synth: Synth) -> tuple[np.ndarray, int]:
        """Render text, trying the seeds in order until a take passes.
        When none passes, the closest take is kept and the log says so:
        a wrong word is better than a hole in the book, and a low score is
        sometimes only Whisper mishearing a name or a one-second line."""
        forced = self.forced_seed(text)
        if forced is not None:
            # Used whatever the check says, but still heard and scored, so the
            # report shows what was chosen.
            samples, sr = synth(text, forced)
            ok, score, heard = self._judge(text, samples, sr, self.threshold)
            self._note(kind="piece", text=text, heard=heard, score=round(score, 3),
                       seed=forced, takes=1, passed=True, chosen=True, checks=ok)
            return samples, sr
        best: tuple[float, np.ndarray, int, str, int] | None = None
        errors: list[str] = []
        missing: set[str] | None = None
        for n, seed in enumerate(self.seeds, 1):
            try:
                samples, sr = synth(text, seed)
            except RuntimeError as e:
                if "cut off" not in str(e):
                    raise
                errors.append(str(e))
                continue
            ok, score, heard = self._judge(text, samples, sr, self.threshold)
            if best is None or score > best[0]:
                best = (score, samples, sr, heard, seed)
            if ok:
                self._note(kind="piece", text=text, heard=heard, score=round(score, 3),
                           seed=seed, takes=n, passed=True)
                return samples, sr
            said = normalise(heard)
            gone = {w for w in _words(text) if w not in said}
            missing = gone if missing is None else missing & gone
        if best is None:
            raise RuntimeError(f"every take was cut off ({errors[-1]}): {text[:60]!r}")
        # A word no take got right is the engine's reading of that spelling,
        # which another seed will not change: it needs a respelling.
        # Only when every seed gave a take to compare.
        suspect = [] if errors else sorted(
            {w for w in text.split() if normalise(w) in (missing or ())})
        self._note(kind="piece", text=text, heard=best[3], score=round(best[0], 3),
                   seed=best[4], takes=len(self.seeds), passed=False, suspect=suspect)
        return best[1], best[2]

    def tag_in_context(self, lead: str, tag: str, synth: Synth) -> tuple[np.ndarray, int] | None:
        """The tag, read after the lead and cut out. None when no take gave a
        cut that holds every word; the caller then renders the tag alone."""
        tried = 0
        for seed in self.seeds:
            tried += 1
            try:
                samples, sr = synth(f"{lead} {tag}", seed)
            except RuntimeError as e:
                if "cut off" not in str(e):
                    raise
                continue
            words = [(self._hear(w), t) for w, t in self.whisper.words(samples, sr)]
            piece = cut_tag(samples, sr, words, lead, tag)
            if piece is None or len(piece) < sr // 10:
                continue
            ok, score, heard = self._judge(tag, piece, sr, self.tag_threshold)
            # The overall score barely moves when one short word of the lead
            # is left in front of a long tag, so the first word is checked too.
            first = normalise((heard.split() or [""])[0])
            if ok and first == normalise(tag.split()[0]):
                self._note(kind="tag", text=tag, lead=lead, heard=heard, score=round(score, 3),
                           seed=seed, takes=tried, passed=True)
                return piece, sr
        self._note(kind="tag", text=tag, lead=lead, heard="", score=0.0, seed=None,
                   takes=tried, passed=False)
        return None

    def summary(self) -> dict[str, int]:
        pieces = [e for e in self.log if e["kind"] == "piece"]
        tags = [e for e in self.log if e["kind"] == "tag"]
        return {
            "pieces": len(pieces),
            "retried": sum(1 for e in pieces if e["takes"] > 1 and e["passed"]),
            "chosen": sum(1 for e in pieces if e.get("chosen")),
            "unresolved": sum(1 for e in pieces if not e["passed"]),
            "tags_in_context": sum(1 for e in tags if e["passed"]),
            "tags_plain": sum(1 for e in tags if not e["passed"]),
        }
