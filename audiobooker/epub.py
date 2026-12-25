"""EPUB ingest: turn an EPUB into ordered chapter text files plus a book manifest.

Reads the container with the standard library only (zipfile, ElementTree,
html.parser), so no extra dependency is needed.

What it does:

  - Chapter order comes from the OPF spine, never from file names.
  - Non-content spine items (cover, title page, copyright, table of contents,
    "also by", acknowledgements, blank separator pages) are skipped. Every
    decision is written to ingest-manifest.yaml so a wrong cut is visible.
  - Part dividers ("PART ONE - SENDARIA") are announced at the start of the
    next chapter, kept as their own chapter, or dropped (--parts).
  - Chapter titles come from the EPUB navigation (nav.xhtml or toc.ncx)
    first, else from the first heading.
  - Text cleanup for TTS: footnote markers, page numbers and images are
    dropped, a small-caps or all-caps opening line is set in normal case,
    scene breaks become a "* * *" line (rendered as a longer pause).
  - Metadata (title, author, series, series index, language, cover) goes
    into book.yaml for audiobooker-book and audiobooker-assemble.

Usage:
    audiobooker-epub book.epub --out DIR [--parts announce|chapter|drop]
                     [--min-words 20] [--skip 3,7] [--include 2]
                     [--keep-italics] [--no-spoken-titles]
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from xml.parsers import expat

import yaml

from audiobooker.text import SCENE_BREAK

_NS = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "ncx": "http://www.daisy.org/z3986/2005/ncx/",
}

# Landmark / guide types that mark a spine item as not part of the story.
_SKIP_TYPES = {
    "cover", "title-page", "titlepage", "toc", "copyright-page", "copyright",
    "colophon", "acknowledgments", "acknowledgements", "other-credits",
    "index", "bibliography", "loi", "lot", "landmarks", "imprint",
}

# Titles (from navigation or first heading) of front and back matter.
_SKIP_TITLE = re.compile(
    r"^\W*(cover|title\s*page|copyright|contents|table of contents|"
    r"also by|books by|other books|acknowledge?ments|about the author|"
    r"about the publisher|praise for|newsletter|dedication|credits|"
    r"by the same author|imprint)\b",
    re.IGNORECASE,
)

_SKIP_TITLE_MAX_WORDS = 600

# File names that give the same away when there is no title at all.
_SKIP_HREF = re.compile(
    r"(cover|title_?page|copyright|toc|contents|nav|alsoby|also_by|"
    r"acknowledg|dedication|about_?the_?author)",
    re.IGNORECASE,
)

# Wording that marks a short page as a copyright or imprint page when the
# EPUB gives it neither a title nor a type.
_SKIP_TEXT = re.compile(
    r"all rights reserved|\bISBN\b|copyright\s*(©|\(c\)|\d{4})|©\s*\d{4}|"
    r"library of congress|first published|printed in the",
    re.IGNORECASE,
)

_PART = re.compile(r"^\W*(part|book|volume)\s+([ivxlc\d]+|[a-z]+)\b", re.IGNORECASE)

_BLOCK_TAGS = {
    "p", "div", "blockquote", "li", "tr", "section", "article", "pre",
    "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "figcaption", "body",
}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_DROP_TAGS = {"script", "style", "head", "nav", "svg", "figure", "table"}
# Dropped with their words, which the ingest report then lists.
_REPORT_TAGS = {"figure", "table"}
_VOID_TAGS = ("br", "img", "hr", "meta", "link", "input")
_SCENE_RE = re.compile(r"^[\s*#~\u2022\u00b7\u2726\u2756\u25c6\-\u2013\u2014_]{1,40}$")
_PAGE_CLASS = re.compile(r"page[-_ ]?(num|break|number)|pagenum", re.IGNORECASE)
_BREAK_CLASS = re.compile(
    r"soft[-_ ]?break|scene[-_ ]?break|section[-_ ]?break|asterism|ornament|\bspacer\b",
    re.IGNORECASE,
)
_NOTE_MARK = re.compile(r" ?\[\d{1,3}\]")
# What a page marker or a note marker holds. Anything else inside such an
# element is text of the book and stays.
_MARKER_MAX = 40
_PAGE_NUMBER = re.compile(
    r"[\W_]*(?:(?:pg|page|p)\b[\W_]*)?(?:\d+|[ivxlcdm]+)?[\W_]*", re.IGNORECASE)
# A single letter is a note mark too; an ordinal ("1st") has two.
_NOTE_NUMBER = re.compile(r"[\W_\d]*|[\W_]*[A-Za-z][\W_]*")

# No single file inside a book comes near this; a larger one is an archive
# built to exhaust memory.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024

_IMAGE_MAGIC = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
)


# For everything read from one book together; a large illustrated EPUB stays
# far below it.
_MAX_BOOK_BYTES = 512 * 1024 * 1024
_MAX_SPINE_ITEMS = 5000


class EpubTooLarge(RuntimeError):
    """The EPUB unpacks to more than any book would. Stops the ingest."""


def _read(zf: zipfile.ZipFile, name: str) -> bytes:
    """Read one member of the EPUB, refusing an absurdly large one."""
    info = zf.getinfo(name)
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{name} in the EPUB uses an unsupported compression method")
    # The size in the archive's directory can be forged, so the bytes that
    # actually come out are counted.
    chunks, total = [], 0
    with zf.open(info) as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            total += len(chunk)
            zf.abk_read = getattr(zf, "abk_read", 0) + len(chunk)
            if zf.abk_read > _MAX_BOOK_BYTES:
                raise EpubTooLarge(
                    f"the EPUB unpacks to more than {_MAX_BOOK_BYTES} bytes, stopping")
            if total > _MAX_MEMBER_BYTES:
                raise ValueError(f"{name} in the EPUB is larger than {_MAX_MEMBER_BYTES} bytes")
            chunks.append(chunk)
    return b"".join(chunks)


def _xml(zf: zipfile.ZipFile, name: str) -> ET.Element:
    """Parse an XML member. Entity declarations are refused: no EPUB needs
    them in its package files, and they are how XML bombs are built."""
    def _refuse(*_args):
        raise ET.ParseError(f"{name}: entity declarations are not accepted")

    # A first pass through expat, the engine ElementTree uses too, so the
    # check sees what the parser sees whatever the encoding of the file.
    data = _read(zf, name)
    probe = expat.ParserCreate()
    probe.EntityDeclHandler = _refuse
    try:
        probe.Parse(data, True)
    except expat.ExpatError as e:
        raise ET.ParseError(f"{name}: {e}") from e
    return ET.fromstring(data)


_NOTE_CLASS = re.compile(r"note[-_ ]?ref|footnote[-_ ]?(ref|link|marker)", re.IGNORECASE)


# --- Data ---------------------------------------------------------------


@dataclass
class SpineItem:
    index: int
    href: str
    item_id: str
    nav_title: str | None = None
    landmark: str | None = None
    headings: list[str] = field(default_factory=list)
    paragraphs: list[str] = field(default_factory=list)
    header_removed: list[str] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    decision: str = ""  # chapter | part | skip
    reason: str = ""

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs if p != SCENE_BREAK)


@dataclass
class Book:
    title: str = ""
    author: str = ""
    language: str = ""
    series: str | None = None
    series_index: str | None = None
    cover_href: str | None = None
    items: list[SpineItem] = field(default_factory=list)


# --- XHTML to paragraphs ------------------------------------------------


class _TextExtractor(HTMLParser):
    """Collect paragraphs and headings from one XHTML document."""

    def __init__(self, keep_italics: bool = False):
        super().__init__(convert_charrefs=True)
        self.keep_italics = keep_italics
        self.paragraphs: list[tuple[str, bool]] = []  # (text, is_heading)
        self._buf: list[str] = []
        self._drop_depth = 0
        self._drop_stack: list[str] = []
        self._heading_depth = 0
        self._block_is_heading = False
        # Open page-marker and <sup> elements: [tag, same tags open inside,
        # place in the buffer, paragraphs so far, what counts as a marker].
        self._held: list[list[Any]] = []
        self.dropped: list[dict[str, Any]] = []
        self._drop_root = ""
        self._drop_text: list[str] = []

    def _flush(self) -> None:
        text = _NOTE_MARK.sub("", re.sub(r"\s+", " ", "".join(self._buf))).strip()
        self._buf = []
        heading = self._block_is_heading
        self._block_is_heading = False
        if not text:
            return
        if _SCENE_RE.match(text) and not any(ch.isalnum() for ch in text):
            self.paragraphs.append((SCENE_BREAK, False))
        else:
            self.paragraphs.append((text, heading))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        etype = a.get("epub:type") or a.get("role") or ""
        if self._drop_depth:
            self._drop_text.append(" ")
            if tag not in _VOID_TAGS:
                self._drop_stack.append(tag)
                self._drop_depth += 1
            return
        drop = (
            tag in _DROP_TAGS
            or "noteref" in etype
            or "doc-noteref" in etype
            or (tag in ("a", "span") and _NOTE_CLASS.search(cls) is not None)
        )
        if drop:
            if tag not in _VOID_TAGS:
                self._drop_stack.append(tag)
                self._drop_depth = 1
                self._drop_root, self._drop_text = tag, []
            return
        page = "pagebreak" in etype or _PAGE_CLASS.search(cls) is not None
        if page and tag in _VOID_TAGS:
            return
        if self._held and self._held[-1][0] == tag:
            self._held[-1][1] += 1
        hold = _PAGE_NUMBER if page else _NOTE_NUMBER if tag == "sup" else None
        if tag == "hr" or (tag in ("p", "div") and _BREAK_CLASS.search(cls)):
            self._flush()
            self.paragraphs.append((SCENE_BREAK, False))
            if tag == "hr":
                return
        if tag == "br":
            self._buf.append(" ")
            return
        if tag == "img":
            return  # alt text is not story text
        if tag in _BLOCK_TAGS:
            self._flush()
            if tag in _HEADING_TAGS:
                self._heading_depth += 1
        if tag in _HEADING_TAGS or self._heading_depth:
            self._block_is_heading = True
        if self.keep_italics and tag in ("i", "em"):
            self._buf.append("*")
        if hold is not None:
            self._held.append([tag, 0, len(self._buf), len(self.paragraphs), hold])

    def _release(self, at: int, count: int, marker: re.Pattern) -> None:
        """At the end of a page-marker or <sup> element: take it out when it
        held a number and nothing else."""
        if len(self.paragraphs) > count:
            if at:
                return  # text from before the element went out with its paragraphs
            at = 0
        inside = [t for t, _ in self.paragraphs[count:]] + ["".join(self._buf[at:])]
        # A marker is a few characters. The length test also keeps the patterns,
        # which backtrack quadratically on long runs of punctuation, off long text.
        if all(len(t.strip()) <= _MARKER_MAX and marker.fullmatch(t.strip()) for t in inside):
            del self.paragraphs[count:]
            del self._buf[at:]

    def handle_endtag(self, tag):
        if self._drop_depth:
            if self._drop_stack and self._drop_stack[-1] == tag:
                self._drop_stack.pop()
                self._drop_depth -= 1
                text = " ".join("".join(self._drop_text).split())
                if not self._drop_depth and self._drop_root in _REPORT_TAGS and text:
                    self.dropped.append({"element": self._drop_root, "words": len(text.split()),
                                         "text": text[:300]})
            return
        if self._held and self._held[-1][0] == tag:
            if self._held[-1][1]:
                self._held[-1][1] -= 1
            else:
                self._release(*self._held.pop()[2:])
        if self.keep_italics and tag in ("i", "em"):
            self._buf.append("*")
        if tag in _BLOCK_TAGS:
            self._flush()
            if tag in _HEADING_TAGS and self._heading_depth:
                self._heading_depth -= 1

    def handle_data(self, data):
        if self._drop_depth:
            self._drop_text.append(data)
            return
        if self._heading_depth:
            self._block_is_heading = True
        self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


def extract_text(
    xhtml: str, keep_italics: bool = False, dropped: list[dict[str, Any]] | None = None
) -> tuple[list[str], list[str]]:
    """Return (paragraphs, headings) of one XHTML document, in order.

    Headings are left out of the paragraphs. Consecutive scene breaks and
    scene breaks at the edges are collapsed away. dropped, when given,
    receives the tables and figures that were left out, with their words.
    """
    parser = _TextExtractor(keep_italics=keep_italics)
    parser.feed(xhtml)
    parser.close()
    if dropped is not None:
        dropped.extend(parser.dropped)
    headings = [t for t, is_h in parser.paragraphs if is_h and t != SCENE_BREAK]
    paragraphs: list[str] = []
    for text, is_h in parser.paragraphs:
        if is_h:
            continue
        if text == SCENE_BREAK and (not paragraphs or paragraphs[-1] == SCENE_BREAK):
            continue
        paragraphs.append(text)
    while paragraphs and paragraphs[-1] == SCENE_BREAK:
        paragraphs.pop()
    return paragraphs, headings


# --- Cleanup helpers ----------------------------------------------------


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_NUMBER_WORD = (
    r"(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|hundred|and)"
)
_CHAPTER_FORM = re.compile(rf"chapter(?: {_NUMBER_WORD})+")


def _set_as_header(head: str, rest: str) -> bool:
    """A heading run into the paragraph: in capitals, the text after it is not."""
    # One capital letter ("I", "A") is how many sentences begin.
    if sum(ch.isalpha() for ch in head) < 2 or head != head.upper():
        return False
    nxt = rest.split(None, 1)[0] if rest.strip() else ""
    letters = "".join(ch for ch in nxt if ch.isalpha())
    # Capitals that go on are an opening set in capitals, which is story text.
    return bool(nxt) and not (len(letters) > 1 and letters.isupper())


def strip_running_header(
    paragraphs: list[str],
    candidates: list[str],
    headings: list[str] | tuple[str, ...] = (),
    cuts: list[str] | None = None,
) -> list[str]:
    """Remove a book title or chapter heading repeated at the top of the text.

    Some exports put "Book Title Chapter Eighteen" in front of every file.
    Each candidate (the book title) is removed when the text starts with it,
    as a whole paragraph or as the leading words of the first paragraph.

    headings are the chapter's own titles. A chapter named "Bran" often
    begins "Bran climbed the tower", so a heading is removed only as a whole
    paragraph, or from the front of one when it is a "Chapter N" form or is
    set in capitals. Nothing is cut from the front of a sentence that goes
    on in lower case. cuts, when given, receives every piece of text that
    was removed.
    """
    free = {_norm(c) for c in candidates if c and _norm(c)}
    own = {_norm(h) for h in headings if h and _norm(h)} - free
    cands = sorted(free | own, key=len, reverse=True)
    out = list(paragraphs)
    for _ in range(6):
        if not out or out[0] == SCENE_BREAK:
            break
        first = out[0]
        n = _norm(first)
        if n in cands:
            if cuts is not None:
                cuts.append(first)
            out.pop(0)
            continue
        cut = None
        for cand in cands:
            if not n.startswith(cand + " "):
                continue
            # The same number of words off the front of the paragraph.
            want = len(cand.split())
            end = 0
            seen = 0
            for m in re.finditer(r"\S+", first):
                if _norm(m.group()):
                    seen += len(_norm(m.group()).split())
                end = m.end()
                if seen >= want:
                    break
            rest = first[end:].lstrip(" .:-\u2013\u2014")
            if next((ch for ch in rest if ch.isalpha()), "").islower():
                continue  # the sentence goes on: these words are the story's
            if cand in free or _CHAPTER_FORM.fullmatch(cand) or _set_as_header(first[:end], rest):
                cut = end
                break
        if cut is None:
            break
        if cuts is not None:
            cuts.append(first[:cut])
        rest = first[cut:].lstrip(" .:-\u2013\u2014")
        if rest:
            out[0] = rest
        else:
            out.pop(0)
    return out


def fix_caps_opening(paragraph: str) -> str:
    """Set an all-caps opening run in normal case.

    "THE FIRST THING the boy Garion remembered" is a typographic opening
    style. Read as written, a TTS engine may spell or shout it.
    """
    words = paragraph.split(" ")
    run = 0
    for w in words:
        letters = re.sub(r"[^A-Za-z]", "", w)
        if letters and letters.isupper() and (len(letters) > 1 or letters in ("A", "I")):
            run += 1
        else:
            break
    if run < 2:
        return paragraph
    fixed = []
    for i, w in enumerate(words[:run]):
        if re.sub(r"[^A-Za-z]", "", w) == "I":
            fixed.append(w)
        elif i == 0:
            fixed.append(w.capitalize() if not w[:1].isalpha() else w[0] + w[1:].lower())
        else:
            fixed.append(w.lower())
    return " ".join(fixed + words[run:])


def spoken_title(title: str) -> str:
    """Make a heading readable as a sentence ("PART ONE - SENDARIA" -> "Part One. Sendaria.")."""
    t = re.sub(r"\s+", " ", title).strip()
    if t.isupper():
        t = t.title()
    # A hyphen inside a word ("Twenty-One") is part of the word.
    t = re.sub(r"\s+-\s*|\s*-\s+|\s*[\u2013\u2014:]\s*", ". ", t)
    if t and t[-1] not in ".!?":
        t += "."
    return t


# --- Container reading --------------------------------------------------


def _resolve(base: str, href: str) -> str:
    href = unquote(href.split("#", 1)[0])
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), href))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _read_nav_titles(zf: zipfile.ZipFile, nav_path: str) -> tuple[dict[str, str], dict[str, str]]:
    """EPUB 3 navigation document: (href -> title, href -> landmark type)."""
    titles: dict[str, str] = {}
    landmarks: dict[str, str] = {}
    try:
        root = _xml(zf, nav_path)
    except (KeyError, ValueError, ET.ParseError):
        return titles, landmarks
    for nav in root.iter():
        if _local(nav.tag) != "nav":
            continue
        kind = ""
        for k, v in nav.attrib.items():
            if _local(k) == "type":
                kind = v
        for a in nav.iter():
            if _local(a.tag) != "a" or "href" not in a.attrib:
                continue
            target = _resolve(nav_path, a.attrib["href"])
            label = re.sub(r"\s+", " ", "".join(a.itertext())).strip()
            if kind == "landmarks":
                for k, v in a.attrib.items():
                    if _local(k) == "type":
                        landmarks.setdefault(target, v)
            elif kind in ("toc", "") and label:
                titles.setdefault(target, label)
    return titles, landmarks


def _read_ncx_titles(zf: zipfile.ZipFile, ncx_path: str) -> dict[str, str]:
    titles: dict[str, str] = {}
    try:
        root = _xml(zf, ncx_path)
    except (KeyError, ValueError, ET.ParseError):
        return titles
    for point in root.iter(f"{{{_NS['ncx']}}}navPoint"):
        label = point.find("ncx:navLabel/ncx:text", _NS)
        content = point.find("ncx:content", _NS)
        if label is None or content is None or not (label.text or "").strip():
            continue
        target = _resolve(ncx_path, content.attrib.get("src", ""))
        titles.setdefault(target, re.sub(r"\s+", " ", label.text).strip())
    return titles


def read_epub(path: str | Path, keep_italics: bool = False) -> tuple[Book, zipfile.ZipFile]:
    """Open an EPUB and return its metadata and spine items with extracted text."""
    zf = zipfile.ZipFile(path)
    container = _xml(zf, "META-INF/container.xml")
    rootfile = container.find(".//c:rootfile", _NS)
    if rootfile is None:
        raise ValueError(f"{path}: no rootfile in META-INF/container.xml")
    opf_path = rootfile.attrib["full-path"]
    opf = _xml(zf, opf_path)

    book = Book()
    md = opf.find("opf:metadata", _NS)

    def _dc(name: str) -> str:
        el = md.find(f"dc:{name}", _NS) if md is not None else None
        return (el.text or "").strip() if el is not None else ""

    book.title = _dc("title")
    book.author = _dc("creator")
    book.language = _dc("language")

    cover_id = None
    collection_refines: dict[str, str] = {}
    if md is not None:
        for meta in md.findall("opf:meta", _NS):
            name = meta.attrib.get("name", "")
            prop = meta.attrib.get("property", "")
            content = meta.attrib.get("content", "")
            text = (meta.text or "").strip()
            if name == "calibre:series":
                book.series = content
            elif name == "calibre:series_index":
                book.series_index = content
            elif name == "cover":
                cover_id = content
            elif prop == "belongs-to-collection" and text:
                book.series = book.series or text
                if meta.attrib.get("id"):
                    collection_refines[meta.attrib["id"]] = text
            elif prop == "group-position" and text:
                book.series_index = book.series_index or text
    if book.series_index:
        # "Book 1 - Title" is a library naming habit, not the title.
        prefix = re.match(
            rf"^\s*(?:book|volume|vol\.?)\s*0*{re.escape(str(book.series_index).split('.')[0])}"
            r"\s*[-:\u2013\u2014]\s*(?=\S)", book.title, re.IGNORECASE)
        if prefix:
            book.title = book.title[prefix.end():]
        try:
            f = float(book.series_index)
            book.series_index = str(int(f)) if f == int(f) else str(f)
        except ValueError:
            pass

    manifest: dict[str, dict[str, str]] = {}
    nav_path = None
    for item in opf.findall("opf:manifest/opf:item", _NS):
        full = _resolve(opf_path, item.attrib.get("href", ""))
        manifest[item.attrib["id"]] = {
            "href": full,
            "type": item.attrib.get("media-type", ""),
            "properties": item.attrib.get("properties", ""),
        }
        props = item.attrib.get("properties", "").split()
        if "nav" in props:
            nav_path = full
        if "cover-image" in props:
            book.cover_href = full
    if not book.cover_href and cover_id and cover_id in manifest:
        book.cover_href = manifest[cover_id]["href"]

    titles: dict[str, str] = {}
    landmarks: dict[str, str] = {}
    if nav_path:
        titles, landmarks = _read_nav_titles(zf, nav_path)
    spine = opf.find("opf:spine", _NS)
    ncx_id = spine.attrib.get("toc") if spine is not None else None
    if ncx_id and ncx_id in manifest:
        for href, title in _read_ncx_titles(zf, manifest[ncx_id]["href"]).items():
            titles.setdefault(href, title)
    for ref in opf.findall("opf:guide/opf:reference", _NS):
        target = _resolve(opf_path, ref.attrib.get("href", ""))
        landmarks.setdefault(target, ref.attrib.get("type", ""))

    index = 0
    seen_hrefs: set[str] = set()
    for itemref in spine.findall("opf:itemref", _NS) if spine is not None else []:
        idref = itemref.attrib.get("idref", "")
        entry = manifest.get(idref)
        if not entry or "html" not in entry["type"]:
            continue
        # By file, since several manifest ids can name the same one. Each file
        # is then read once, which keeps the text held within the byte budget.
        if entry["href"] in seen_hrefs:
            continue
        seen_hrefs.add(entry["href"])
        if len(seen_hrefs) > _MAX_SPINE_ITEMS:
            raise EpubTooLarge(f"the EPUB lists more than {_MAX_SPINE_ITEMS} spine items")
        index += 1
        item = SpineItem(index=index, href=entry["href"], item_id=idref)
        item.nav_title = titles.get(entry["href"])
        item.landmark = landmarks.get(entry["href"])
        if nav_path and entry["href"] == nav_path:
            item.landmark = item.landmark or "toc"
        try:
            raw = _read(zf, entry["href"]).decode("utf-8", errors="replace")
        except (KeyError, ValueError) as e:
            item.decision, item.reason = "skip", f"could not be read from the EPUB ({e})"
            book.items.append(item)
            continue
        item.paragraphs, item.headings = extract_text(raw, keep_italics=keep_italics,
                                                      dropped=item.dropped)
        if itemref.attrib.get("linear", "yes") == "no":
            item.decision, item.reason = "skip", "spine item marked linear=no"
        book.items.append(item)
    return book, zf


# --- Classification -----------------------------------------------------


def _skip_by_title(title: str, words: int) -> bool:
    """Front or back matter by its title. One of the single words ("Cover",
    "Credits") at the start of a longer title ("Cover Story") says so only
    for a short item; a long one is a chapter of the book."""
    m = _SKIP_TITLE.search(title)
    if not m:
        return False
    whole = not re.search(r"\w", title[m.end():])
    return whole or " " in m.group(1) or words < _SKIP_TITLE_MAX_WORDS


def classify(
    book: Book,
    *,
    min_words: int = 20,
    force_skip: set[int] | None = None,
    force_include: set[int] | None = None,
) -> None:
    """Decide for every spine item: chapter, part divider or skip."""
    force_skip = force_skip or set()
    force_include = force_include or set()
    for item in book.items:
        if item.index in force_include:
            item.decision, item.reason = "chapter", "included by --include"
            continue
        if item.index in force_skip:
            item.decision, item.reason = "skip", "skipped by --skip"
            continue
        if item.decision:
            continue
        title = item.nav_title or (item.headings[0] if item.headings else "")
        all_text = " ".join(item.headings + [p for p in item.paragraphs if p != SCENE_BREAK])
        total_words = len(all_text.split())
        landmark = (item.landmark or "").lower().replace("epub:", "")

        if landmark in _SKIP_TYPES:
            item.decision, item.reason = "skip", f"marked as {landmark} in the EPUB"
        elif title and _skip_by_title(title, total_words):
            item.decision, item.reason = "skip", f"front or back matter by title ({title!r})"
        elif total_words < 600 and _SKIP_TEXT.search(all_text):
            item.decision, item.reason = "skip", "copyright or imprint page by its wording"
        elif total_words == 0:
            item.decision, item.reason = "skip", "no text (image or blank page)"
        elif total_words < min_words:
            if _PART.match(all_text) or (title and _PART.match(title)):
                item.decision, item.reason = "part", f"part divider, {total_words} words"
            elif _SKIP_HREF.search(posixpath.basename(item.href)):
                item.decision, item.reason = "skip", "front or back matter by file name"
            else:
                item.decision, item.reason = (
                    "skip",
                    f"{total_words} words, under --min-words {min_words} (separator page)",
                )
        elif not title and _SKIP_HREF.search(posixpath.basename(item.href)) and total_words < 400:
            item.decision, item.reason = "skip", "front or back matter by file name"
        else:
            item.decision, item.reason = "chapter", f"{item.words} words"


# --- Writing the output -------------------------------------------------


def _slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:50] or "chapter"


def _chapter_title(item: SpineItem, book: Book, number: int) -> str:
    for cand in [item.nav_title] + item.headings:
        if not cand:
            continue
        cleaned = strip_running_header([cand], [book.title])
        if cleaned and cleaned[0].strip():
            t = cleaned[0].strip()
            return t.title() if t.isupper() else t
    return f"Chapter {number}"


def ingest(
    epub_path: str | Path,
    out_dir: str | Path,
    *,
    parts: str = "announce",
    min_words: int = 20,
    force_skip: set[int] | None = None,
    force_include: set[int] | None = None,
    keep_italics: bool = False,
    spoken_titles: bool = True,
) -> dict[str, Any]:
    """Write chapters/NN-slug.txt, book.yaml, ingest-manifest.yaml and the cover.

    Returns the book manifest that was written to book.yaml.
    """
    if parts not in ("announce", "chapter", "drop"):
        raise ValueError("parts must be announce, chapter or drop")
    out = Path(out_dir)
    chapters_dir = out / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)

    book, zf = read_epub(epub_path, keep_italics=keep_italics)
    classify(book, min_words=min_words, force_skip=force_skip, force_include=force_include)

    chapters: list[dict[str, Any]] = []
    pending_part: str | None = None

    def _add(title: str, body: list[str], source: SpineItem) -> None:
        n = len(chapters) + 1
        name = f"{n:03d}-{_slug(title)}.txt"
        (chapters_dir / name).write_text("\n\n".join(body).strip() + "\n", encoding="utf-8")
        chapters.append({
            "title": title,
            "text": f"chapters/{name}",
            "file": f"audio/{n:03d}.m4b",
            "words": sum(len(p.split()) for p in body if p != SCENE_BREAK),
            "spine": source.index,
        })

    for item in book.items:
        if item.decision == "part":
            pieces = [t for t in item.headings + item.paragraphs if t != SCENE_BREAK]
            label = " ".join(spoken_title(t) for t in pieces)
            if parts == "announce":
                pending_part = label
            elif parts == "chapter":
                plain = ", ".join(t.title() if t.isupper() else t for t in pieces)
                _add(plain, [label], item)
            item.reason += f" ({parts})"
            continue
        if item.decision != "chapter":
            continue
        title = _chapter_title(item, book, len(chapters) + 1)
        body = strip_running_header(
            item.paragraphs, [book.title],
            headings=[item.nav_title or "", title] + item.headings, cuts=item.header_removed,
        )
        while body and body[0] == SCENE_BREAK:
            body.pop(0)
        # Opening lines set in capitals: the first paragraphs of the chapter
        # and the first one after a scene break. Speech is left alone.
        for i, para in enumerate(body):
            if (i < 3 or body[i - 1] == SCENE_BREAK) and para[:1] not in "\"'\u201c\u2018":
                body[i] = fix_caps_opening(para)
        if spoken_titles:
            body.insert(0, spoken_title(title))
        if pending_part:
            body.insert(0, pending_part)
            pending_part = None
        _add(title, body, item)

    cover_file = None
    if book.cover_href:
        try:
            data = _read(zf, book.cover_href)
        except (KeyError, ValueError):
            data = b""
        # Only a real JPEG or PNG goes on to ffmpeg, named by what it is.
        ext = next((e for magic, e in _IMAGE_MAGIC if data.startswith(magic)), None)
        if ext:
            cover_file = f"cover{ext}"
            (out / cover_file).write_bytes(data)
    zf.close()

    manifest: dict[str, Any] = {"title": book.title, "author": book.author}
    if book.series:
        manifest["series"] = book.series
    if book.series_index:
        manifest["series_index"] = book.series_index
    if book.language:
        manifest["language"] = book.language
    if cover_file:
        manifest["cover"] = cover_file
    manifest["chapters"] = chapters
    (out / "book.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    report = {
        "source": str(epub_path),
        "words": sum(c["words"] for c in chapters),
        "chapters": len(chapters),
        "spine": [
            {
                "index": it.index,
                "href": it.href,
                "words": it.words,
                "decision": it.decision,
                "reason": it.reason,
                "title": it.nav_title or (it.headings[0] if it.headings else None),
                # Text taken off the top of the chapter as a repeated heading.
                **({"header_removed": it.header_removed} if it.header_removed else {}),
                # Tables and figures left out of the text, with their words.
                **({"dropped": it.dropped} if it.dropped else {}),
            }
            for it in book.items
        ],
    }
    (out / "ingest-manifest.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return manifest


def _int_set(value: str | None) -> set[int]:
    if not value:
        return set()
    return {int(v) for v in value.split(",") if v.strip()}


def main():
    ap = argparse.ArgumentParser(
        description="Split an EPUB into chapter text files and a book.yaml manifest",
    )
    ap.add_argument("epub", help="Path to the .epub file")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--parts", choices=["announce", "chapter", "drop"], default="announce",
                    help="Part dividers: spoken at the start of the next chapter (default), "
                         "their own chapter, or dropped")
    ap.add_argument("--min-words", type=int, default=20,
                    help="Spine items with fewer words are separator pages (default 20)")
    ap.add_argument("--skip", help="Spine indexes to skip, comma separated (see ingest-manifest.yaml)")
    ap.add_argument("--include", help="Spine indexes to keep as chapters, comma separated")
    ap.add_argument("--keep-italics", action="store_true",
                    help="Keep italics as *text* in the chapter files")
    ap.add_argument("--no-spoken-titles", action="store_true",
                    help="Do not put the chapter title as the first spoken line")
    args = ap.parse_args()

    if not Path(args.epub).is_file():
        print(f"ERROR: EPUB not found: {args.epub}", file=sys.stderr)
        sys.exit(1)
    manifest = ingest(
        args.epub, args.out, parts=args.parts, min_words=args.min_words,
        force_skip=_int_set(args.skip), force_include=_int_set(args.include),
        keep_italics=args.keep_italics, spoken_titles=not args.no_spoken_titles,
    )
    total = sum(c["words"] for c in manifest["chapters"])
    print(f"{manifest['title']} by {manifest['author']}")
    print(f"  {len(manifest['chapters'])} chapters, {total} words")
    for c in manifest["chapters"]:
        print(f"  {c['text']}  {c['words']:>6} words  {c['title']}")
    print(f"Skipped items and the reasons: {Path(args.out) / 'ingest-manifest.yaml'}")


if __name__ == "__main__":
    main()
