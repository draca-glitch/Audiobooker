"""EPUB ingest: spine order, front matter, part dividers, titles, cleanup."""

import zipfile

import yaml

from audiobooker.epub import (
    extract_text,
    fix_caps_opening,
    ingest,
    spoken_title,
    strip_running_header,
)
from audiobooker.text import SCENE_BREAK

BODY = " ".join(["The road went on through the hills and nobody spoke."] * 12)


def _page(body: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        f"<head><title>Pawn of Prophecy</title><style>p{{}}</style></head><body>{body}</body></html>"
    )


def make_epub(path):
    """A Calibre-style export: numeric file names whose sort order is NOT the reading order."""
    files = {
        "titlepage.xhtml": _page('<div><img src="cover.jpg" alt="Cover of the book"/></div>'),
        "4.xhtml": _page("<p>Copyright 1982 by the author. All rights reserved. "
                         "No part of this book may be reproduced in any form whatever "
                         "without permission in writing from the publisher, except brief quotes.</p>"),
        "12.xhtml": _page("<p>Pawn of Prophecy</p><h2>Prologue</h2>"
                          f"<p>WHEN THE WORLD was new, the seven Gods dwelt in harmony.</p><p>{BODY}</p>"),
        "13.xhtml": _page("<p> </p>"),
        "20.xhtml": _page('<p class="part">PART ONE</p><p class="part">SENDARIA</p>'),
        "25.xhtml": _page(
            "<p>Pawn of Prophecy Chapter One</p><h2>Chapter One</h2>"
            '<p><span class="smallcaps">THE FIRST THING</span> the boy Garion saw that morning was the kitchen'
            '<sup><a href="#n1">1</a></sup>.</p>'
            f"<p>{BODY}</p><p>* * *</p>"
            '<p><span class="pagenum">17</span>\u201cGarion,\u201d Aunt Pol said, <i>quietly</i>.</p>'
        ),
        "116.xhtml": _page(f"<h2>Chapter Two</h2><p>{BODY}</p><hr/><p>{BODY}</p>"),
        "120.xhtml": _page("<h2>Also by David Eddings</h2><p>" + "The Malloreon. " * 30 + "</p>"),
    }
    spine = ["titlepage", "f4", "f12", "f13", "f20", "f25", "f116", "f120"]
    ids = {"titlepage": "titlepage.xhtml", "f4": "4.xhtml", "f12": "12.xhtml", "f13": "13.xhtml",
           "f20": "20.xhtml", "f25": "25.xhtml", "f116": "116.xhtml", "f120": "120.xhtml"}
    manifest = "".join(
        f'<item id="{i}" href="{h}" media-type="application/xhtml+xml"/>' for i, h in ids.items()
    )
    opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
<dc:title>Pawn of Prophecy</dc:title><dc:creator>David Eddings</dc:creator><dc:language>en</dc:language>
<meta name="calibre:series" content="The Belgariad"/><meta name="calibre:series_index" content="1.0"/>
<meta name="cover" content="cover"/></metadata>
<manifest>{manifest}
<item id="cover" href="cover.jpg" media-type="image/jpeg"/>
<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest>
<spine toc="ncx">{"".join(f'<itemref idref="{i}"/>' for i in spine)}</spine>
<guide><reference type="cover" href="titlepage.xhtml" title="Cover"/></guide></package>'''
    ncx = '''<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap>
<navPoint id="a" playOrder="1"><navLabel><text>Prologue</text></navLabel><content src="12.xhtml"/></navPoint>
<navPoint id="b" playOrder="2"><navLabel><text>Chapter One</text></navLabel><content src="25.xhtml#x"/></navPoint>
</navMap></ncx>'''
    container = ('<?xml version="1.0"?><container version="1.0" '
                 'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                 '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
                 "</rootfiles></container>")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml", container)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/toc.ncx", ncx)
        zf.writestr("OEBPS/cover.jpg", b"\xff\xd8\xff\xe0fakejpeg")
        for name, content in files.items():
            zf.writestr(f"OEBPS/{name}", content)
    return path


def test_ingest_orders_by_spine_and_skips_front_matter(tmp_path):
    out = tmp_path / "book"
    book = ingest(make_epub(tmp_path / "b.epub"), out)

    assert [c["title"] for c in book["chapters"]] == ["Prologue", "Chapter One", "Chapter Two"]
    assert book["title"] == "Pawn of Prophecy"
    assert book["author"] == "David Eddings"
    assert book["series"] == "The Belgariad"
    assert book["series_index"] == "1"
    assert (out / book["cover"]).read_bytes().startswith(b"\xff\xd8")

    report = yaml.safe_load((out / "ingest-manifest.yaml").read_text(encoding="utf-8"))
    decisions = {s["href"].split("/")[-1]: s["decision"] for s in report["spine"]}
    assert decisions == {
        "titlepage.xhtml": "skip", "4.xhtml": "skip", "12.xhtml": "chapter", "13.xhtml": "skip",
        "20.xhtml": "part", "25.xhtml": "chapter", "116.xhtml": "chapter", "120.xhtml": "skip",
    }
    assert all(s["reason"] for s in report["spine"])


def test_chapter_text_is_cleaned_for_speech(tmp_path):
    out = tmp_path / "book"
    book = ingest(make_epub(tmp_path / "b.epub"), out)
    prologue = (out / book["chapters"][0]["text"]).read_text(encoding="utf-8")
    one = (out / book["chapters"][1]["text"]).read_text(encoding="utf-8")

    # Running header and heading gone, title spoken once, caps opening in normal case.
    assert prologue.startswith("Prologue.\n\nWhen the world was new")
    assert "Pawn of Prophecy" not in prologue
    # The part divider is announced before the chapter it opens.
    assert one.startswith("Part One. Sendaria.\n\nChapter One.\n\nThe first thing the boy Garion")
    assert "Pawn of Prophecy" not in one
    # Footnote marker, page number and image text are gone; the scene break is kept.
    assert "kitchen." in one and "kitchen1" not in one
    assert "17" not in one and "Cover of the book" not in one
    assert f"\n\n{SCENE_BREAK}\n\n" in one
    assert "quietly" in one and "*quietly*" not in one


def test_part_modes(tmp_path):
    epub = make_epub(tmp_path / "b.epub")
    as_chapter = ingest(epub, tmp_path / "a", parts="chapter")
    assert [c["title"] for c in as_chapter["chapters"]] == [
        "Prologue", "Part One, Sendaria", "Chapter One", "Chapter Two"]
    dropped = ingest(epub, tmp_path / "d", parts="drop")
    text = (tmp_path / "d" / dropped["chapters"][1]["text"]).read_text(encoding="utf-8")
    assert text.startswith("Chapter One.")


def test_overrides_and_italics(tmp_path):
    epub = make_epub(tmp_path / "b.epub")
    book = ingest(epub, tmp_path / "o", force_skip={3}, force_include={8}, keep_italics=True,
                  spoken_titles=False)
    titles = [c["title"] for c in book["chapters"]]
    assert "Prologue" not in titles and "Also by David Eddings" in titles
    one = (tmp_path / "o" / book["chapters"][0]["text"]).read_text(encoding="utf-8")
    assert "*quietly*" in one and not one.startswith("Chapter One.")


def test_extract_text_scene_breaks_and_headings():
    paras, heads = extract_text("<body><h1>T</h1><p>a</p><hr/><p>***</p><p>b</p><p>* * *</p></body>")
    assert heads == ["T"]
    assert paras == ["a", SCENE_BREAK, "b"]


def test_class_marked_breaks_note_marks_and_entities(tmp_path):
    paras, _ = extract_text(
        '<body><p>a[1]</p><p class="softbreak"> </p><p>b</p><p>[12] A note.</p></body>')
    assert paras == ["a", SCENE_BREAK, "b", "A note."]

    import pytest
    from audiobooker.epub import read_epub
    bad = tmp_path / "bad.epub"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("META-INF/container.xml",
                    '<!DOCTYPE c [<!ENTITY a "aaaa">]><container/>'.encode("utf-16"))
    with pytest.raises(Exception, match="entity declarations"):
        read_epub(bad)


def test_book_byte_budget_and_repeated_spine_items(tmp_path, monkeypatch):
    import pytest
    from audiobooker import epub as E
    src = make_epub(tmp_path / "b.epub")
    first = E.ingest(src, tmp_path / "o1")
    monkeypatch.setattr(E, "_MAX_BOOK_BYTES", 2000)
    with pytest.raises(E.EpubTooLarge):
        E.ingest(src, tmp_path / "o2")
    monkeypatch.undo()

    dup = tmp_path / "dup.epub"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dup, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith(".opf"):
                text = data.decode()
                ref = text[text.index("<itemref"):text.index("/>", text.index("<itemref")) + 2]
                item = text[text.index("<item "):text.index("/>", text.index("<item ")) + 2]
                alias = item.replace('id="', 'id="again-', 1)
                data = (text.replace("</manifest>", alias + "</manifest>")
                        .replace("</spine>", ref * 50 + ref.replace('idref="', 'idref="again-')
                                 + "</spine>").encode())
            zout.writestr(info.filename, data)
    assert E.ingest(dup, tmp_path / "o3")["chapters"] == first["chapters"]


def test_helpers():
    assert strip_running_header(["My Book Chapter Two It began."], ["My Book", "Chapter Two"]) == ["It began."]
    assert strip_running_header(["It began with My Book."], ["My Book"]) == ["It began with My Book."]
    assert fix_caps_opening("IT WAS I who said so") == "It was I who said so"
    assert fix_caps_opening("NASA launched") == "NASA launched"
    assert spoken_title("PART ONE - SENDARIA") == "Part One. Sendaria."
