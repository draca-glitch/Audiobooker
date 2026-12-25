# From an EPUB to a finished audiobook

> One command takes an EPUB and produces one M4B with a voice per character, chapter marks, cover and tags.

```
audiobooker-book book.epub --workdir work/pawn
```

The work directory holds everything, and the run is resumable: after a crash, a reboot or a stop, the same command goes on where it was.

| Stage | What it writes | Command on its own |
|---|---|---|
| ingest | `chapters/*.txt`, `book.yaml`, `ingest-manifest.yaml`, the cover | `audiobooker-epub` |
| cast | `cast.yaml` (only when there is none) | `audiobooker-cast` |
| parse | `segments/NNN.json`, `qa-report.md` | |
| render | `audio/NNN.m4b` (segment cache in `render/`) | |
| assemble | `<Title>.m4b` | `audiobooker-assemble` |

## Before a long render

```
audiobooker-book book.epub --workdir work/pawn --dry-run          # words, parser calls, LLM cost estimate
audiobooker-book book.epub --workdir work/pawn --stop-after parse # cast + parse, no audio
```

Then read three files:

- `ingest-manifest.yaml`: every item of the EPUB with the decision (chapter, part, skip) and the reason. A wrong cut is fixed with `--skip N` or `--include N` and `--reingest`. An item also lists what was taken out of its text: `header_removed` (a repeated title cut from the top) and `dropped` (tables and figures, with their words).
- `cast.yaml`: the drafted cast. Check the voices of the main characters and, above all, the `aliases`: every name one character goes by must be listed with that character, or the character gets two voices.
- `qa-report.md`: lines per speaker for every chapter, lines with no speaker, and the speakers that are not in the cast (they get the fallback voice of their gender).

A test listen of a few chapters:

```
audiobooker-book --workdir work/pawn --chapters 1-3
```

After changing a voice in `cast.yaml`, the same command renders only the segments of that character again. A chapter the parser got wrong is parsed again with `--reparse 14`, on another model with `--reparse 14 --model claude-opus-5-5`.

## A series

Use one cast file for all books so a voice never changes:

```
audiobooker-book book1.epub --workdir work/b1 --cast series/cast.yaml
audiobooker-book book2.epub --workdir work/b2 --cast series/cast.yaml --update-cast
```

`--update-cast` adds the characters that are new in this book. Entries already in the file keep their voice; only new aliases are added to them. The previous file is kept as `cast.yaml.bak`.

Pronunciations shared by the series go in one lexicon file, named in the cast file with `pronunciations_file: lexicon.yaml`.

## On a machine that has other work

```
audiobooker-book book.epub --workdir work/pawn --nice --threads 4
```

- `--nice`: lowest CPU and disk priority.
- `--threads N`: cap on the ONNX Runtime threads Kokoro uses.
- Pause: `touch work/pawn/PAUSE` holds the run before the next segment, `rm work/pawn/PAUSE` lets it go on.
- Progress and the time left are written to `work/pawn/run.log`.

## Output encoding

The default is AAC-LC, 64k, stereo. Flags, or the `output` block of the cast file, change it:

```
audiobooker-book book.epub --workdir work/pawn \
    --aac-profile he --bitrate 80k --channels 1 --ffmpeg /usr/local/bin/ffmpeg-nonfree
```

HE-AAC (`--aac-profile he`) needs an ffmpeg built with `libfdk_aac`. This is checked before anything is rendered.

## When a chapter fails

A passage the model declines, truncates or shortens (its answer must hold at least 97% of the passage's letters and digits, whatever the length of the passage) is retried on the fallback model (`engine_defaults.llm.fallback_model`), then in halves. If that fails too, the chapter fails: the other chapters are still parsed and rendered, the failure is listed in `qa-report.md` and in the log, and the book is not assembled until it is fixed. Text is never left out silently.

## What the ingest does with the EPUB

- Chapter order is the spine of the EPUB, never the file names.
- Cover, title page, copyright, table of contents, "also by", acknowledgements and blank separator pages are skipped. A title that only starts with one of those words ("Cover Story") marks front matter when the item is under 600 words; a longer one is kept as a chapter.
- Part dividers (`PART ONE - SENDARIA`) are spoken at the start of the next chapter. `--parts chapter` makes them a chapter of their own, `--parts drop` leaves them out.
- Chapter titles come from the EPUB's navigation, else from the first heading. A book title repeated at the top of every file is removed. The chapter's own heading is removed where it stands as a paragraph of its own, or runs into the first paragraph as `Chapter N` or in capitals; a chapter "Bran" that begins "Bran climbed the tower" keeps those words. Every cut is listed in `ingest-manifest.yaml`.
- Footnote markers, page numbers and image descriptions are dropped. A page-break element or a superscript goes only when it holds a page or note mark and nothing else ("1<sup>st</sup>" stays "1st"). Tables and figures are left out and listed in `ingest-manifest.yaml`. An opening line set in capitals is put in normal case. A scene break becomes a line `* * *`, which is rendered as a pause (`parser.scene_break_pause`, 2.5 s).
- Title, author, series, series number, language and cover go into `book.yaml` and from there into the tags of the M4B. The series is written to the `grouping` tag as `Series #N` and the narrator to `composer`, since the M4B container has no series tag of its own. `narrator` and `comment` name the engine of the latest run; values written into `book.yaml` by hand are kept.
