# CLI reference

> All nine commands installed by audiobooker. For the EPUB to audiobook run, see [book.md](book.md).

## `audiobooker`

The main render command. Takes a chapter file plus a cast, produces an M4B (or WAV).

```
audiobooker <chapter_file> --cast <cast.yaml> [options]

  --output PATH            Override output path
  --force                  Regenerate even if cached
  --segments-only          Only run the parser, skip TTS rendering
  --engine {kokoro,elevenlabs,hybrid}
                           TTS engine (default: kokoro)
  --format {aac,wav}       Output format (default: aac, produces .m4b audiobook container)
  --chapter N              This chapter's number in the book, for cast entries
                           with a `chapters` table.
  --workers N              Parallel render workers. Defaults to 4 when
                           ElevenLabs is in use (HTTP-bound, parallelizes well)
                           and 1 for Kokoro-only.
  --model ID               LLM model for the parser, overriding the cast file
  --threads N              Cap on ONNX Runtime threads for Kokoro
  --aac-profile {lc,he}    AAC profile (he = HE-AAC v1, needs libfdk_aac)
  --bitrate RATE           AAC bitrate, for example 64k or 80k
  --channels {1,2}         1 = mono, 2 = stereo (default)
  --ffmpeg PATH            ffmpeg binary to use
  --version                Print audiobooker version and exit.
```

Chapters longer than `parser.chunk_words` (1200) are parsed in parts, with the end of the previous part given to the model as context. Paragraphs without quoted speech are segmented without a model call. A line holding only `***`, `* * *`, `---` or `#` is a scene break and becomes a pause.

`--segments-only` is handy when iterating: parse the chapter once, inspect the segment JSON, fix any miss-attributed dialogue in the cast, then run the full render. The segment JSON is cached so the LLM only gets called once per chapter regardless.

### Per-segment caching

Each rendered segment is written to `<output_dir>/<hash>-segments/NNNN.wav` alongside an `NNNN.meta.json` sidecar holding a hash of its render inputs (engine, voice, speed, settings, effect chain, pronunciation rules, text). On rerun:

- Segments whose inputs still match their meta are reused as-is.
- Segments whose inputs changed (edited prose, swapped voice in `cast.yaml`, tweaked effect chain) re-render from scratch.
- `--force` bypasses the cache entirely.
- A finished output file is reused as it is (`CACHED`) only when the segments, the cast file and the engine are the same as when it was written.

This means you can iterate on one character's voice and only pay for that character's lines, and interrupted runs resume cheaply.

### Retries

All HTTP calls (Anthropic / OpenAI-compatible parser, ElevenLabs TTS, ElevenLabs Sound Generation) retry automatically on network errors, read timeouts and 5xx responses with exponential backoff. 4xx responses (bad key, invalid voice, quota exceeded) surface immediately; retrying them is pointless. 429 is retried, honoring Retry-After.

## `audiobooker-book`

EPUB to finished M4B in one resumable run. See [book.md](book.md).

```
audiobooker-book [book.epub] --workdir DIR [options]

  --cast PATH              Cast file (default: <workdir>/cast.yaml, drafted when missing)
  --update-cast            Add this book's new characters to an existing cast (series)
  --output PATH            Output M4B (default: <workdir>/<title>.m4b)
  --chapters SPEC          Only these chapters, for example 1-3 or 1,4-6
  --parser {api,labels,external}   api: the model rewrites each chapter as segments (default).
                           labels: the text is split locally, the model names the speakers.
                           external: as labels, from files, no model call. See labels.md
  --stop-after {ingest,cast,parse}
  --dry-run                Words, parser calls and an LLM cost estimate; nothing is sent
  --reparse N,N            Parse these chapters again
  --reingest               Read the EPUB again
  --nice                   Lowest CPU and disk priority
  --log PATH               Log file (default: <workdir>/run.log)
  --narrator-voice VOICE   Narrator voice when a cast is drafted (default am_michael)
  --main N                 Characters with a voice of their own in a drafted cast (default 12)
  --parts, --min-words, --skip, --include    passed to the ingest
  --model, --threads, --aac-profile, --bitrate, --channels, --ffmpeg    as for `audiobooker`
```

## `audiobooker-check`

```
audiobooker-check WORKDIR [--cast PATH] [--chapters SPEC]
```

Validates `labels/NNN.labels.json` against the text and the cast, writes the task files, `segments/` and `qa-report.md`. No model is called and nothing is rendered. See [labels.md](labels.md).

## `audiobooker-epub`

Split an EPUB into chapter text files, `book.yaml` and `ingest-manifest.yaml`.

```
audiobooker-epub <book.epub> --out DIR
                 [--parts announce|chapter|drop] [--min-words 20]
                 [--skip N,N] [--include N,N] [--keep-italics] [--no-spoken-titles]
```

`--skip` and `--include` take the `index` numbers of `ingest-manifest.yaml`.

## `audiobooker-cast`

Draft a cast file from a book's text, or add a book's new characters to an existing one.

```
audiobooker-cast <BOOKDIR>... --out cast.yaml [--cast series.yaml]
                 [--main 12] [--narrator-voice am_michael] [--model ID]
audiobooker-cast --characters characters.yaml --out cast.yaml      # no model call
```

Suggested pronunciations land under `pronunciation_candidates`, which the renderer ignores until you move an entry into `pronunciations`.

## `audiobooker-assemble`

Assemble per-chapter M4B files into a single book-length M4B with chapter markers. No re-encoding; just remuxes the existing AAC streams into one container.

```
audiobooker-assemble <book.yaml> --output <book.m4b>
```

The manifest YAML lists chapters in order with titles and file paths:

```yaml
title: "My Book Title"
author: "Author Name"
chapters:
  - title: "Prologue"
    file: out/abc123.m4b
  - title: "Chapter 1"
    file: out/def456.m4b
  - title: "Chapter 2"
    file: out/ghi789.m4b
```

Optional manifest keys: `series`, `series_index`, `cover` (embedded as the cover image), `narrator`, `comment`. Options: `--ffmpeg PATH`, `--ffprobe PATH`.

The assembler probes each file for duration and generates ffmpeg chapter metadata automatically. Audiobook players (Apple Books, Prologue, Smart Audiobook Player, etc.) can navigate the resulting M4B by chapter.

## `audiobooker-mix-sfx`

Layer ambient beds and one-shot SFX over an already-rendered chapter. See [sfx.md](sfx.md) for the JSON config format.

```
audiobooker-mix-sfx <segments_dir> <segments_json> <sfx_dir> <output.wav>
                    --config <sfx-config.json>
                    [--sample-rate 24000]
```

## `audiobooker-tts`

Standalone Kokoro CLI for quick smoke tests of your install. No parsing, no cast file required.

```
audiobooker-tts "text to speak" out.wav [--voice af_heart] [--speed 1.0]
```

Useful when you want to audition a Kokoro voice without setting up a chapter / cast workflow.

## `audiobooker-sfx-gen`

Generate a sound effect from a text prompt using ElevenLabs Sound Generation. Useful for filling in spot SFX or ambient beds without hunting through sample libraries.

```
audiobooker-sfx-gen "<prompt>" <output.wav>
                    [--duration N]            # 0.5 to 22.0 seconds
                    [--prompt-influence 0.3]  # 0.0 = creative, 1.0 = literal
                    [--format pcm_24000]      # default matches audiobooker pipeline
                    [--cast cast.yaml]        # optional, only its api_key_env is used
```
