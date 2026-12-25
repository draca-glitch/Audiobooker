# TTS engines

> Three render modes: local Kokoro, cloud ElevenLabs, or hybrid (free narration + premium dialogue). Switch with `--engine`.

## `--engine kokoro` (default)

Local, free, ~real-time on a modern CPU, no API key. Kokoro's narrator voices (`am_michael`, `bm_george`, `af_bella`, etc.) are good. Clear, well-paced, and pleasant for long-form listening. Use this for everything by default.

The honest weakness of Kokoro is **per-character differentiation**. The voice library has range, but when you map five or six characters to it, the results tend to converge in tone and listeners start to lose track of who's speaking. For a single-narrator book or a story with one or two characters, Kokoro alone is excellent. For an ensemble cast, see hybrid mode below.

## `--engine elevenlabs`

Full cloud render. Premium voices throughout, the strongest per-character differentiation, and emotion-driven delivery via the parser-supplied `delivery` field. Costs characters from your ElevenLabs quota for **every** segment, including narration, which is the bulk of the text. Expensive on long books, and usually overkill. Most users want hybrid instead.

## `--engine hybrid` (recommended for ensemble fiction)

This is the mode that exists specifically because **Kokoro is great at narration but weaker at distinguishing many character voices**, while **ElevenLabs is great at character voices but expensive at narration scale**. Hybrid lets you use each engine for what it is good at:

- narration → **Kokoro** (free, plentiful, listeners spend most of their time here)
- named character dialogue → **ElevenLabs** (where the per-character differentiation matters)

### Why this is dramatically cheaper than pure ElevenLabs

**Most book text is narration, not dialogue.** This is the key insight that makes hybrid affordable. Across mainstream commercial fiction, dialogue typically accounts for **only 20 to 30 percent of total characters**. Literary fiction often runs lower (15 to 20 percent).

That means in hybrid mode you are only sending the small minority of the book, the spoken character lines, to the paid engine. Everything else (the bulk of the text) renders for free on Kokoro.

A worked example for a 100,000-word novel (≈ 550,000 characters):

| Mode | Chars billed to ElevenLabs | Approx ElevenLabs cost | Plan needed |
|---|---|---|---|
| **Pure ElevenLabs** | ~550,000 (100%) | ~$11 to $13 per book | Creator tier (100k/mo) used up in ~6 days |
| **Hybrid, dialogue-heavy fiction** (~30% dialogue) | ~165,000 | ~$3 to $4 per book | Creator tier covers it cleanly |
| **Hybrid, average commercial fiction** (~25% dialogue) | ~140,000 | ~$2.50 to $3 per book | Creator tier with margin to spare |
| **Hybrid, literary fiction** (~15% dialogue) | ~85,000 | ~$1.70 per book | Creator tier with lots of margin |

In other words, **hybrid is roughly 3 to 6 times cheaper than pure ElevenLabs**, depending on how much of your book is dialogue. The narrator is local and free. The character voices are still premium. The audiobook still sounds like it has a real cast.

Concrete example with the bundled park bench chapter (~320 words, mostly dialogue): hybrid mode sends ~180 characters to ElevenLabs, well under one cent.

## `--engine chatterbox` (local GPU, cloned voices)

Chatterbox Turbo (Resemble AI, MIT) clones a voice from a reference clip of 5 to 15 seconds. It needs a GPU and its own Python environment (it pins torch and numpy), so it runs as a separate worker and audiobooker talks to it over HTTP. Audiobooker itself gains no dependency.

Start the worker with Chatterbox's interpreter, on the machine with the GPU:

```bash
/path/to/chatterbox/venv/bin/python chatterbox_worker.py --voices-dir voices/
```

`chatterbox_worker.py` is one self-contained file in the `audiobooker` package folder; copy it to the GPU machine. It listens on `127.0.0.1:8391`, answers only requests addressed to a loopback host name and refuses requests from web pages. Binding it to another address requires a token (`--token` or `AUDIOBOOKER_CHATTERBOX_TOKEN`, the same variable on the audiobooker side). From another machine, reach it through an SSH tunnel (`ssh -L 8391:127.0.0.1:8391 gpu-host`) and leave `chatterbox.url` at its default, or set `AUDIOBOOKER_CHATTERBOX_URL`. The token is only sent to a loopback address or to the address in `AUDIOBOOKER_CHATTERBOX_URL`; with a token set, a non-loopback `chatterbox.url` from the cast file is refused.

A voice is the file name of a clip in the worker's voices folder:

```yaml
cast:
  narrator:
    chatterbox_voice: narrator.wav
  Tessa:
    chatterbox_voice: mera.wav
```

A character without `chatterbox_voice` falls back by gender, then to the narrator, like the other engines.

What to know:

- **Speed needs the fork.** Upstream Chatterbox has no speed control: the cast file's `speed` is ignored on its segments, with a note. With the eastblue fork in the worker's environment, `speed` is applied (pitch kept) and is part of the cache key.
- **Long segments are split** at sentence ends (`chatterbox.max_chars`, 300) and joined with a short pause. The model ends its own speech after about 36 seconds whatever the text is: measured, 850 characters in one request lost their tail and 2500 characters came back as one second of audio, without an error. Audio that is far too short for its text fails the segment, it is never written. The fork also reports a piece it cut short, which fails the segment the same way.
- **Kokoro voices as clones.** `chatterbox.kokoro_clips: "{voice}.wav"` gives every cast entry that has a `kokoro_voice` and no `chatterbox_voice` the clip of that name: a Kokoro voice cloned from a 10 to 15 second clip of itself keeps the voice and gains Chatterbox's delivery.
- **Staying on Kokoro.** A cast entry with `engine: kokoro` is rendered by Kokoro in a Chatterbox render too (for example a HUD voice with a robot effect).
- **Repeatable.** `chatterbox.seed` fixes the sampling. The cache key holds the SHA-256 of the reference clip, the seed and the model version, so a new clip under an old file name renders again.
- **Pronunciations** written for Kokoro may read differently here. `chatterbox.pronunciations` is laid over the shared `pronunciations` for this engine only.
- **Reference clips: neutral text.** Words in the clip can leak into short lines: with a clip containing "Fine, I'll take it", the line "Five hundred." came out as that phrase in 6 of 12 takes. Record 10 to 15 seconds of plain narration without short stock phrases.
- Measured on a GTX 1660 Ti (6 GB, fp32): about 3 to 4 times faster than real time, about 3.5 GB of GPU memory with three voices.
- Upstream is retired (no longer maintained since August 2026). Pin the package version and keep a copy of the weights.
- The model marks its output with an inaudible watermark.

### Checking the audio against the text (`verify`)

Chatterbox samples, and a take can say something other than the text with no error: a phrase twice in a list of short items, a short line replaced by words from the reference clip, a dropped ending. The length looks right, so only a transcript shows it. With `verify.enabled: true` every Chatterbox piece is transcribed with whisper.cpp and compared with the book's text (letters only, numbers spelled out). Below `threshold` (0.85) it is rendered again with the next seed (`chatterbox.seed`, then `extra_seeds`). When no take passes, the closest one is kept and listed: a low score is sometimes only Whisper mishearing a name or a one-second line.

```yaml
verify:
  enabled: true
  whisper_model: /path/to/ggml-large-v3-turbo.bin   # or AUDIOBOOKER_WHISPER_MODEL
  heard_as: {Tesa: Tessa, Tezza: Tessa}               # Whisper's spelling -> the book's
  tags_in_context: true
```

Whisper runs on the machine that runs audiobooker, not on the worker's. The program is `whisper-cli` from the PATH, or `AUDIOBOOKER_WHISPER_BIN`; the cast file cannot name it. Each chapter's render folder gets a `verify-report.json` (text, what was heard, score, seed, takes), and the run prints the pieces that still differ. Listen to those.

A piece of three words or fewer ("Silk said.") must match letter for letter, because one wrong word in so short a piece still scores near the threshold (`strict_words: 3`, `0` switches it off). Whisper's spelling of an invented name then fails every take of such a piece, so put those in `heard_as` after the first chapter: the report shows what it wrote.

When every take gets the same word wrong, the run says "wrong in every take" and names the word. Another seed does not help there; the engine reads that spelling that way. Give it a respelling in `pronunciations`: for the book, for the engine (`chatterbox.pronunciations`), or for one voice (`pronunciations` on the cast entry), since two voices can read the same name differently.

To take another seed for one piece by hand, copy its `text` from `verify-report.json`:

```yaml
verify:
  takes:
    "Silk assured her.": 99
```

That piece is rendered with seed 99 and used whatever the check says; it is still transcribed, so the report shows what was heard. The choice holds for every piece with exactly that text, in the whole book and in any voice, so use it for a line that occurs once, or one you want changed everywhere. Only segments holding such a piece render again; the rest of the chapter is joined from the cache.

With a small Whisper model most alarms are false ("sighed" heard as "side"). `recheck_model` (or `AUDIOBOOKER_WHISPER_RECHECK_MODEL`) names a larger model that judges a take the first one failed, before another seed is spent. On a machine that runs the large model fast, use it as `whisper_model` and leave this out.

A render with Chatterbox and `verify.enabled` off prints a warning.

Regnal numbers ("Ran Borune V.", "Henry VIII") are spoken as ordinals ("the Fifth") by every engine, and compared that way, since Whisper writes the numeral back. That covers II to XXXIX after a capitalised name; "I" and a lone "X" are left alone, as are "Chapter IV", "World War II" and the like. A middle initial V ("John V. Smith") would be read as a number, as would "Rocky III". A numeral, or a name with its numeral, that has its own entry in `pronunciations` is left to that entry (`"John V": "John V"` keeps it as written), and `features: {regnal_numerals: false}` switches the rule off for the book. A short piece with a digit in it is judged on its score, since "1954" is read and written back in more than one way.

`tags_in_context` is for a narration tag that starts in lower case right after dialogue ("he whispered."), which sounds odd rendered alone. The narrator reads the last sentence of the dialogue plus the tag as one text, the tag is cut out at the quietest point before its first word, and the cut is checked at `tag_threshold` (0.9) because a cut can lose words. When no take gives a clean cut, the tag is rendered alone as before. Tags that start with a name ("Tessa muttered.") are left as they are. The check covers the words, not how natural the cut sounds.

### Chatterbox in `--engine hybrid`

Hybrid sends each character to the best engine it has a voice for: `elevenlabs_voice`, then `chatterbox_voice`, then `kokoro_voice`. Narration, HUD and Entity lines stay on Kokoro. A cast entry can override that with `engine`:

```yaml
output:
  level_dbfs: -23          # engines differ in level; this evens out every segment
cast:
  narrator:
    kokoro_voice: am_michael
    chatterbox_voice: michael.wav
    engine: chatterbox     # move the narrator too; leave out to keep Kokoro
  Tessa:
    kokoro_voice: af_bella
    chatterbox_voice: mera.wav
```

ElevenLabs and its API key are only needed when a cast entry has an `elevenlabs_voice`.

## Caching

audiobooker caches aggressively, keyed on the MD5 of the chapter text:

- The parsed segment JSON is cached so you only pay for one LLM call per chapter, even across many re-renders.
- The final concatenated WAV is cached so re-running on an unchanged chapter file is instant.
- The per-segment WAVs are kept in `<hash>-segments/` so SFX mixing can re-read them without re-rendering.

If you edit the chapter file by even one character, the hash changes and everything re-runs. To force re-render of an unchanged chapter, pass `--force`.

Each engine has its own cache suffix (`-el` for ElevenLabs, `-hy` for hybrid) so the three engines do not collide and you can render the same chapter in different engines for comparison.

### When the worker goes away

If the worker cannot be reached or stops answering (a closed connection behind an SSH tunnel, a request that times out three times), the run stops at that segment with a message, and `audiobooker-book` does not go on to the next chapter. Start the worker and run the same command again: finished segments and chapters are kept. A reference clip that changes on the worker during a run stops it too, since half a chapter in another voice is worse than a stop.

The report describes the audio in the cache. Changing `heard_as`, `tag_threshold` or `recheck_model` does not render anything again, so earlier entries stay as they were judged; `--force` on a chapter judges it afresh.
