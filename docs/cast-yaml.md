# cast.yaml reference

> `cast.yaml` is the single source of project-specific configuration. Everything that varies from book to book lives here. The Python code itself is generic; if your audiobook sounds wrong, it is almost always something to fix in `cast.yaml`, not the code.

An example file ships with the project at **`examples/cast.example.yaml`**: a minimal cast with a narrator, two characters, and gender fallbacks. Look in the `examples/` directory for additional cast files showing more advanced use (effect chains, pronunciation overrides, opt-in parser features).

Below is the full schema with every field documented.

## Top-level structure

```yaml
engine_defaults:    # output dir, sample rate, LLM endpoint
  ...
kokoro:             # Kokoro model paths and language
  ...
elevenlabs:         # ElevenLabs API config (only needed for --engine elevenlabs/hybrid)
  ...
gaps:               # optional override of context-aware silence durations
  ...
cast:               # the heart of the file: character → voice mappings
  ...
pronunciations:     # optional: phonetic spelling overrides for tricky words
  ...
effects:            # optional: pedalboard effect chains by name
  ...
```

Only `cast` is mandatory, and within `cast` only the `narrator` entry is required. Everything else has sensible defaults.

## `engine_defaults`

```yaml
engine_defaults:
  output_dir: ./out               # where rendered WAVs and segment caches go
  sample_rate: 24000              # Kokoro is 24kHz native; leave this unless you know why
  llm:
    base_url: https://api.anthropic.com/v1
    model: claude-opus-5-5
    api_key_env: ANTHROPIC_API_KEY    # only the env var NAME, never put a key here
    compat: anthropic                  # "anthropic" or "openai"
    max_tokens: 16384
```

`api_key_env` is the **name** of the environment variable to read. audiobooker never stores actual key values in `cast.yaml`. The key is loaded from the env at runtime, with a fallback to `~/.audiobooker.env` if the env var is unset.

A key is only sent to the service's own host (`api.anthropic.com`, `api.elevenlabs.io`), to this machine (`localhost`), or to a host listed in `AUDIOBOOKER_TRUSTED_HOSTS` on this machine, and outside this machine only over https. A cast file from someone else can name both the variable and the address, so without that list it could send any secret of yours anywhere. The variable must be the service's usual one or be named `AUDIOBOOKER_..._API_KEY`; any other name is sent only to a host it is bound to in that list, and a host with a binding gets its bound variable and no other: `AUDIOBOOKER_TRUSTED_HOSTS="openrouter.ai=OPENROUTER_API_KEY, other.example"`.

For the full LLM-backend matrix (Anthropic, Ollama, serverless), see [llm-backends.md](llm-backends.md).

## `kokoro`

```yaml
kokoro:
  model: /opt/kokoro/kokoro-v1.0.onnx
  voices: /opt/kokoro/voices-v1.0.bin
  language: en-us               # see kokoro-onnx for supported languages
```

Where to find your downloaded Kokoro model files. The defaults assume `/opt/kokoro/`, but any readable path works. Kokoro ships ~54 voices in `voices-v1.0.bin` covering American/British male/female and a few European voices (`af_*`, `am_*`, `bf_*`, `bm_*`, `ef_*`, `em_*`).

## `elevenlabs` (optional)

```yaml
elevenlabs:
  api_url: https://api.elevenlabs.io/v1/text-to-speech
  model: eleven_multilingual_v2
  api_key_env: ELEVENLABS_API_KEY
  output_format: pcm_24000
```

Only needed for `--engine elevenlabs` or `--engine hybrid`. You can omit this whole block if you only ever use Kokoro.

## `cast`: the centerpiece

This is where you define who speaks each line.

```yaml
cast:
  narrator:                       # REQUIRED
    kokoro_voice: am_michael
    speed: 1.0
    elevenlabs_voice: JBFqnCBsd6RMkjVDRZzb     # optional, only for --engine elevenlabs/hybrid
    elevenlabs_settings:                       # optional
      stability: 0.65
      similarity_boost: 0.75
      style: 0.15

  Anna:                           # any character name as it appears in the chapter
    kokoro_voice: af_bella
    speed: 0.95

  Marcus:
    kokoro_voice: bm_lewis
    speed: 1.0
    effect: dark                  # optional, references the `effects` table

  # FALLBACK ENTRIES (optional, used when the parser tags an unnamed character by gender):

  _female_fallback:
    kokoro_voice: af_jessica
  _male_fallback:
    kokoro_voice: am_liam
```

### Per-character fields

| Field | Required | Default | Description |
|---|---|---|---|
| `kokoro_voice` | for `--engine kokoro/hybrid` | _none_ | Kokoro voice name like `am_michael`, `af_bella`, `bm_george`. See [kokoro-onnx voices](https://github.com/thewh1teagle/kokoro-onnx) for the full list. |
| `elevenlabs_voice` | for `--engine elevenlabs/hybrid` | _none_ | ElevenLabs voice ID. Use a public preset from your ElevenLabs voice library or your own custom voice. |
| `elevenlabs_settings` | no | `{stability: 0.55, similarity_boost: 0.75, style: 0.20}` | Per-character voice settings. Higher stability = more consistent / less expressive. Lower stability + higher style = more dramatic delivery. |
| `speed` | no | `1.0` | Playback speed multiplier passed to Kokoro. Roughly 0.85 to 1.15 is the useful range. |
| `effect` | no | none | Name of an effect chain in the `effects` table. Applied after TTS render. |
| `gender` | no | none | Optional. Used internally if the parser tags an unnamed character with this name and you want to influence which fallback gets used. Most casts won't need this. |

### How voice resolution works

For each segment the parser produces, audiobooker walks the cast table in this order:

1. If the segment is `type: narration`, use `narrator`.
2. If the segment is `type: dialogue` and the parser identified a character name that exists in `cast`, use that entry.
3. Otherwise, use `_female_fallback` or `_male_fallback` based on the parser's gender guess.
4. Last resort: fall back to `narrator`.

If you see the wrong voice on a line, the cause is almost always that the parser tagged a character name that does not exist in `cast`. Add the entry and re-run with `--force` to clear the segment cache.

## `pronunciations` (optional)

```yaml
pronunciations:
  Aeon: ay-on
  Anna: ah-nah
  Vagra: way-grah
```

Case-insensitive substring replacement applied to every segment before TTS. Use this to fix fantasy names, place names, technical terms, anything Kokoro mispronounces. Built-in fixes already handle: em-dash to comma pause, period to "..." for slightly longer pauses, `kg` / `cm` / `km` / `mm` spelled out, and thousands separators stripped from numbers (`1,400` → `1400`).

## `effects` (optional)

```yaml
effects:
  robot:
    - bitcrush: { bit_depth: 8 }
    - chorus: { rate_hz: 0.5, depth: 0.2 }

  demon:
    - pitch_shift: { semitones: -5 }
    - distortion: { drive_db: 15 }
    - reverb: { room_size: 0.6, wet_level: 0.3 }
```

Each named effect is a list of pedalboard plugins, applied in order. Each list item is a single-key mapping where the key is the plugin name and the value is the kwargs passed to it.

Supported plugin names: `pitch_shift`, `reverb`, `distortion`, `bitcrush`, `chorus`, `compressor`, `delay`, `gain`, `highpass`, `lowpass`. See the [pedalboard docs](https://github.com/spotify/pedalboard) for parameter reference.

To use an effect, set `effect: <name>` on the relevant cast entry.

## `gaps` (optional)

```yaml
gaps:
  dialogue_tag: 0.25            # after a short narration between two quotes ("he said")
  dialogue_continuation: 0.35   # dialogue → dialogue, same speaker
  default: 0.55                 # generic between-segment gap
  speaker_change: 0.75          # dialogue → dialogue, different speaker
  narration: 1.0                # after a long narration block
  paragraph: 1.3                # after a very long narration / paragraph break
```

Trailing silence (in seconds) inserted after each segment before concatenation. The defaults work for most prose; only override these if your specific narration style needs different pacing.

## Added in 0.4.0

### `aliases` and `notes` on a cast member

```yaml
cast:
  Belgarath:
    kokoro_voice: bm_george
    aliases: [Mister Wolf, Old Wolf, Wolf]
    notes: old storyteller, gruff, dry humour
```

Every name in `aliases` resolves to this entry's voice, and the parser is told to use the entry's name for all of them. Names are matched without regard to case. `notes` (and `lines`, which `audiobooker-cast` writes) are for the reader only.

### `engine_defaults.llm`

```yaml
engine_defaults:
  llm:
    model: claude-opus-5-5
    fallback_model: claude-sonnet-5-5   # second try for a passage the first model fails on; "" = none
    effort: low                         # optional, Anthropic output_config.effort
```

`--model` on the command line and the environment variable `AUDIOBOOKER_LLM_MODEL` override `model`.

### `parser`

```yaml
parser:
  chunk_words: 1200        # long chapters are parsed in parts of about this size
  scene_break_pause: 2.5   # seconds of silence at a scene break
  title_pause: 1.2         # seconds after a chapter heading that opens the text
```

### `output`

```yaml
output:
  profile: lc              # lc | he (HE-AAC v1, needs libfdk_aac)
  bitrate: 64k
  channels: 2              # 1 = mono
  sample_rate: 44100       # optional resample at the encode
```

### `kokoro.threads` and Kokoro's location

`kokoro.threads: 4` caps the ONNX Runtime threads. `AUDIOBOOKER_KOKORO_MODEL` and `AUDIOBOOKER_KOKORO_VOICES`, when set on a machine, win over `model` and `voices` in the cast file, so one cast file works on machines that keep Kokoro in different places. The two files are the `kokoro-v1.0.onnx` and `voices-v1.0.bin` release assets of the kokoro-onnx project.

### `pronunciations_file`

```yaml
pronunciations_file: lexicon.yaml   # relative to the cast file
```

A YAML mapping (or a file with a `pronunciations:` mapping) shared by several cast files or books. Entries in the cast file's own `pronunciations` win on a clash.

## Added in 0.6.0

### `chatterbox` and `chatterbox_voice`

```yaml
chatterbox:
  url: http://127.0.0.1:8391   # the worker; AUDIOBOOKER_CHATTERBOX_URL on a machine wins
  seed: 42                     # same seed, text and clip give the same audio
  max_chars: 300               # longer segments are split at sentence ends
  join_pause: 0.2              # seconds of silence between the pieces
  timeout: 300                 # seconds to wait for one piece
  pronunciations:              # laid over the shared pronunciations, Chatterbox only
    Aeshadun: Eye-shah-doon
  kokoro_clips: "{voice}.wav"  # default clip for entries with only a kokoro_voice
```

Per cast member: `chatterbox_voice` is the file name of a reference clip in the worker's voices folder (5 to 15 seconds of clean speech). See [engines.md](engines.md).

### `engine` on a cast member

`engine: kokoro | elevenlabs | chatterbox` pins that entry to one engine in `--engine hybrid`; `engine: kokoro` also keeps an entry on Kokoro in `--engine chatterbox`. Without it, hybrid picks the best voice the entry has (ElevenLabs, then Chatterbox, then Kokoro) and keeps narration on Kokoro.

### `output.level_dbfs`

Scales every segment so its spoken parts sit at this level (RMS in dBFS, for example `-23`), with a 0.95 peak ceiling. Use it when a book mixes engines. Left out, levels are untouched.

### `verify`

```yaml
verify:
  enabled: false            # transcribe each Chatterbox piece and compare with the text
  whisper_model: null       # path of a whisper.cpp model; AUDIOBOOKER_WHISPER_MODEL on a machine wins
  threads: 4
  threshold: 0.85           # a take passes from this similarity
  extra_seeds: [7, 99, 1234]
  tags_in_context: false    # read lower-case tags after dialogue in context, then cut
  tag_threshold: 0.9
  heard_as: {}              # Whisper's spelling of a name -> the book's
  strict_words: 3           # a piece this short must match letter for letter; 0 = off
  recheck_model: null       # a larger model that re-judges failed takes; AUDIOBOOKER_WHISPER_RECHECK_MODEL wins
  takes: {}                 # piece text -> seed, chosen by hand
```

See [engines.md](engines.md).

### `chapters` and `pronunciations` on a cast member

```yaml
cast:
  Garion:
    chatterbox_voice: teen.wav
    pronunciations: {Rundorig: Rundorrig}     # for this voice only
    chapters:
      "1-3": {chatterbox_voice: child-boy.wav, speed: 1.05}
```

`chapters` gives a character other values for a range of chapters: a boy who grows up, a voice that changes after an injury. A range is `"3"`, `"1-3"`, `"4-"` (from 4 on), `"-3"`, or several with commas; when two ranges hold a chapter the later one wins. It may set `kokoro_voice`, `elevenlabs_voice`, `elevenlabs_settings`, `chatterbox_voice`, `engine`, `speed`, `effect` and `pronunciations`. The numbers are the ones `audiobooker-book --chapters` uses (the position in `book.yaml`, so a prologue is chapter 1). For a single chapter rendered with `audiobooker`, pass `--chapter N`.

`pronunciations` on an entry are respellings for that voice alone, laid over the book's and the engine's; those in a `chapters` range are laid over the entry's own.

### Programs come from the machine, not the cast file (0.6.0)

`output.ffmpeg` and `output.ffprobe` are no longer read from the cast file (a warning says so when they are present). Audiobooker runs `ffmpeg`, `ffprobe` and `whisper-cli` from the PATH unless this machine says otherwise:

| Variable | Program |
|---|---|
| `AUDIOBOOKER_FFMPEG` | ffmpeg, for example a build with libfdk_aac for HE-AAC |
| `AUDIOBOOKER_FFPROBE` | ffprobe |
| `AUDIOBOOKER_WHISPER_BIN` | whisper.cpp's `whisper-cli`, for `verify` |

`--ffmpeg PATH` on the command line still wins. The same goes for paths: `AUDIOBOOKER_KOKORO_MODEL`, `AUDIOBOOKER_KOKORO_VOICES`, `AUDIOBOOKER_WHISPER_MODEL`, `AUDIOBOOKER_WHISPER_RECHECK_MODEL` and `AUDIOBOOKER_CHATTERBOX_URL`, when set on a machine, win over what the cast file says. Two reasons: a cast file may come from someone else and should not choose which program starts, and one cast file has to work on Linux and Windows, where the paths differ.

A bare program name is looked up on the PATH only, never in the current directory, and a cast file may not point `kokoro.model`, `kokoro.voices`, `verify.whisper_model` or `verify.recheck_model` at a network path (`//host/...`).

Linux: `export AUDIOBOOKER_FFMPEG=/usr/local/bin/ffmpeg-nonfree`. Windows (PowerShell): `setx AUDIOBOOKER_FFMPEG "C:\tools\ffmpeg\bin\ffmpeg.exe"`, then open a new terminal.
