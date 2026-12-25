# The label method: attribution without rewriting the text

> The tool splits the text into narration and quoted speech itself. A reader, which is a model over the API or an assistant that reads the chapter and writes a file, only answers who speaks each numbered quote.

`--parser api` (the default) has the model write every chapter back as segments. That costs output for every word of the book and relies on a coverage check to notice lost text. The label method costs a few tokens per quote, and the text cannot be lost because it never passes through the reader.

```
audiobooker-book book.epub --workdir work/pawn --parser labels     # the model labels
audiobooker-book book.epub --workdir work/pawn --parser external   # no model call at all
audiobooker-check work/pawn                                        # validate labels, write the QA report
```

## It starts by measuring the book

After the ingest, `style-report.md` says how the book marks speech: the share of the words that is quoted, how many quotes carry a speech verb, how many stand alone, how many paragraphs have damaged quotation marks. The label method is refused for a book that does not mark speech with double quotation marks (dash dialogue, single quotation marks, no marks at all) or whose quoting is damaged in more than 8% of the speech paragraphs. Use `--parser api` for such a book. For a book in single quotation marks or dash dialogue, api mode sends every passage to the model, narration included, since speech cannot be told from narration by its marks.

## Without any API: `--parser external`

1. **Cast.** Have the book read and write `<workdir>/characters.yaml`:

   ```yaml
   characters:
     - name: Mister Wolf          # the name the narration uses most
       aliases: [Wolf, Old Wolf, Belgarath]
       gender: male
       age: old
       lines: 100+                # or a number; decides who gets a voice of their own
       notes: gruff, dry humour
   pronunciations:
     Belgarath: BEL-guh-rath      # suggestions, they land in pronunciation_candidates
   ```

   The next run builds `cast.yaml` from it. Only capitalised aliases are kept, and a name that two characters share is dropped from both; "the old man" and "the king" are left to the reader of each scene.
2. **Tasks.** `audiobooker-book --workdir DIR --parser external --stop-after parse` writes `labels/NNN.task.md` per chapter: the answer format, the cast, the end of the previous chapter, and the chapter with every quote numbered as `<q12>"..."</q12>` and every paragraph as `[P34]`.
3. **Labels.** A reader writes `labels/NNN.labels.json`:

   ```json
   {
    "quotes": {"1": "Garion", "2": {"speaker": "Sleigh driver", "gender": "male"}},
    "repairs": {"30": [{"type": "narration", "text": "Garion flushed."},
                       {"type": "dialogue", "speaker": "Garion", "text": "I'm afraid of dungeons,"}]},
    "unquoted": [{"p": 41, "text": "We leave tonight.", "speaker": "Aunt Pol"}],
    "notes": ["P15: the tag reads 'the kind said', a scan error for the king"]
   }
   ```

   - `quotes`: one entry per numbered quote. A cast name, or an object with `speaker` and `gender` for someone who is not in the cast, optionally `delivery`. `"narrator"` for a quote that is not speech.
   - `repairs`: for a paragraph marked `[BROKEN QUOTES]`, or one whose numbering is plainly wrong, the paragraph split by hand.
   - `unquoted`: speech the book prints without quotation marks (sign language, a voice in someone's head), copied word for word.
4. **Check.** `audiobooker-check DIR` refuses a labels file with a quote left out, a repair or an unquoted line that does not match the paragraph's own words, or a result that is not letter for letter the chapter. It writes `segments/NNN.json` and `qa-report.md` and calls no model.
5. **Render.** The same `audiobooker-book --parser external` command without `--stop-after`. A chapter without valid labels fails loudly and the book is not assembled.

## The speaker the text names

Where the narration names the speaker right beside a quote (`"..." Silk said`, `"..." asked Barak`, `Silk said, "..."`), the label has to be that speaker. `audiobooker-check` compares every such place with the labels, using the cast's names and aliases, and lists the ones that differ in `qa-report.md`. It needs no reading, and a label list that slipped by one quote shows up at once. A pronoun tag ("he said") says nothing and is skipped.

## A second reading

Put an independent second answer at `labels/NNN.labels.b.json`. The first reading is used; every quote the two attribute differently is listed in `qa-report.md`. Those are the lines worth checking by hand before a long render.

## With the API: `--parser labels`

The same task text is sent to the model, one call per chapter, and the answer is stored as `labels/NNN.labels.json`. An answer that does not fit is retried on the fallback model, then the chapter fails. A labels file that is already there is used as it is, so chapters labelled by hand and by the model can be mixed. Delete the file to have a chapter labelled again.
