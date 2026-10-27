# Notebook 02: Relevance Labels (the "Answer Key")

**In one sentence:** for every question, find out **which chunk(s) contain the answer**. That gives us
an answer key to grade (and later train) our search methods.

**Creates:** `qa_train.csv`, `qa_val.csv`, `qa_test.csv`, `qrels_audit_sample.csv` in `notebook_outputs/`

---

## The problem

To grade a search method we must know the correct result. For example:
> Question: "What is the late policy?"  ->  correct chunk: `1. Syllabus 2023::005`

The dataset **doesn't tell us which chunk is correct**, because chunks are our own invention from notebook 01.
But it does give the **answer spans**: the sentences from the syllabus that contain the answer.
  
**Idea:** search for each answer span inside the chunks of the same syllabus. The chunk that contains
the span is the correct chunk.

These labels are called **qrels** (short for "query relevance judgements", the standard name in search
research). Because a computer made them and not a human, we call them **silver labels**. Human-made
labels would be "gold".

---

## Section by section

### 1. Import Libraries and Load the Chunks
Loads the chunks from notebook 01 and groups them by syllabus, so we only look inside the right one.

### 2. How Fuzzy Matching Works
Why not just check `span in chunk`? Because spans are often not copied exactly: extra spaces, small
word changes, sometimes paraphrased.

**Fuzzy matching** (`rapidfuzz.partial_ratio`) gives a **similarity score from 0 to 100**. It looks for
the part of the chunk that best matches the span. Our demo:

| Span | Score |
|---|---|
| Exact copy of the chunk sentence | **100** |
| Same meaning with small word changes | **82.7** |
| Unrelated sentence about office hours | **41.9** |

### 3. Match Each Answer Span to Chunks
The rules, in order:

1. **Skip tiny spans** (shorter than 15 characters, like "Yes" or "10%"). They match almost everywhere.
2. **Fuzzy match** the span against every chunk of that syllabus. If the best score is **80 or more**,
   that chunk is relevant.
   - Because chunks overlap, the span may be in **two** chunks. We keep every chunk within 2 points of
     the best score.
   - If **more than 3 chunks** match, the span is too common (e.g. a sentence repeated all over the
     syllabus), so we skip it and mark it `too_generic`.
3. **Fallback:** if no chunk reaches 80, the span was probably reworded too much. Then we use **BM25**
   (a word-matching search, explained in notebook 03) to pick the single most similar chunk, and mark it
   `bm25_fallback`.

A question can have up to 5 spans. Its relevant chunks are **all chunks matched by any of its spans**.

### 4. Check the Labels
**Results:**
| | Number |
|---|---|
| Labelled questions | train **1,666** / val **535** / test **616** |
| Spans matched by fuzzy match | **88.9%** |
| Spans matched by BM25 fallback | **10.7%** |
| Spans skipped as too generic | **0.4%** |
| Relevant chunks per question | **1.54** on average |

Only 4 question types get labels (yes/no, single factual, multi factual, summarization), because only
they have spans. The other three types are still useful in notebook 06, for example to check that the
AI says "I could not find this" for no-answer questions.

The last cell prints real examples (question, span, matched chunk) so you can see it works.

### 5. Save
- `qa_{split}.csv`: every question, plus a column `relevant_chunk_ids` (IDs separated by `|`, empty if none).
- `qrels_audit_sample.csv`: **50 random matches for a human check.**

---

## Your to-do: the label audit
Open `notebook_outputs/qrels_audit_sample.csv` in Excel. For each row, read the `span` and the
`chunk_text`. Does the chunk really contain that information? Write **y** or **n** in the `correct` column.

Then: % correct = (number of y) / 50. **Target: above 85%.** Put this number in the report; it shows
our answer key is trustworthy.

## Questions your teacher might ask
- **Why not label by hand?** About 2,800 questions would take far too long. Automatic labels plus a
  hand-checked sample is a common research practice.
- **Doesn't the BM25 fallback favour BM25 in the evaluation?** A little, for about 11% of spans. Even so,
  TF-IDF beats BM25 in notebook 03, so the conclusion holds.
- **Why threshold 80?** High enough that unrelated text doesn't match (it scores around 40), low enough
  to allow small wording changes (around 80-90).
