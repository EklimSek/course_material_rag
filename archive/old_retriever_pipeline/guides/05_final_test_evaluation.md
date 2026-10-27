# Notebook 05: Final Evaluation on the Test Set

**In one sentence:** give all 5 search methods the **final exam** (the test split) **once**, and report
the results.

**Needs:** notebooks 01, 02 and 04 run first (04 makes the fine-tuned model).
**Creates:** `retrieval_test_all.csv`, `retrieval_test_mrr_by_type.csv` and per-retriever files in
`notebook_outputs/results/`

---

## Why a separate notebook, run only once?

All our decisions (preprocessing, which epoch, what to combine in the hybrid) were made by looking at
**val**. So val scores are a little optimistic: we "tuned" toward them.

The **test** split (616 labelled questions about **13 syllabi never used before**) gives an honest
estimate of how the system works on a new course. If we kept changing things after seeing test results,
test would become just another val. So: **run once, report what you get**, even if it's disappointing.

---

## Section by section

### 1. Load the Data and the Retrievers
Loads the helper code, the chunks and the test questions, then builds the 5 retrievers:
1. **TF-IDF** (word matching with stemming and word pairs)
2. **BM25** (classic word matching)
3. **Dense (zero-shot)**: BGE without training
4. **Dense (fine-tuned)**: our trained model from notebook 04
5. **Hybrid**: TF-IDF + fine-tuned, combined with RRF

The `assert` line stops with a clear message if the fine-tuned model doesn't exist yet.

### 2. Evaluate
- **The main table**: all metrics for all 5 retrievers on test. **This is the main result of the project.**
- **Val vs. test MRR@10**: if test is much lower than val, we overfitted our choices to val. A small
  drop is normal (different courses).
- **Bar chart**: the metrics side by side.

### 3. Results per Question Type
A **heatmap**: rows are question types, columns are retrievers, and darker blue means better.
It shows which kinds of questions each method handles well.

### 4. Is the Difference Significant?
If the fine-tuned model scores 0.82 and TF-IDF 0.78, is that a real improvement or just luck with
which questions ended up in the test set?

**Paired bootstrap test**, explained simply:
1. Randomly re-draw 616 questions from the test set, **with replacement** (some appear twice, some not
   at all). This is a "parallel universe" test set.
2. In that universe, check whether the new method still beats TF-IDF.
3. Repeat **1,000 times**.
4. **p = the fraction of universes where the new method was NOT better.**

**How to read p:**
- **p < 0.05**: the improvement is **statistically significant** (fewer than 5% of universes disagree).
- **p > 0.05**: the difference could be luck. Don't claim one method is better.

"Paired" means both methods are compared on the **same** questions each time, which is fairer.

Finally, everything is saved to CSV for the report.

---

## What to put in the report
1. The main test table (all 5 retrievers).
2. The per-type heatmap, with a sentence on the hardest types.
3. The improvement of the fine-tuned model over TF-IDF, with its p-value.
4. A sentence comparing val and test scores.

## Questions your teacher might ask
- **Why only once?** Using test to make decisions would make it a biased estimate.
- **Why are only 616 of 1,103 test questions used?** Only 4 of the 7 question types have answer spans,
  so only those can be graded for retrieval (see notebook 02).
