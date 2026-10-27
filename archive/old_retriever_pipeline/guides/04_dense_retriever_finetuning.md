# Notebook 04: Dense Retriever and Fine-Tuning (the Training Notebook)

**In one sentence:** use a neural network that understands **meaning** instead of exact words, then
**train (fine-tune)** it on our syllabus questions so it becomes better at this specific job.

**This is the only notebook where we train a model.**

**Creates:** `notebook_outputs/models/bge-small-syllabusqa/` (the trained model) and
`notebook_outputs/results/retrieval_val_all.csv`

**Time:** about 5-10 minutes on the RTX 3060.

---

## The idea: meaning as a position on a map

Imagine a huge map where every sentence has a location, and **sentences with similar meaning are close together**:

```
   "Late submissions are penalised"  •  • "Can I hand in homework after the deadline?"

                                                       • "The library is open until 10 pm"
```
A neural network called an **embedding model** gives each text its coordinates. The coordinates are a
list of **384 numbers**, called an **embedding** or **vector**.

To search: compute the coordinates of the question and of every chunk, and return the **closest chunks**
(highest **cosine similarity**). It's called **dense** retrieval because every one of the 384 numbers is
used. TF-IDF vectors, by contrast, are mostly zeros ("sparse").

**Bi-encoder:** question and chunk are turned into vectors **separately**. So all chunk vectors can be
computed once in advance, and searching is fast.

Our model: **`BAAI/bge-small-en-v1.5`**, a small (33 million parameters) but strong free embedding model.

---

## Section by section

### 1. Import Libraries and Load the Data
The first big cell is **helper code copied from notebooks 02-03** (TF-IDF, BM25, metrics, plus new
`DenseRetriever` and `HybridRetriever` classes). It's copied so this notebook runs on its own.

Then we load the chunks, the **1,666 train questions** (to learn from) and the **535 val questions**
(to judge).

### 2. Zero-Shot Dense Retrieval
**Zero-shot** = using the model **as downloaded, without any training on our data**.

**The prefix:** BGE was trained with the sentence *"Represent this sentence for searching relevant
passages: "* in front of every **question** (not in front of the chunks). We add it too
(`BGE_PREFIX`), because the model works best when used the way it was trained.

**The demo** compares *"Can I hand in homework after the deadline?"* with:
- "Late submissions are penalised 10% per day." gives a **high** similarity, with no shared words!
- "The library is open until 10 pm." gives a **lower** similarity.

This is exactly what TF-IDF and BM25 cannot do.

Then we evaluate TF-IDF, BM25 and zero-shot dense on val, in the same table format as notebook 03.

### 3. Build Training Examples (Triplets)
The model learns from **triplets**:

| Part | What it is | Example |
|---|---|---|
| **anchor** | the question | "What is the late work policy?" |
| **positive** | a chunk that **does** contain the answer (from notebook 02) | the "Late Work" chunk |
| **negative** | a chunk that looks similar but **doesn't** answer it | the "Attendance Policy" chunk |

**Training goal:** move the question **closer** to the positive and **further** from the negative on the map.

**Why "hard" negatives?** A random negative (e.g. the reading list) is too easy; the model learns nothing.
So we pick one of the **top-3 TF-IDF chunks that are NOT correct**. They look similar on the surface, so
the model must learn the fine difference.

**Careful:** chunks right **next to** a correct chunk overlap with it (notebook 01), so they may contain
part of the answer. The `neighbours` function excludes them from the negatives.

A question with 2 correct chunks gives 2 triplets, so we get somewhat more triplets than questions.

### 4. Fine-Tune the Model
**Fine-tuning** = taking a model that already knows English and giving it a bit of extra training on our
specific task. Much cheaper than training from zero.

**The loss function: MultipleNegativesRankingLoss.** It's like a multiple-choice quiz:
- The model sees a **batch of 32 questions**.
- For each question, the "answer options" are: its correct chunk, the correct chunks of the **other 31
  questions**, and all the hard negatives, about **64 options** in total.
- The model must give the correct chunk the highest similarity. The **loss** is how wrong it was.
  Training adjusts the network to make the loss smaller.
- The nice trick: the other questions' chunks act as **free extra wrong answers**.

**Settings (you can change these):**
| Setting | Value | Meaning |
|---|---|---|
| `num_train_epochs` | 3 | Go through all training triplets 3 times |
| `per_device_train_batch_size` | 32 | 32 questions per step. **Lower to 16 if you get "CUDA out of memory"** |
| `learning_rate` | 2e-5 (0.00002) | Size of each adjustment. Small, so we don't destroy what the model already knows |
| `warmup_ratio` | 0.1 | Start with a tiny learning rate for the first 10% of steps, then go up |
| `fp16` | True on GPU | Half-precision numbers: faster, less memory |
| `NO_DUPLICATES` | — | Never put the same chunk twice in a batch (it would be counted as both right and wrong) |
| `save_strategy="epoch"` | — | Save a copy of the model after each epoch |
| `seed` | 42 | Fixes the randomness so results can be reproduced |

**While training** you'll see a progress bar and the **loss** every 20 steps. **The loss should go down.**
The loss-curve chart shows this.

### 5. Choose the Best Epoch on Validation
After each epoch we saved a copy (a **checkpoint**). Now we score each checkpoint on **val** with
MRR@10, and keep the best one. Epoch 0 in the chart is the zero-shot model, for comparison.

**Why not just take the last epoch?** Too much training can make a model memorise the training questions
(**overfitting**) and do worse on new courses. Val tells us when to stop.

**Why val and not test?** If we chose using test, the test score would be "studied for" and too optimistic.

The best model is saved to `notebook_outputs/models/bge-small-syllabusqa/`. The checkpoints are deleted
(each is about 400 MB).

### 6. Hybrid Retriever (Reciprocal-Rank Fusion)
Word matching (TF-IDF) and meaning matching (dense) make **different mistakes**. Why not combine them?

**Reciprocal-Rank Fusion (RRF)**: each retriever "votes" for chunks based on their **rank**:
```
score(chunk) = 1 / (60 + rank in TF-IDF)  +  1 / (60 + rank in fine-tuned dense)
```
A chunk ranked high by **both** gets the most points. We use **ranks, not raw scores**, because TF-IDF
scores and dense scores are on different scales and can't be added directly. The 60 is a standard
constant that stops rank 1 from dominating too much.

We fuse **TF-IDF** (the best word-matching method in notebook 03) with the **fine-tuned** model.

The final table compares all 5 retrievers on val, and the chart shows MRR@10 per question type.

### 7. Observations
Look at the table and discuss:
- How much does **fine-tuning** improve over **zero-shot**? And over **TF-IDF**?
- Does the **hybrid** beat both of its parts?
- Which question types improved most?

---

## How to retrain / experiment
1. Change a setting in section 4 (e.g. `num_train_epochs=5` or `learning_rate=3e-5`).
2. Run the notebook from the top. The old model is overwritten.
3. Compare val MRR@10 and keep the settings with the best **val** score. Write down each try for the report.
4. Re-run notebooks 05 and 06 afterwards, so they use the new model.

## Common problems
| Problem | Fix |
|---|---|
| `CUDA out of memory` | `per_device_train_batch_size=16`, then restart the kernel and run again |
| Very slow training | Check that the device prints `cuda`, not `cpu`; see guide 00 |
| First run pauses on "downloading" | The BGE model (about 130 MB) is being downloaded once |

## Questions your teacher might ask
- **What exactly is trained?** Only the embedding model (the retriever), never the answer-writing AI.
- **Where do the training labels come from?** From the silver labels of notebook 02, train split only.
- **Why hard negatives?** Easy negatives teach nothing; similar-looking wrong chunks teach precise distinctions.
