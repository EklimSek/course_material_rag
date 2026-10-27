# Notebook 03: Baseline Retrieval (TF-IDF and BM25)

**In one sentence:** build two classic search methods that rank chunks by **shared words**, and measure
how good they are.

**Creates:** `notebook_outputs/results/retrieval_val_baselines.csv` and per-question result files

---

## What is a retriever?

A **retriever** takes a **question** and a **course**, and returns that course's chunks **sorted from most
to least relevant**. Like Google, but inside one syllabus.

Every retriever in this project has the same function:
```python
retriever.search(question, doc_id, k=10)   ->   [(chunk_id, score), ...]  best first
```
**`doc_id`** is the course. We only search inside that course's chunks.

**"Baseline"** means a simple standard method we try first. A fancy method (notebook 04) is only worth it
if it beats the baseline.

We compare on the **val** split (the "practice exam"). Test is saved for notebook 05.

---

## Section by section

### 1. Import Libraries and Load the Data
Loads the chunks and the **535 labelled val questions**. The helper `load_labelled_questions` reads the
CSV from notebook 02 and keeps only questions that have relevant chunks.

### 2. Text Preprocessing
Computers compare words as exact strings, so "Grading" and "grades" look totally different.
Preprocessing makes words comparable:

| Step | Example |
|---|---|
| lowercase | "Late" becomes "late" |
| split into words (tokens) | "late-work policy?" becomes `late`, `work`, `policy` |
| remove **stopwords** | drop "what", "is", "the", "for", "and" (they appear everywhere, so they carry no meaning) |
| **stemming** (Porter stemmer) | "assignments" becomes "assign", "policy" becomes "polici", "missed" becomes "miss" |

Stems look odd ("polici"), but that's fine: the computer only needs **the same stem for related words**.

The demo:
```
Original      : What is the policy for late assignments and missed exams?
TF-IDF tokens : ['polici', 'late', 'assign', 'miss', 'exam']
BM25 tokens   : ['what', 'is', 'the', 'policy', 'for', 'late', 'assignments', 'and', 'missed', 'exams']
```
BM25 uses only lowercase + split (as in the SyllabusQA paper), because BM25 already gives very common
words a tiny weight by itself.

### 3. Retriever 1: TF-IDF
**TF-IDF = Term Frequency x Inverse Document Frequency.** It gives each word in a chunk an importance score:
- **TF (term frequency):** the word appears often in this chunk, so it's important **for this chunk**.
- **IDF (inverse document frequency):** the word appears in few chunks overall, so it's **distinctive**.
  "course" is everywhere (low IDF); "plagiarism" is rare (high IDF).

Each chunk becomes a long list of numbers (a **vector**), one number per word in the vocabulary
(**73,327** words and word pairs). The question becomes a vector the same way. Then we measure
**cosine similarity**: how much the two vectors point in the same direction (1 = identical topic,
0 = nothing in common).

Extra settings:
- `ngram_range=(1, 2)`: also use **word pairs** (bigrams) like "late work" or "office hour", which carry
  more meaning than single words.
- `sublinear_tf=True`: a word appearing 10 times counts more than once, but **not 10 times more**
  (we use 1 + log(count)).

### 4. Retriever 2: BM25
**BM25** ("Best Match 25") is the classic search-engine formula. Same spirit as TF-IDF, with two
improvements:
- **Saturation (k1 = 1.5):** after a few repeats, repeating a word adds almost nothing. Saying "exam"
  20 times doesn't make a chunk 20 times more about exams.
- **Length normalisation (b = 0.75):** long chunks naturally contain more words, so they get a small
  penalty to keep things fair.

We build **one BM25 index per syllabus** (63 indexes).

### 5. Try Both Retrievers on One Question
Shows the top 3 chunks for one question. **RELEVANT** marks chunks that are in our answer key. Here both
put the correct chunk at rank 1.

### 6. Evaluation Metrics
For each question we know the relevant chunks (answer key) and the ranked list the retriever returned.

| Metric | Simple meaning | Example (relevant = B, D; ranking = A, B, C, D, E) |
|---|---|---|
| **Hit@k** | Is **at least one** correct chunk in the top k? (1 or 0) | Hit@1 = 0 (A is wrong), Hit@3 = 1 (B is there) |
| **Recall@k** | What **fraction of the correct chunks** are in the top k? | Recall@3 = 1/2 = 0.5 (found B, not D) |
| **Precision@k (P@k)** | What fraction of the top k **is correct**? | P@3 = 1/3 = 0.333 |
| **MRR@10** | 1 / position of the **first** correct chunk | first correct is B at rank 2, so 1/2 = 0.5 |
| **MAP** | Average "precision at each correct chunk" | at B (rank 2): 1/2; at D (rank 4): 2/4; average = 0.5 |

Then we **average each metric over all questions**.

**Which matters most for us?**
- **Hit@5:** we give the AI the top 5 chunks, so Hit@5 says how often the AI receives the evidence at all.
- **MRR@10:** rewards putting the correct chunk **near the top**.
- **P@5 is low by design:** most questions have only 1-2 correct chunks, so at most 2 of 5 can be correct
  (max P@5 is about 0.3). That is not a bad result.

### 7. Evaluate on the Validation Split
**Results (535 val questions):**
| | Hit@1 | Hit@5 | Recall@5 | P@5 | MRR@10 | MAP |
|---|---|---|---|---|---|---|
| **TF-IDF** | **0.665** | **0.927** | **0.876** | **0.246** | **0.778** | **0.743** |
| BM25 | 0.555 | 0.865 | 0.791 | 0.215 | 0.686 | 0.652 |

How to read it: with TF-IDF, **in 92.7% of questions a correct chunk is in the top 5**, and in 66.5%
it is the very first result.

The per-type table and chart show **MRR@10 for each question type**.

### 8. Observations
- **TF-IDF beats BM25 on every metric.** Stemming and word pairs help match how students phrase questions.
- BM25 struggles most with **summarization and multi factual** questions, whose answer is spread over
  several chunks. **Yes/no** questions are the easiest for both.

---

## Questions your teacher might ask
- **Why does TF-IDF beat BM25 here, when BM25 is usually better?** Our TF-IDF uses stemming and bigrams;
  our BM25 (like the paper's) uses raw words. The preprocessing makes the difference.
- **What is the weakness of both?** They only match **the same words**. "Can I hand in homework after the
  deadline?" and "Late submissions are penalised" share no words, so word matching fails. Notebook 04
  fixes this.
