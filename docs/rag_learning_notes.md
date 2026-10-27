# RAG learning notes

*Saved from a Q&A session on 2026-10-25. The scores in Part 3 are real output from our TF-IDF/BM25 retrievers. The fine-tuned retriever and the LLM answer have not been run yet, so those parts are marked **illustrative**.*

Contents:
1. How people train a RAG system (simple version)
2. SyllabusQA: the dataset and how the authors used it
3. Worked example: "What happens if I turn in an assignment late?"
4. Search vs. training, and what BGE is

---

# Part 1: How people train a RAG system (simple version)

## What is RAG?

Think of an **open-book exam**. A student who answers from memory may guess wrong. A student who can **look things up in the textbook first** and then write the answer does much better.

RAG works the same way. It has two parts:

| Part | Analogy | Job |
|---|---|---|
| **Retriever** | A **librarian** | Finds the few pages that probably contain the answer |
| **Generator** (the LLM) | A **writer** | Reads those pages and writes the answer |

```
Question ──► Librarian finds 5 pages ──► Writer reads them ──► Answer + "see page 3"
```

## Many RAG systems aren't trained at all

The most common approach is to **use ready-made parts**: a pretrained search model plus a pretrained LLM, joined together. That often works well enough.

People only start training when the results aren't good enough. Then there are **three options**, from most common to least common.

## Option 1: Train the librarian (retriever). This is the most common.

**The problem:** an off-the-shelf librarian doesn't know your subject. It might think "late policy" and "late registration" mean the same thing.

**How training works:** you show it lots of examples, and each example has three items:

- **A question:** "Can I submit homework late?"
- **The right page:** "Late work loses 10% per day…" ✅
- **A wrong page:** "Registration closes on Sept 5…" ❌

The model turns every text into a list of numbers (a "location" on a map of meaning). Training repeats one instruction:

> **"Move the question closer to the right page, and further from the wrong page."**

**"Hard negatives":** use wrong pages that *look* similar, for example pages that also contain the word "late". Those teach far more than random wrong pages, like studying with tricky practice questions instead of easy ones.

**How you check it worked:** ask "Did the right page show up in the top 5?" (Recall@5, Hit@5) and "How high was it ranked?" (MRR).

## Option 2: Train the writer (generator)

**The problem:** the LLM may ignore the pages and make things up, forget to cite its sources, or invent an answer when the pages don't contain one.

**How training works:** you show it examples made of a question, some retrieved pages and a **perfect answer** written by a person. The model learns to imitate that answer. Good training data includes:

- Answers that **quote and cite** the pages
- Cases where the pages *don't* contain the answer, with the correct reply "I couldn't find that"
- Cases with a **distracting wrong page** mixed in, so the model learns to ignore it

This is more expensive, because LLMs are big and you need good example answers.

## Option 3: Train both together. This is rare and advanced.

The writer gives the librarian feedback: "That page you gave me actually helped me answer, so give me more like it." Both improve as a team. The original RAG paper (Lewis et al., 2020) did this, but most real projects skip it.

## The usual recipe in practice

1. **Start simple:** keyword search (TF-IDF or BM25) plus a pretrained LLM. Measure how well it does.
2. **Try a pretrained "meaning-based" retriever** (a dense model) with no training.
3. **If retrieval is weak, fine-tune the retriever** with question/right-page/wrong-page triplets. It's cheap and gives a big improvement.
4. **Improve the writer with a better prompt first** ("answer only from the sources, cite [n]"). Fine-tune it only if that still isn't enough.
5. **Measure both parts separately:** did we find the right pages, and is the answer correct and faithful to them?

> **Summary:** Training RAG mostly means teaching the librarian to find the right pages, by showing it questions next to right and wrong pages. The writer is usually left as is and guided with good instructions.

---

# Part 2: SyllabusQA, the dataset and how the authors used it

Paper: Fernandez, Scarlatos and Lan, *SyllabusQA: A Course Logistics Question Answering Dataset*, ACL 2024. Code is in `data/raw/syllabusqa/code/`. (The paper's findings below are from memory; check exact numbers in the paper before quoting.)

## What's in the dataset

**63 real course syllabi** with about **5,000 student-style questions**. Each question has:

| Column | Meaning | Example |
|---|---|---|
| `syllabus_name` | Which syllabus it's about | "1. Syllabus 2023" |
| `question` | What a student asks | "Can I submit homework late?" |
| `answer` | The correct answer, written by a person | "Yes, with a 10% penalty per day." |
| `question_type` | One of 7 kinds | yes/no, factual, reasoning, summary, **no answer**… |
| `answer_span_1..5` | The sentences in the syllabus that prove the answer | "Late work loses 10% per day…" |
| `reasoning_step_1..5` | For reasoning questions, the logic steps | "Due Monday + 2 days late → 20% off" |

The data is split into **train / val / test**, and no syllabus appears in more than one split. So the test checks courses the model has **never seen**.

The **"no answer"** questions are ones the syllabus can't answer. The correct reply is "this isn't in the syllabus," so they test whether a system makes things up.

## How the authors did QA: three approaches

### A: Ask the LLM directly (zero-shot)
LLaMA-2 gets the question with **no syllabus text** and has to guess. This is the "closed-book" baseline, and it does badly.

### B: RAG with BM25 plus a fine-tuned LLM (their main approach)

```
Question ──► BM25 (NOT trained, just keyword search)
               │  splits the syllabus into 1000-char chunks (200 overlap), takes the top 5
               ▼
         Prompt = "You are a teaching assistant...
                   Snippet 1: ...  Snippet 5: ...
                   The question is: ...
                   The answer is:"
               ▼
         LLaMA-2-7B (TRAINED) ──► answer
```

How they trained the LLM (`finetune/model.py`, `finetune/batch_collator.py`):
- **Model:** `Llama-2-7b-chat`, loaded in **8-bit** to save memory.
- **LoRA:** only small "adapter" layers (rank 16) are trained, not the whole model. It's like adding sticky notes to a textbook instead of rewriting it.
- **Training example:** the prompt above, followed by the human-written `answer`.
- **Loss:** only on the answer part (prompt tokens are masked with `-100`). In plain words: "Given this question and these snippets, learn to write *this* answer."
- **Settings:** 3 epochs, learning rate 1e-4, batch size 8. They keep the checkpoint with the lowest validation loss.
- **Optional extras:** first predict the question type, or write reasoning steps, then answer ("show your work").

### C: GPT-4 with the whole PDF
They uploaded each syllabus PDF to OpenAI's Assistant with file search. This is a strong commercial reference point.

They also ran a **search-only baseline** (`zeroshot/search_baseline.py`): it returns the top BM25 chunk as the "answer," with no LLM. This checks how much the LLM adds.

## How they graded answers

1. **ROUGE-L:** word overlap with the human `answer`.
2. **BERTScore:** similarity of meaning.
3. **Fact-QA** (their new metric, `metric/eval_results.py`): GPT-4 splits an answer into small facts and counts how many the other answer supports ("Score: 2/3"). It runs in both directions, like precision and recall but for facts.

**Main finding (from memory):** LLMs come close to humans on word-overlap scores but fall clearly short on **factual correctness**. RAG and fine-tuning help, and "no answer" questions stay hard.

## The key point for us

**The authors never trained a retriever.** They kept BM25 fixed and trained the **writer**. Our project does the **opposite**: it trains the **retriever** and keeps the writer (Qwen2.5-1.5B) fixed.

They never needed "this chunk is the right one" labels, so the dataset has none. That's why we build **silver labels** by fuzzy-matching `answer_span` text to chunks.

| Dataset part | How we use it |
|---|---|
| `question` + `answer_span` + `train` split | Build triplets of question, right chunk and wrong chunk, then **train the retriever** |
| `val` split | Choose the best retriever checkpoint (never test) |
| `test` split | Final retrieval scores, plus a comparison against their BM25 setup |
| `answer` column | Grade our generated answers with ROUGE-L and BERTScore |
| `"no answer"` questions | Check whether our LLM correctly says "not found" |
| `question_type` | Per-type breakdown |
| Their chunking (1000/200) and BM25 top-5 | Copied on purpose, so our numbers are directly comparable |
| Fact-QA metric | Optional: copy the idea with a local LLM as the judge (no OpenAI key) |

> **Summary:** SyllabusQA gives us questions, answers and evidence sentences. The authors used it to teach the **writer** (LLaMA-2 + LoRA) on top of plain BM25. We use the same data to teach the **librarian**, the part they left untrained.

---

# Part 3: Worked example: "What happens if I turn in an assignment late?"

## The row in SyllabusQA (`train.csv`, id `uAduqTAmf2A2dI6f`)

```
syllabus_name : MIE 380 syllabus F22        (Operations Research II, UMass)
question_type : multi factual
question      : "What happens if I turn in an assignment late?"
answer        : "Late assignments will be penalized as follows: work submitted after
                 the due date will receive a 15% late penalty within the first 24 hours
                 and an additional 5% for up to 2 days after. After 2 days, no late work
                 will be accepted because solutions will then be posted. ... exceptions
                 may be made with at least 24 hours prior notice."
answer_span_1 : "All assignments are due before midnight (11:55pm) and must be uploaded..."
answer_span_2 : "...work submitted after the due date and time will be subject to a 15% late penalty..."
answer_span_3 : "Exceptions may be granted in the event of an emergency ... at least 24 hours prior..."
```

The dataset gives the **question**, the **answer** and the **evidence sentences**, but **not** which chunk holds the evidence.

## Step 1: Chunking (`chunking.py`)

The syllabus is cut into 14 overlapping chunks of about 1,000 characters:

```
MIE 380 syllabus F22
 ├── ::000  "Instructor... Course Description: Stochastic models..."
 ├── ::001  "Grade Composition... late breaking news... regrading..."    ← trap!
 ├── ::002  ...
 ├── ::004  "3. Late Submissions... due before midnight... 15% late penalty..."  ✅
 ├── ::005  "...up to 2 days... Exceptions may be granted... 24 hours prior..."   ✅
 └── ... up to ::013
```

The late policy spans **two chunks** (004 and 005), which is why it's "multi factual."

## Step 2: Find the right chunks automatically (`build_qrels.py`)

```
span_1 "All assignments are due before midnight..."   → matches ::004
span_2 "...15% late penalty within the first 24 hours" → matches ::004 (and the tail of ::005)
span_3 "Exceptions may be granted..."                  → matches ::005

qrels_train.json:  "uAduqTAmf2A2dI6f": ["::004", "::005"]     ← our "answer key"
```

## Step 3: Search, the librarian's job (`retrievers.py`), real output

| Rank | TF-IDF | BM25 |
|---|---|---|
| 1 | **::004 ✅** | ::001 ❌ (Grade Composition) |
| 2 | ::001 ❌ | **::004 ✅** |
| 3 | ::000 ❌ | ::000 ❌ |
| 4 | ::003 ❌ | ::002 ❌ |
| 5 | ::006 ❌ | ::011 ❌ |

- TF-IDF puts the main chunk first.
- BM25 is **fooled by chunk 001**, which contains "late" (in "late breaking news") and "assignments." The words match but the meaning doesn't.
- **Both miss chunk 005**, the "exceptions" part, because it shares almost no words with "turn in an assignment late."

Keyword search matches **words, not meaning**, and that's the gap our training is meant to close.

## Step 4: Score it (`eval_retrieval.py`)

The correct set is {004, 005}:

| | Hit@1 | Recall@5 | MRR |
|---|---|---|---|
| TF-IDF | 1 | 1/2 = **0.5** | 1/1 = **1.0** |
| BM25 | 0 | 1/2 = **0.5** | 1/2 = **0.5** |

This gets averaged over hundreds of **val/test** questions.

## Step 5: Train the librarian (`train_retriever.py`)

This question is in the **train** split, so it's a lesson rather than a test. It becomes training triplets:

```
(question,  positive,            hard negative)
("What happens if I turn in an assignment late?",
            chunk ::004 ✅,       chunk ::001 ❌  ← mentions "late" but is wrong)
("What happens if I turn in an assignment late?",
            chunk ::005 ✅,       chunk ::001 ❌)
```

BGE learns to move this question closer to 004 and 005 and push it away from 001. After about 1,600 lessons like this, it should learn that "turn in late" means "submitted after the due date."

**Illustrative expected result (not run yet):**

```
Fine-tuned BGE:  1. ::004 ✅   2. ::005 ✅   3. ::001 ...   →  Recall@5 = 1.0
```

We'll only know once we evaluate on **val** questions from syllabi the model has never seen.

## Step 6: The writer answers (`generate.py`, illustrative, not run yet)

```
Sources:
[1] (MIE 380, Late Submissions) "...due before midnight (11:55pm)... 15% late penalty within the first 24 hours and an additional 5%... up to 2 days..."
[2] (MIE 380, Late Submissions) "...after which solutions will be posted. Exceptions may be granted... at least 24 hours prior..."

Rule: Answer only from the sources. Cite [n]. If not found, say so.
Question: What happens if I turn in an assignment late?
```

Expected answer:

> Late work gets a **15% penalty within the first 24 hours** and an **extra 5% per day after that**, for up to 2 days [1]. After 2 days it isn't accepted, because solutions are posted [2]. Exceptions are possible for emergencies if you ask **at least 24 hours before** the deadline [2].
>
> 📎 Sources: MIE 380 syllabus F22 → Late Submissions (chunks 004, 005)

## Step 7: Grade the answer (`eval_generation.py`, still to write)

```
Our answer   vs.  dataset "answer" column  →  ROUGE-L, BERTScore
Cited [1],[2] → chunks 004, 005  ∈  qrels?  →  citation accuracy ✅
```

## The whole picture

```
 SyllabusQA row                     OUR PIPELINE
 ──────────────                     ────────────
 syllabus  ──────────────► 1. chunk into 14 pieces
 answer_span ────────────► 2. fuzzy-match → answer key {004, 005}
 question ───────────────► 3. retriever searches ──► top-5 chunks
                           4. compare to answer key ──► Recall, MRR   (evaluate the librarian)
 (train split only) ─────► 5. triplets → fine-tune BGE                (train the librarian)
                           6. top chunks → Qwen ──► answer + [citations]
 answer ─────────────────► 7. compare to human answer ──► ROUGE, BERTScore  (evaluate the writer)
```

---

# Part 4: Search vs. training, and what BGE is

## Step 3 and Step 5 use different librarians

We have **several candidate librarians**, and we compare them:

| Librarian | How it finds pages | Can it be trained? |
|---|---|---|
| **TF-IDF** | Counts matching words | ❌ No. It's a fixed formula |
| **BM25** | Counts matching words, slightly smarter | ❌ No. Also a fixed formula |
| **BGE** (before training) | Understands *meaning* | ✅ Yes |
| **BGE** (after our training) | Understands meaning *in syllabi* | This is the trained version |

**Search (Step 3)** = **use** a librarian to find pages. It's the same action whichever librarian does it.
**Training (Step 5)** applies **only to BGE**.

## The real order

```
1. Search with TF-IDF  → score it        ← done (baseline)
2. Search with BM25    → score it        ← done (baseline)
3. Search with BGE (untrained) → score it        ← "how good is it out of the box?"
4. TRAIN BGE on the train questions              ← Step 5
5. Search with BGE (trained) → score it          ← "did training help?"
6. Compare all scores → pick the best librarian
7. Best librarian finds pages → Qwen writes the answer
```

**Analogy:** you interview three librarians (TF-IDF, BM25, BGE) with the same test. Then you give one of them (BGE) a week of on-the-job training and test them again. Finally you hire whoever scored best.

## What is BGE?

**BGE = "BAAI General Embedding"**, a small free AI model from BAAI, a research lab in Beijing. We use `bge-small-en-v1.5` (about 33M parameters, tiny compared with an LLM).

It reads a piece of text and turns it into a **list of 384 numbers**: the text's **address on a "map of meaning."** Texts with similar meaning get nearby addresses.

```
"What happens if I turn in an assignment late?"         → 📍 (0.12, -0.40, ...)
"work submitted after the due date gets 15% penalty"    → 📍 (0.11, -0.38, ...)   ← close: similar meaning
"Grade Composition: Homework 5%, Exams 50%"             → 📍 (-0.55, 0.20, ...)   ← far away
```

- **How it searches:** put the question on the map, then return the **closest** chunks.
- **Why it beats TF-IDF/BM25:** it understands that "turn in late" ≈ "submitted after the due date," even with almost no shared words.
- **Why train it anyway:** BGE learned from general internet text, not syllabi. Training **adjusts its map** so syllabus questions land right next to their correct chunks:

```
Before training:  question 📍 ......... chunk 004 📍     (somewhat close)
After training:   question 📍 . chunk 004 📍             (very close)
                  chunk 001 "late breaking news" 📍 ............ (pushed away)
```

> **Summary:** Search (Step 3) means using a librarian. Training (Step 5) means teaching one, and only BGE can be taught. We test every librarian before and after, then keep the best one.
