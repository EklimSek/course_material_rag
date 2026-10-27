# Notebook 06: RAG Answer Generation with Citations

**In one sentence:** connect the search method to a small AI language model so the system writes
**real answers with citations**, then measure how good those answers are.

**Needs:** notebooks 01, 02 and 04 first.
**First run:** downloads the AI model (about 3 GB) once.
**Creates:** `generation_test_sample.csv`, `generation_test_summary.csv`, `human_rating_sheet.csv`
in `notebook_outputs/results/`

---

## The full pipeline
```
question + course
      │
      ▼
 RETRIEVER (fine-tuned or BM25) ──► top 5 chunks
      │
      ▼
 PROMPT:  rules + "[1] chunk text ... [2] chunk text ... [5] ..." + the question
      │
      ▼
 LLM (Qwen 2.5, 1.5B) ──► "Late work loses 10% per day [2]."
      │
      ▼
 map [2] back to its chunk ──► show "Source [2]: 1. Syllabus 2023::005 - Class Policies"
```

---

## Section by section

### 1. Load the Data and the Retrievers
Loads the chunks, **BM25**, and our **fine-tuned dense retriever** from notebook 04.

### 2. Load the LLM
**LLM = Large Language Model**, an AI that writes text (like ChatGPT, but much smaller).
We use **`Qwen/Qwen2.5-1.5B-Instruct`**:
- **1.5B** = 1.5 billion parameters. Small enough for our 6 GB GPU.
- **Instruct** = trained to follow instructions and chat.
- `float16` = half-precision numbers, which halves the memory needed (about 3 GB).
- **We don't train it.** It's used exactly as downloaded. That was the promise in the proposal.

### 3. The Prompt
The **prompt** is the text we send to the LLM. It has two parts:

**System prompt (the rules):**
- Use ONLY the numbered sources. No outside knowledge.
- Answer clearly in 1-5 sentences (or a short list).
- Cite the source number after each fact, like [2].
- If the sources don't contain the answer, say exactly: *"I could not find this in the course materials."*

**User message:** the 5 retrieved chunks, numbered [1] to [5] with their section titles, then the question.

**The rules matter.** Without them, an LLM may **hallucinate**, i.e. invent a plausible-sounding answer.
Forcing it to stick to the sources and cite them makes answers checkable.

**The functions:**
- `generate(messages)` sends the prompt to the LLM and returns its reply.
  `do_sample=False` means the LLM always picks the most likely next word, so **the same question always
  gives the same answer** (reproducible results).
- `rag_answer(question, course, retriever)` does the full pipeline: retrieve, build the prompt, generate,
  then find the `[n]` numbers in the answer and map them back to chunks. It also notes whether the LLM
  **abstained** (said "could not find").
- `show(...)` prints the answer and the list of sources, marking which were **cited**.

### 4. Try It
Four demos:
1. *"What is this course about?"*: a summary question.
2. *"What happens if I submit an assignment late?"*: a policy question.
3. A real **no-answer** question from the test set: the correct behaviour is to say "could not find".
4. **Your own question.** Change `my_course` and `my_question` and run the cell. Course names are the
   syllabus file names (see notebook 01).

### 5. Evaluate the Generated Answers
We take **10 test questions of each of the 7 types = 70 questions**, and answer each **twice**: once with
**BM25** and once with the **fine-tuned** retriever, using the **same LLM**. Only the retriever differs, so
any difference in answer quality comes from retrieval.

**Metrics:**
| Metric | Simple meaning | Good value |
|---|---|---|
| **ROUGE-L F1** | How much the generated answer's words overlap with the reference answer (in the same order) | Higher |
| **No-answer accuracy** | On "no answer" questions, how often the LLM correctly says "could not find" | Higher |
| **False abstention** | On answerable questions, how often the LLM wrongly says "could not find" | **Lower** |
| **Citation accuracy** | Of answers with citations, how often at least one cited chunk is really relevant | Higher |

**About ROUGE-L:** it only compares words. "You lose 10% per day" vs. "A 10% daily penalty applies" mean
the same but get a low ROUGE score. So ROUGE is a **rough signal**, which is why we also do a human rating.

**The trade-off between the 2nd and 3rd metrics:** an LLM that always says "not found" gets perfect
no-answer accuracy but a terrible false-abstention rate. We want both to be good.

The cells show the summary table, ROUGE per question type, and 5 example answers next to the reference.

### 6. Save Results and the Human-Rating Sheet
`human_rating_sheet.csv` has **50 answers** from the fine-tuned system.

**Your to-do:** each team member rates each answer from **1 (bad) to 5 (good)**:
- **correctness**: is the answer right?
- **faithfulness**: is everything supported by the sources, with nothing made up?
- **clarity**: is it easy to understand?

Average the scores for the report. If several people rate, also check how much the raters agree.

---

## Common problems
| Problem | Fix |
|---|---|
| Very long first run | It's downloading 3 GB. Later runs load from the cache. |
| `CUDA out of memory` | Restart the kernel (it frees GPU memory used by other notebooks), then run only this notebook. |
| Section 5 takes a while | 140 answers at a few seconds each, about 10-15 minutes. It's normal. |

## Questions your teacher might ask
- **Why not train the LLM?** Out of scope by design: we test whether better **retrieval** alone improves
  answers. Training a 1.5B model also needs much more GPU memory than we have.
- **How do you prevent hallucination?** Strict prompt rules, citations, and an explicit "not found" answer,
  which we measure with no-answer accuracy.
- **Why compare BM25 and fine-tuned with the same LLM?** To show the effect of the retriever on the final answers.
