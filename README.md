# Course-Material QA Assistant (RAG): ITM 454 NLP final project

Team: SEK Eklim, KEO Phlyna, REN Vireakyuth, CHHEOUN Chanvistar (AUPP)

A student asks a question about a course syllabus. The system retrieves the relevant chunks with BGE-small, and Qwen2.5-1.5B-Instruct writes an answer with citations.

## Progress

| Stage | Status |
|---|---|
| 1. Baseline RAG (BGE-small + Qwen2.5-1.5B) + prompt tuning | ✅ Done (prompt v4 frozen, 2026-11-16) |
| 2. Better retrieval: hybrid BGE + BM25, reranker (no training) | ⏳ Next, can run in parallel with Stage 3 |
| 3. QLoRA fine-tuning of Qwen on the frozen v4 prompt | ⏳ Next, the priority |
| Chatbot over lecture PDFs (`ARCHITECTURE.md`), own documents, Streamlit demo, report | Later |

## Stage 1 results (SyllabusQA test set, 1,103 questions)

| Model | ROUGE-L | BERTScore |
|---|---|---|
| Paper: LLaMA-2-70B + RAG, zero-shot | 0.146 | 0.520 |
| Paper: GPT-4 + retrieval | 0.260 | 0.593 |
| Paper: LLaMA-2-13B + SFT + RAG (fine-tuned) | 0.429 | 0.702 |
| Ours, prompt v0 (original) | 0.315 | 0.602 |
| **Ours, prompt v4 (frozen)** | **0.280** | **0.599** |

Both of our runs use BGE-small + Qwen2.5-1.5B with k = 5, zero-shot. We beat every zero-shot model in the paper and GPT-4. The gap to the fine-tuned model is what Stage 3 targets.

### Prompt tuning (on val only)

Five prompt versions were compared on val. Each version adds one change to the previous one:

| Version | Change | Outcome |
|---|---|---|
| v0 | Original prompt | Baseline. Refuses 26% of answerable questions |
| v1 | Refuse less: work answers out from the rules and dates | Rejected: invents answers to unanswerable questions |
| v2 | + full sentences, citations at the end | Best score, but invents answers |
| v3 | + "Yes."/"No." with one short reason | Rejected: answers "No" when the syllabus is silent |
| v4 | + "No" only if the syllabus says no; otherwise "No/insufficient information" | **Chosen and frozen** in `data/prompts/rag_prompt_v4.json` |

v4 vs v0 on test:
- Yes/no correct: 0.658 vs 0.551.
- Gives a reason: 72% vs 27%.
- Wrong refusals: 0.149 vs 0.248.

ROUGE-L is lower (0.280 vs 0.315) because the human yes/no answers are a bare "Yes" or "No". No-answer accuracy also fell (0.387 vs 0.465), and on full val v4 missed the no-answer floor by one question, so choosing it was a judgement call. Stage 3 is expected to fix this.

Notebook sections 12–14 are the tuning tools:
- **12, retrieval-score gate:** it is off, because BGE-small scores don't separate answerable from unanswerable questions.
- **13, run log and selection rule:** `results/prompt_tuning/`.
- **14, prompt freeze:** Stage 3 loads it.

### Why we made each decision

**Why tune the prompt at all.** The first full test run with v0 showed two problems:
- The model refused 25% of answerable questions, including about half of the reasoning questions.
- Yes/no answers were a bare "Yes"/"No" with no explanation, which is not much help to a student.

Both looked like instruction problems, so we tried fixing the prompt before moving on to training.

**How we tested fairly**

| Decision | Why |
|---|---|
| Tune on **val** only, run **test** once at the end | Choosing a prompt by its test score would make the test result meaningless. The notebook blocks test runs unless the prompt is frozen. |
| Quick runs on **140 val questions** (20 per type), then confirm on the full val split | One full val run takes about 25 minutes, and a 140-question run takes about 4. This let us try many versions quickly with every question type covered equally. |
| Each version adds **one change** to the one before | So we can tell which change caused which effect. |
| A **hash of the prompt and settings** in every result file name | An earlier 35-question run had overwritten the full test results. With the hash, a new prompt always writes a new file and old answers are never reused by mistake. |
| Results sorted into **folders by file type** | Prompt tuning created many files per run, and one flat folder became hard to read. |
| **No-answer floor**: a version may not be more than 0.03 below v0 on no-answer accuracy | v1 showed that a prompt can raise its score by never refusing, which means inventing answers to questions the syllabus doesn't answer. The floor stops this from looking like a win. |
| Track **yes/no accuracy, "with reason" and "said No"** separately | ROUGE punishes the reasons we wanted, so we needed measures that show whether the yes/no goal was met. |

**Why each prompt version**

| Version | What we saw before it | What we changed | What happened |
|---|---|---|---|
| v1 | Qwen answered "not found" to *"Do I need MATH 101?"* when the syllabus listed Math 132. The answer had to be worked out, not copied. | Allowed answers that are worked out from rules and dates. | Wrong refusals fell from 28% to 8%, but no-answer accuracy fell from 0.40 to 0.20. **Rejected.** |
| v2 | Answers like "10%", answers starting with "[3]" and long copied passages | Complete sentences, citations at the end, no long quotes | Best score, but it still invented answers (no-answer accuracy 0.35, below the floor). |
| v3 | 30% of yes/no questions were refused, and answers gave no reason | "Yes."/"No." plus one short reason | Reasons on 70% of yes/no answers, but it answered 16 of 20 unanswerable questions, 6 of them with "No". **Rejected.** |
| v4 | v3 treated "the syllabus doesn't mention it" as "No" | "No" only when the syllabus says no; otherwise "No/insufficient information"; never answer with a related fact about something else | Passed the floor on 140 questions. **Chosen.** |

**Before vs after: real examples**

These are real answers from the 140 val questions. "Human" is the answer written in the SyllabusQA dataset. Questions are quoted exactly, typos included.

| Version | What it fixes | Question | Human answer | Before | After | Result |
|---|---|---|---|---|---|---|
| **v1** | Refusing answers that can be worked out | Do I have to have taken MATH 101 before taking this class? | No, you only need have taken Math 132 before this class. | **v0:** No/insufficient information ❌ | **v1:** No ✅ | Fixed: the syllabus lists Math 132, so the answer can be worked out |
| **v1** (side effect) | – | Can i use radium watches on the lab? | No/insufficient information | **v0:** No/insufficient information ✅ | **v1:** No. ❌ | Broken: an invented answer, so v1 was **rejected** |
| **v2** | Fragments instead of sentences | what are the total points given to exam1? | The total points given to exam1 is 100 points. | **v1:** 100 pts ⚠️ | **v2:** Exam 1 is worth 100 points. ✅ | Fixed: a complete sentence |
| **v3** | Yes/no with no reason | Is this course offered during the Spring semester of 2023? | Yes | **v0:** Yes ⚠️ | **v3:** Yes. The course description states it is offered in the Spring, 2023. ✅ | Fixed: the student can see why |
| **v4** | Saying "No" when the syllabus is silent | Is this class graded on a curve? | No/insufficient information | **v3:** No. ❌ | **v4:** No/insufficient information. ✅ | Fixed: no made-up policy |
| **v4** (still wrong) | – | Do we need a cell phone? | Yes | – | **v4:** No. ❌ | Not fixed: left for Stage 3 |

✅ correct  ⚠️ correct but not helpful enough  ❌ wrong

**Why v4 over v0 and v2 (full val, 957 questions)**
- **Reasoning questions improved.** Wrong refusals fell from 57% to 41% for single reasoning and from 52% to 29% for multi reasoning, with a higher BERTScore. Factual and summarization answers stayed the same.
- **The lower overall score is a style penalty.** It comes almost entirely from yes/no questions, where "Yes. [reason]" is compared with a bare human "Yes".
- **v2 vs v4.** v2 was slightly better on answerable questions, but v4 correctly refused about 6 more unanswerable questions. For a student assistant, a made-up deadline or policy does more harm than "not found".
- **Honest note.** On full val, v4 missed the no-answer floor by one question (65/135 vs 66), so choosing it over v0 was a judgement call for the yes/no goal, not a strict pass of the rule.

**Other decisions**
- **Retrieval-score gate turned off (τ = 0).** We tried it because the model invents answers to unanswerable questions. But the BGE-small best-chunk score is almost the same for answerable (0.66) and unanswerable (0.62) questions, so any cut-off blocks good questions as well. We will retry it with reranker scores in Stage 2.
- **Prompt frozen to a JSON file.** Stage 3 fine-tunes Qwen on this exact prompt. If the prompt changed later, the model would see inputs it was never trained on. Loading the file, instead of copying the text, keeps training and inference identical.
- **Few-shot examples built but not used.** They make every prompt longer and slower. We stopped once v4 met the goal, and few-shot can still be tried before Stage 3 starts.
- **Stopped prompt tuning after v4.** Five versions moved the score by only about 0.02. The remaining weak spots, reasoning and unanswerable questions, are what fine-tuning (Stage 3) fixes. In the paper, fine-tuning raised ROUGE-L from 0.146 to 0.429.

The full outputs are in `results/`, and you can open the CSVs without running anything. Each kind of file has its own folder:
- `summaries/`: the score tables.
- `answers/`: the model's answers.
- `scored/`: each answer with its scores.
- `comparison_with_paper/`: our scores next to the paper's.
- `prompt_tuning/`: the log of prompt experiments.

## Setup (Windows, once)

1. Install Python 3.12 (Anaconda is fine).
2. Open a terminal in the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install --timeout 180 --retries 10 torch --index-url https://download.pytorch.org/whl/cu124
   pip install --timeout 180 --retries 10 -r requirements.txt
   ```
   If you have no NVIDIA GPU, run `pip install torch` instead of the first install line. The notebook will then run on the CPU, which is much slower.
3. Get the dataset. If `data/raw/syllabusqa` is not already there:
   ```
   git clone https://github.com/umass-ml4ed/SyllabusQA data/raw/syllabusqa
   ```
4. The models (BGE-small, Qwen2.5-1.5B and deberta-xlarge-mnli for BERTScore, about 5 GB in total) download automatically the first time you run the notebook.

## Run

Open `notebooks/01_baseline_rag_syllabusqa.ipynb` in VS Code or Jupyter, pick the `.venv` kernel, and run all cells.

- **Quick check (a few minutes):** in the settings cell, set `N_QUESTIONS = 35` (5 per question type). This should give a ROUGE-L of about 0.26.
- **Full test run:** `N_QUESTIONS = None`. It takes about 25 minutes on a 6 GB RTX 3060. Use `PROMPT_VERSION = "v4"` for the frozen result, or `"v0"` for the original.
- If you run out of GPU memory, lower `BATCH_SIZE`.
- Use `SPLIT = "val"` for any prompt experiments. Never tune on test: the notebook only allows test with a frozen prompt.

`base_rag/base_rag.ipynb` is a separate demo where you upload any document and ask questions about it.
