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
