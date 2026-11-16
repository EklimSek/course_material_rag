# Course-Material QA Assistant (RAG): ITM 454 NLP final project

Team: SEK Eklim, KEO Phlyna, REN Vireakyuth, CHHEOUN Chanvistar (AUPP)

A student asks a question about a course syllabus. The system retrieves the relevant chunks with BGE-small, and Qwen2.5-1.5B-Instruct writes an answer with citations.

## Stage 1 results (SyllabusQA test set, 1,103 questions)

| Model | ROUGE-L | BERTScore |
|---|---|---|
| Paper: LLaMA-2-70B + RAG, zero-shot | 0.146 | 0.520 |
| **Ours: BGE-small + Qwen2.5-1.5B, k = 5** | **0.315** | **0.602** |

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
- **Full test run:** `N_QUESTIONS = None`. It takes about 25 minutes on a 6 GB RTX 3060 and should match the table above.
- If you run out of GPU memory, lower `BATCH_SIZE`.
- Use `SPLIT = "val"` for any prompt experiments. Never tune on test.

`base_rag/base_rag.ipynb` is a separate demo where you upload any document and ask questions about it.
