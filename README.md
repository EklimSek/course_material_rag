# Course-Material QA Assistant (RAG): ITM 454 NLP final project

Team: SEK Eklim, KEO Phlyna, REN Vireakyuth, CHHEOUN Chanvistar (AUPP)

A student asks a question about a course document, for example "What's the late policy?". The system retrieves the relevant chunks and a small local LLM writes the answer.

We built it in three stages and evaluated each on the SyllabusQA test set (Fernandez et al., 2024), then on our own AUPP documents:

1. **Stage 1, baseline:** BGE-small retrieval (top 5 chunks) and the base Qwen model.
2. **Stage 2, better retrieval without training:** hybrid search (BGE + BM25, merged with RRF) and the `bge-reranker-base` reranker.
3. **Stage 3, fine-tuning:** QLoRA fine-tuning of Qwen on SyllabusQA training prompts (4-bit, LoRA rank 16, 2 epochs). This is the only trained part of the system.

## Results

### SyllabusQA test set (1,103 questions)

| System                                             | ROUGE-L   | BERTScore | False abstain |
| -------------------------------------------------- | --------- | --------- | ------------- |
| Paper: LLaMA-2-70B + RAG, zero-shot                | 0.146     | 0.520     |               |
| Paper: LLaMA-2-13B + SFT + RAG                     | 0.429     | 0.702     |               |
| Stage 1: BGE + base Qwen                           | 0.315     | 0.602     | 0.248         |
| Stage 2: hybrid + rerank + base Qwen               | 0.313     | 0.608     | 0.228         |
| Stage 3: BGE + fine-tuned Qwen                     | 0.409     | 0.677     | 0.110         |
| **Stage 2 + 3: hybrid + rerank + fine-tuned Qwen** | **0.410** | **0.681** | **0.105**     |

"False abstain" is how often the model says "no information" on a question that does have an answer.

- **Fine-tuning gives the big gain** (ROUGE-L +0.09). It mostly fixes yes/no answers (0.52 → 0.90) and no-answer questions (0.46 → 0.72), and the model refuses far fewer reasoning questions.
- **Better retrieval gives no significant change**, with or without fine-tuning. A syllabus has only about 25 chunks, so BGE top 5 already finds the right part. The bottleneck is the model, not retrieval.
- The fine-tuned 1.5B model comes close to the paper's fine-tuned 13B model.

### Own documents (250 questions, 22 AUPP documents, out of domain)

CHHEOUN Chanvistar wrote 250 questions in SyllabusQA format over 22 AUPP course documents (`data/own_qa/`). We compare the baseline (Stage 1) and the final system (Stage 2 + 3) on them with the same setting used.

| System                                       | ROUGE-L   | Type-balanced ROUGE-L | BERTScore | False abstain | No-answer accuracy |
| -------------------------------------------- | --------- | --------------------- | --------- | ------------- | ------------------ |
| Baseline: BGE + base Qwen                    | 0.462     | 0.427                 | 0.694     | 0.135         | 0.593              |
| **Final: hybrid + rerank + fine-tuned Qwen** | **0.593** | **0.565**             | **0.801** | **0.027**     | **0.889**          |

The final system is clearly better (ROUGE-L +0.131, 95% interval +0.088 to +0.175) and wins on 20 of the 22 documents. Scores are higher than on SyllabusQA for both systems, so compare the systems with each other, not the two datasets.

All outputs and scores are CSV files in `results/`, so you can read them without running anything.

## Notebooks

All code is written inline in the notebook cells.

| Notebook                                            | What it does                                                                                                  |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `notebooks/01_baseline_rag_syllabusqa.ipynb`        | Stage 1: chunking, BGE retrieval, Qwen answers, ROUGE-L and BERTScore, comparison with the paper              |
| `notebooks/02_hybrid_rerank_syllabusqa.ipynb`       | Stage 2: hybrid search + reranker, compared with Stage 1                                                      |
| `notebooks/03_qlora_finetune_syllabusqa.ipynb`      | Stage 3: QLoRA fine-tuning and evaluation. `TRAIN = False` by default, so it only re-scores the saved answers |
| `notebooks/04_hybrid_rerank_qlora_syllabusqa.ipynb` | Stage 2 + 3: hybrid search + reranker with the fine-tuned model, and a table of all four systems              |
| `notebooks/05_own_docs_final_vs_baseline.ipynb`     | Baseline vs final system on our own 250 questions                                                             |
| `notebooks/pdf_qa_finetuned.ipynb`                  | Demo: ask questions about any PDF (`my_document.pdf` by default) with the fine-tuned model                    |
| `base_rag/base_rag.ipynb`                           | Demo: upload any document and ask questions about it (base model)                                             |

The fine-tuned LoRA adapter is included in `models/qlora_r16/final/`, so notebooks 04, 05 and the PDF demo work without training.

## Setup (Windows, once)

1. Install Python 3.12 (Anaconda is fine).
2. Open a terminal in the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install --timeout 180 --retries 10 torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   pip install --timeout 180 --retries 10 -r requirements.txt
   python -m nltk.downloader stopwords
   ```
   If you have no NVIDIA GPU, run `pip install torch==2.6.0` instead of the first install line. The notebooks will then run on the CPU, which is much slower, and the 4-bit fine-tuned model needs a GPU.
3. Get the dataset. If `data/raw/syllabusqa` is not already there:
   ```
   git clone https://github.com/umass-ml4ed/SyllabusQA data/raw/syllabusqa
   ```
   Our own documents are already in `data/own_qa/`.
4. The models (BGE-small, bge-reranker-base, Qwen2.5-1.5B and deberta-xlarge-mnli for BERTScore, about 6 GB in total) download automatically the first time you run a notebook.
