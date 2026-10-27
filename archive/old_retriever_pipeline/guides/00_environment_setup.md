# Notebook 00: Environment Setup

**In one sentence:** install all the Python tools the project needs, and check that the graphics card (GPU) works.

You only need this notebook **once per computer** (or when something says "module not found").

---

## What is an "environment"?

Python projects use many add-on packages (like apps on a phone). Different projects may need different
versions, so we keep this project's packages in its own box called a **virtual environment**, the
folder `.venv` in the project.

A **kernel** is the Python engine that runs notebook cells. We registered one called
**"Python (course-rag)"** that uses the `.venv` box. **Always select this kernel**, otherwise the
notebook runs with a different Python that is missing our packages.

### How to select it
- **VS Code:** click **Select Kernel** (top right of the notebook), then **Jupyter Kernel...**, then **Python (course-rag)**.
- **Jupyter in the browser:** menu **Kernel**, then **Change kernel**, then **Python (course-rag)**.

---

## Section by section

### 1. Install Packages
Two cells with `%pip install ...`. The `%` means "run this as a command, not as Python".
- The first installs **PyTorch**, the deep-learning library, in its **GPU version** (CUDA 12.4). It's big
  (about 2.5 GB), so the first time is slow.
- The second installs everything else. If a package is already installed, pip just says
  "Requirement already satisfied", which is fine.

The `--timeout 180 --retries 10` part makes pip wait longer and retry, because downloads on our
network sometimes time out.

| Package | What it is used for |
|---|---|
| pandas | Tables (like Excel inside Python) |
| scikit-learn | TF-IDF (notebook 03) |
| nltk | Stopwords and stemming (notebook 03) |
| matplotlib, seaborn | Charts |
| rapidfuzz | Fuzzy text matching (notebook 02) |
| rank_bm25 | BM25 search (notebook 03) |
| torch | Neural networks, uses the GPU |
| sentence-transformers | The dense retriever and its training (notebook 04) |
| transformers, accelerate | Loading the Qwen AI model (notebook 06) |
| datasets | Holds the training examples (notebook 04) |
| pypdf, python-docx | Reading PDF and Word files (notebook 07) |
| rouge-score | Scoring generated answers (notebook 06) |

### 2. Check Versions and GPU
- The first cell tries to import each package and prints **OK** or **MISSING**.
- The second cell prints `CUDA available: True` and the GPU name (our RTX 3060 with 6 GB).

**Why the GPU matters:** neural networks do millions of multiplications. A GPU does them in parallel,
so training takes minutes instead of hours. Everything still works without a GPU, just much slower.

### 3. Download NLTK Data
Downloads the list of English **stopwords** ("the", "is", "and", ...), used in notebook 03.

### 4. Check the Dataset
Checks that the SyllabusQA files are where we expect: 63 syllabus files and train/val/test CSV files.
It also creates the `notebook_outputs/` folder where all results go.

---

## What you should see
- Every package shows **OK**.
- `CUDA available: True`.
- `Syllabus files : 63`, and `found` for all three CSV files.

## Common problems
| Problem | Fix |
|---|---|
| `MISSING torch` | Run the first install cell again and wait. Then **restart the kernel** (Kernel menu, then Restart). |
| `CUDA available: False` | You installed the CPU version of torch, or picked the wrong kernel. Check the kernel name. |
| Download times out | Just run the cell again; pip continues. |
| "Python (course-rag)" not in the list | Restart VS Code. If it's still missing, run in a terminal: `.venv\Scripts\python.exe -m ipykernel install --user --name course-rag --display-name "Python (course-rag)"` |
