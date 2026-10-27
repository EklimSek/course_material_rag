"""Load course documents as plain text: SyllabusQA syllabi and your own PDFs/DOCX/TXT."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYLLABUSQA_DIR = ROOT / "data" / "raw" / "syllabusqa"
OWN_DOCS_DIR = ROOT / "data" / "raw" / "own_docs"


def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_syllabusqa_syllabi():
    """Return {syllabus_name: text}. Names match the `syllabus_name` column of the QA csv files."""
    text_dir = SYLLABUSQA_DIR / "syllabi" / "syllabi_redacted" / "text"
    return {p.stem: clean_text(p.read_text(encoding="ISO-8859-1")) for p in sorted(text_dir.glob("*.txt"))}


def read_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(path).paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_own_docs(folder=OWN_DOCS_DIR):
    """Return {file_stem: text} for every PDF/DOCX/TXT in data/raw/own_docs."""
    folder = Path(folder)
    if not folder.exists():
        return {}
    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in {".pdf", ".docx", ".txt"}]
    return {p.stem: clean_text(read_file(p)) for p in files}
