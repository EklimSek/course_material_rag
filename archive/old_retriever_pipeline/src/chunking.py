"""Split documents into overlapping chunks (default 1000 chars / 200 overlap, as in the SyllabusQA paper).

Run: python src/chunking.py   ->  data/processed/chunks.jsonl
"""
import json
import re

from ingest import ROOT, load_own_docs, load_syllabusqa_syllabi

PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"

# Short line, no sentence-ending punctuation, e.g. "Grading Policy" or "COURSE DESCRIPTION:"
HEADING_RE = re.compile(r"^(?=.{3,60}$)[A-Z0-9][^.!?]*:?$")


def split_units(text, chunk_size):
    """Split into paragraphs; break any paragraph longer than chunk_size at sentence/word boundaries."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > chunk_size:
            cut = max(para.rfind(". ", 0, chunk_size), para.rfind("\n", 0, chunk_size))
            if cut < chunk_size // 2:
                cut = para.rfind(" ", 0, chunk_size)
            cut = cut + 1 if cut > 0 else chunk_size
            units.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            units.append(para)
    return units


def chunk_text(text, chunk_size=1000, overlap=200):
    """Pack paragraphs into chunks of up to chunk_size chars; each new chunk starts with ~overlap chars
    carried over from the end of the previous one, so an answer on a boundary appears whole somewhere."""
    chunks, current = [], ""
    for unit in split_units(text, chunk_size):
        if current and len(current) + len(unit) + 2 > chunk_size:
            chunks.append(current)
            tail = current[-overlap:]
            space = tail.find(" ")
            current = tail[space + 1:] if space >= 0 else tail
        current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def guess_section(text, previous):
    """Use the last heading-like line in the chunk as its section title (for citations)."""
    headings = [line.strip() for line in text.split("\n") if HEADING_RE.match(line.strip())]
    return headings[-1].rstrip(":") if headings else previous


def build_chunks(docs, source, chunk_size=1000, overlap=200):
    rows = []
    for doc_id, text in docs.items():
        section = ""
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            section = guess_section(chunk, section)
            rows.append({"chunk_id": f"{doc_id}::{i:03d}", "doc_id": doc_id, "source": source,
                         "section_title": section, "text": chunk})
    return rows


def load_chunks(path=CHUNKS_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    rows = build_chunks(load_syllabusqa_syllabi(), "syllabusqa") + build_chunks(load_own_docs(), "own")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_docs = len({r["doc_id"] for r in rows})
    print(f"{len(rows)} chunks from {n_docs} documents -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
