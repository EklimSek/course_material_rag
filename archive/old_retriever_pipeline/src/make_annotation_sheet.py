"""Prepare annotation files for your own course documents.

1. Put PDFs/DOCX/TXT in data/raw/own_docs/ and run:  python src/chunking.py
2. Run:  python src/make_annotation_sheet.py
   -> data/processed/own_chunks_for_annotation.csv  (read this while writing questions)
   -> data/processed/own_qa.csv                     (template, only created if it does not exist)
3. Fill own_qa.csv, one row per question:
     id                  q001, q002, ...
     doc_name            the doc_id the question is about (file name without extension)
     question_type       factual | summary | policy | deadline | yes/no | no answer
     question            e.g. "What is this course about?"
     answer              reference answer in your own words
     relevant_chunk_ids  chunk_id(s) holding the answer, separated by | (leave empty for "no answer")
"""
import csv

import pandas as pd

from chunking import PROCESSED_DIR, load_chunks

QA_COLUMNS = ["id", "doc_name", "question_type", "question", "answer", "relevant_chunk_ids"]


def main():
    own = [c for c in load_chunks() if c["source"] == "own"]
    if not own:
        print("No own documents found. Add files to data/raw/own_docs/ and re-run src/chunking.py.")
        return
    pd.DataFrame(own)[["doc_id", "chunk_id", "section_title", "text"]].to_csv(
        PROCESSED_DIR / "own_chunks_for_annotation.csv", index=False, encoding="utf-8-sig")
    qa_path = PROCESSED_DIR / "own_qa.csv"
    if not qa_path.exists():
        with open(qa_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(QA_COLUMNS)
    print(f"{len(own)} chunks from {len({c['doc_id'] for c in own})} documents -> "
          f"{PROCESSED_DIR / 'own_chunks_for_annotation.csv'}\nQuestions go in {qa_path}")


if __name__ == "__main__":
    main()
