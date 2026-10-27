"""Fine-tune a dense retriever (bi-encoder) on SyllabusQA question -> chunk labels.

Training examples are triplets (question, positive chunk, hard negative chunk):
  positive       a chunk that contains the answer span (from qrels_train.json)
  hard negative  the highest TF-IDF chunk of the *same syllabus* that is not relevant (and not an
                 overlapping neighbour of a relevant chunk), e.g. "late work policy" vs "attendance policy"
Loss: MultipleNegativesRankingLoss - for each question, pick its positive out of the positive + all
other chunks in the batch + the hard negatives (a softmax over cosine similarities).

One checkpoint is saved per epoch; the one with the best validation MRR@10 (same per-syllabus
evaluation as eval_retrieval.py) is copied to models/bge-small-syllabusqa.

Run: python src/train_retriever.py [--epochs 3 --batch-size 32 --lr 2e-5]
"""
import argparse
import json
import random
import shutil

import pandas as pd
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from chunking import PROCESSED_DIR, ROOT, load_chunks
from eval_retrieval import BASE_MODEL, FINETUNED_DIR, evaluate, load_eval_set
from retrievers import DenseRetriever, TfidfRetriever

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHECKPOINT_DIR = ROOT / "models" / "checkpoints"


def neighbours(chunk_id):
    doc, i = chunk_id.rsplit("::", 1)
    return {f"{doc}::{int(i) + d:03d}" for d in (-1, 0, 1)}


def build_triplets(chunks, seed=0):
    text = {c["chunk_id"]: c["text"] for c in chunks}
    qa = pd.read_csv(PROCESSED_DIR / "qa_train.csv", keep_default_na=False).set_index("id")
    qrels = json.load(open(PROCESSED_DIR / "qrels_train.json", encoding="utf-8"))
    tfidf = TfidfRetriever(chunks)
    rng = random.Random(seed)
    rows = []
    for qid, relevant in qrels.items():
        question, doc_id = qa.at[qid, "question"], qa.at[qid, "syllabus_name"]
        blocked = set().union(*(neighbours(r) for r in relevant))
        candidates = [cid for cid, _ in tfidf.search(question, doc_id, k=10) if cid not in blocked]
        if not candidates:
            continue
        for pos in relevant:
            neg = rng.choice(candidates[:3])  # one of the top-3 confusable chunks
            rows.append({"anchor": QUERY_PREFIX + question, "positive": text[pos], "negative": text[neg]})
    rng.shuffle(rows)
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chunks = [c for c in load_chunks() if c["source"] == "syllabusqa"]
    train_ds = build_triplets(chunks, args.seed)
    print(f"{len(train_ds)} training triplets")

    model = SentenceTransformer(BASE_MODEL)
    shutil.rmtree(CHECKPOINT_DIR, ignore_errors=True)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # avoid the same chunk twice in a batch (false negatives)
        save_strategy="epoch",
        logging_steps=20,
        seed=args.seed,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=train_ds,
                                         loss=MultipleNegativesRankingLoss(model))
    trainer.train()

    # Model selection on the validation split (never on test)
    val_df = load_eval_set("val")
    scores = {}
    for ckpt in sorted(CHECKPOINT_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        retriever = DenseRetriever(chunks, str(ckpt), query_prefix=QUERY_PREFIX)
        scores[ckpt] = evaluate(retriever, val_df)["MRR@10"].mean()
        print(f"{ckpt.name}: val MRR@10 = {scores[ckpt]:.4f}")
    best = max(scores, key=scores.get)
    shutil.rmtree(FINETUNED_DIR, ignore_errors=True)
    SentenceTransformer(str(best)).save(str(FINETUNED_DIR))
    print(f"best = {best.name} -> saved to {FINETUNED_DIR}")


if __name__ == "__main__":
    main()
