"""
ITM 454 NLP final project - Stage 3: QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on SyllabusQA (with RAG context).

Put this file in the PROJECT ROOT (next to requirements.txt) and run it from there.

Extra installs (on top of requirements.txt, inside the .venv):
    pip install peft bitsandbytes accelerate

Usage:
    # 1) smoke test: ~50 examples, 1 epoch. Check it runs and note the time per step.
    python qlora_syllabusqa.py train --max_train 50 --epochs 1 --val_n 14 --out models/smoke

    # 2) real training (all 3,018 training questions)
    python qlora_syllabusqa.py train --epochs 2 --out models/qlora_r16

    # 3) evaluate on VAL while you experiment (never tune on test)
    python qlora_syllabusqa.py eval --adapter models/qlora_r16/final --split val --run qlora_r16

    # 4) final number on TEST, once
    python qlora_syllabusqa.py eval --adapter models/qlora_r16/final --split test --run qlora_r16

How it works (same pipeline as notebooks/01_baseline_rag_syllabusqa.ipynb, nothing about retrieval changed):
    syllabus -> clean -> chunk (1000/200) -> BGE-small -> top-5 chunks -> prompt -> Qwen -> answer
Training example = the exact prompt the baseline builds (5 retrieved snippets + question)
                   -> the human answer from SyllabusQA. Loss is computed on the answer tokens only.
Base model is loaded in 4-bit NF4 (QLoRA); only the small LoRA adapters (~18M parameters) are trained.

Two deliberate differences from the baseline prompt:
    * The "cite the snippet number [n]" rule is removed. The human answers contain no citations, so training
      on them would teach the model NOT to cite, and an instruction that says "cite" would contradict the targets.
    * Everything else (rules, "Yes"/"No" first, the exact not-found sentence) is identical.
"""
import argparse
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ paths and constants (same as the baseline)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "data" / "raw" / "syllabusqa"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 1000
OVERLAP = 200
TOP_K = 5
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 256
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NOT_FOUND = "No/insufficient information"

SYSTEM_PROMPT = f'''You are a teaching assistant answering a student's question about a course, using snippets from the course syllabus.
Rules:
- Use ONLY the numbered snippets. Do not use outside knowledge.
- Answer briefly and directly, in 1-3 sentences.
- For a yes/no question, start the answer with "Yes" or "No".
- If the snippets do not contain the answer, reply exactly: "{NOT_FOUND}"'''

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ------------------------------------------------------------------ data: clean, chunk (copied unchanged from the baseline)
def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_units(text, chunk_size):
    # Split into paragraphs; break any paragraph longer than chunk_size at sentence/word boundaries.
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


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks, current = [], ""
    for unit in split_units(text, chunk_size):
        if current and len(current) + len(unit) + 2 > chunk_size:
            chunks.append(current)
            tail = current[-overlap:]
            space = tail.find(" ")
            current = tail[space + 1:] if space >= 0 else tail  # start the overlap on a whole word
        current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def load_split(split, n_questions=None):
    """Questions of one split + the chunks of the syllabi they use."""
    syllabi = {p.stem: p.read_text(encoding="ISO-8859-1")
               for p in sorted((DATA_DIR / "syllabi" / "syllabi_redacted" / "text").glob("*.txt"))}
    qa = pd.read_csv(DATA_DIR / "data" / "dataset_split" / f"{split}.csv")
    qa["question_type"] = qa["question_type"].str.lower().str.replace("-", " ")
    assert qa["syllabus_name"].isin(syllabi).all(), "some questions point to a missing syllabus"
    if n_questions:
        per_type = -(-n_questions // qa["question_type"].nunique())  # ceiling division
        qa = qa.groupby("question_type").head(per_type).reset_index(drop=True)
    chunks_by_syllabus = {name: chunk_text(clean_text(syllabi[name])) for name in qa["syllabus_name"].unique()}
    return qa, chunks_by_syllabus


def add_retrieval(qa, chunks_by_syllabus):
    """BGE-small top-k retrieval inside each question's own syllabus (same as the baseline). Frees the GPU afterwards."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(EMBED_MODEL, device=device)
    vectors_by_syllabus = {name: embedder.encode(chunks, batch_size=32, normalize_embeddings=True)
                           for name, chunks in chunks_by_syllabus.items()}
    question_vectors = embedder.encode([QUERY_PREFIX + q for q in qa["question"].astype(str)],
                                       batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    ids, all_scores = [], []
    for v, s in zip(question_vectors, qa["syllabus_name"]):
        scores = vectors_by_syllabus[s] @ v
        best = np.argsort(-scores)[:TOP_K]
        ids.append(best.tolist())
        all_scores.append(scores[best].round(4).tolist())
    qa = qa.copy()
    qa["chunk_ids"] = ids
    qa["chunk_scores"] = all_scores
    del embedder
    if device == "cuda":
        torch.cuda.empty_cache()
    return qa


def build_messages(row, chunks_by_syllabus):
    chunks = chunks_by_syllabus[row["syllabus_name"]]
    snippets = "\n\n".join(f"[{n}] {chunks[i]}" for n, i in enumerate(row["chunk_ids"], 1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Syllabus snippets:\n{snippets}\n\nQuestion: {row['question']}"}]


# ------------------------------------------------------------------ training
def encode_example(tokenizer, messages, answer, max_len):
    """prompt tokens (masked out of the loss) + answer tokens + <|im_end|> (the loss is only on these)."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(str(answer).strip() + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_len:
        return None
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def make_examples(split, n_questions, tokenizer, max_len):
    qa, chunks = load_split(split, n_questions)
    qa = add_retrieval(qa, chunks)
    examples, skipped = [], 0
    for _, row in qa.iterrows():
        ex = encode_example(tokenizer, build_messages(row, chunks), row["answer"], max_len)
        if ex is None:
            skipped += 1
        else:
            examples.append(ex)
    lengths = [len(e["input_ids"]) for e in examples]
    print(f"{split}: {len(examples)} examples (skipped {skipped} longer than {max_len} tokens); "
          f"tokens per example: mean {np.mean(lengths):.0f}, max {max(lengths)}")
    return examples


def collate(batch, pad_id, device):
    import torch
    longest = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), longest), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.long)
    for i, b in enumerate(batch):  # right padding
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


def answer_loss(peft_model, batch):
    """Cross-entropy on the answer tokens only.
    The vocabulary has 152k tokens, so computing logits for all ~1.5k prompt positions would need several GB.
    We run the transformer body, then apply lm_head ONLY to the answer positions (a few dozen tokens)."""
    import torch
    import torch.nn.functional as F

    inner = peft_model.base_model.model  # the Qwen2ForCausalLM that contains the LoRA layers
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = inner.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                             use_cache=False).last_hidden_state
        targets = batch["labels"][:, 1:]
        keep = targets != -100
        logits = inner.lm_head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), targets[keep])


def load_4bit_base():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(LLM_NAME, quantization_config=bnb, device_map={"": 0},
                                                dtype=torch.bfloat16)


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        sys.exit("QLoRA needs an NVIDIA GPU (bitsandbytes 4-bit). No CUDA device found.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    train_ex = make_examples("train", args.max_train, tokenizer, args.max_len)
    val_ex = make_examples("val", args.val_n, tokenizer, args.max_len)

    model = load_4bit_base()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    micro_per_epoch = math.ceil(len(train_ex) / args.micro_bs)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    print(f"{len(train_ex)} train examples | effective batch {args.micro_bs * args.grad_accum} | "
          f"{steps_per_epoch} optimizer steps per epoch | {total_steps} in total")

    @torch.no_grad()
    def validation_loss():
        model.eval()
        losses = [answer_loss(model, collate(val_ex[i:i + args.micro_bs], tokenizer.pad_token_id, device)).item()
                  for i in range(0, len(val_ex), args.micro_bs)]
        model.train()
        return float(np.mean(losses))

    log, step, t0 = [], 0, time.time()
    rng = random.Random(args.seed)
    print(f"validation loss before training: {validation_loss():.4f}")
    model.train()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_ex)))
        rng.shuffle(order)
        micro_batches = [order[i:i + args.micro_bs] for i in range(0, len(order), args.micro_bs)]
        for g in range(0, len(micro_batches), args.grad_accum):
            group = micro_batches[g:g + args.grad_accum]
            step_loss = 0.0
            for mb in group:
                batch = collate([train_ex[i] for i in mb], tokenizer.pad_token_id, device)
                loss = answer_loss(model, batch) / len(group)
                loss.backward()
                step_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "epoch": epoch, "train_loss": step_loss, "lr": scheduler.get_last_lr()[0]})
            if step % 5 == 0 or step == total_steps:
                elapsed = time.time() - t0
                eta = elapsed / step * (total_steps - step) / 60
                print(f"epoch {epoch} step {step}/{total_steps}  loss {step_loss:.4f}  "
                      f"lr {scheduler.get_last_lr()[0]:.2e}  {elapsed / 60:.1f} min elapsed, ~{eta:.0f} min left")
            if args.save_every and step % args.save_every == 0:
                model.save_pretrained(out_dir / "last")  # safety copy in case the run is interrupted
        val_loss = validation_loss()
        log.append({"step": step, "epoch": epoch, "val_loss": val_loss})
        print(f"===== epoch {epoch} done | validation loss {val_loss:.4f} =====")
        model.save_pretrained(out_dir / f"epoch{epoch}")
        pd.DataFrame(log).to_csv(RESULTS_DIR / f"train_log_{out_dir.name}.csv", index=False)

    model.save_pretrained(out_dir / "final")
    print(f"adapter saved to {out_dir / 'final'}  (total {(time.time() - t0) / 60:.1f} min)")


# ------------------------------------------------------------------ evaluation (same generation + scoring as the baseline)
def evaluate(args):
    import gc

    import torch
    from peft import PeftModel
    from rouge_score import rouge_scorer
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        sys.exit("No CUDA device found.")
    device = "cuda"
    adapter_dir = ROOT / args.adapter
    run_name = f"bge-small_qwen2.5-1.5b-{args.run}_k{TOP_K}"
    out_path = RESULTS_DIR / f"rag_{args.split}_{run_name}.csv"

    qa, chunks_by_syllabus = load_split(args.split, args.n)
    qa = add_retrieval(qa, chunks_by_syllabus)

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, padding_side="left")
    model = PeftModel.from_pretrained(load_4bit_base(), adapter_dir)
    model.eval()

    def generate_batch(list_of_messages):
        prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in list_of_messages]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return [tokenizer.decode(t, skip_special_tokens=True).strip() for t in new_tokens]

    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    done_ids = set(done["id"]) if len(done) else set()
    todo = qa[~qa["id"].isin(done_ids)].copy()
    todo["prompt_chars"] = [sum(len(m["content"]) for m in build_messages(r, chunks_by_syllabus)) for _, r in todo.iterrows()]
    todo = todo.sort_values("prompt_chars")
    print(f"{len(done_ids)} already answered, {len(todo)} to go (delete {out_path.name} to start over)")

    rows = done.to_dict("records")
    t0 = time.time()
    for start in tqdm(range(0, len(todo), args.batch_size)):
        batch = todo.iloc[start:start + args.batch_size]
        answers = generate_batch([build_messages(r, chunks_by_syllabus) for _, r in batch.iterrows()])
        for (_, r), pred in zip(batch.iterrows(), answers):
            rows.append({"id": r["id"], "syllabus_name": r["syllabus_name"], "question_type": r["question_type"],
                         "question": r["question"], "answer": r["answer"], "prediction": pred,
                         "chunk_ids": r["chunk_ids"], "chunk_scores": r["chunk_scores"]})
        pd.DataFrame(rows).to_csv(out_path, index=False)
    if len(todo):
        print(f"{len(todo)} questions in {(time.time() - t0) / 60:.1f} min")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ---- scoring ----
    res = pd.read_csv(out_path)
    res = res[res["id"].isin(qa["id"])].reset_index(drop=True)
    assert len(res) == len(qa), f"{len(qa) - len(res)} questions not answered yet: run again"

    def strip_citations(text):
        text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", str(text))
        return re.sub(r"\s+", " ", text).strip()

    res["prediction_clean"] = res["prediction"].map(strip_citations)
    res["abstained"] = res["prediction_clean"].str.contains("insufficient information", case=False)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    res["rougeL"] = [scorer.score(str(ref), pred)["rougeL"].fmeasure
                     for ref, pred in zip(res["answer"], res["prediction_clean"])]
    print(f"ROUGE-L F1 = {res['rougeL'].mean():.3f}")

    if args.no_bertscore:
        res["bertscore"] = np.nan
    else:
        from bert_score import score as bert_score

        # same two transformers-5 fixes as in the baseline notebook
        _bert_score_module = sys.modules["bert_score.score"]
        _original_get_tokenizer = sys.modules["bert_score.utils"].get_tokenizer

        def _get_tokenizer_512(*a, **kw):
            tok = _original_get_tokenizer(*a, **kw)
            tok.model_max_length = 512
            if not hasattr(tok, "build_inputs_with_special_tokens"):
                tok.build_inputs_with_special_tokens = lambda ids: [tok.cls_token_id] + list(ids) + [tok.sep_token_id]
            return tok

        _bert_score_module.get_tokenizer = _get_tokenizer_512
        _, _, f1 = bert_score(res["prediction_clean"].tolist(), res["answer"].astype(str).tolist(),
                              model_type=BERTSCORE_MODEL, batch_size=16, device=device, verbose=True)
        res["bertscore"] = f1.numpy()
        print(f"BERTScore F1 = {res['bertscore'].mean():.3f}")
    res.to_csv(out_path.with_name(out_path.stem + "_scored.csv"), index=False)

    classes = {"yes/no": "explicit", "single factual": "explicit", "multi factual": "explicit",
               "single reasoning": "implicit", "multi reasoning": "implicit", "summarization": "implicit",
               "no answer": "insufficient info"}
    res["answer_class"] = res["question_type"].map(classes)
    res["is_no_answer"] = res["question_type"] == "no answer"

    def summarize(g):
        answerable = g[~g["is_no_answer"]]
        return pd.Series({"questions": len(g), "ROUGE-L": g["rougeL"].mean(), "BERTScore": g["bertscore"].mean(),
                          "abstain rate": g["abstained"].mean(),
                          "false abstain": answerable["abstained"].mean() if len(answerable) else np.nan})

    overall = summarize(res).to_frame("overall").T
    by_type = res.groupby("question_type").apply(summarize)
    by_class = res.groupby("answer_class").apply(summarize)
    summary = pd.concat([overall, by_type, by_class], keys=["overall", "type", "class"]).round(3)
    summary["questions"] = summary["questions"].astype(int)
    summary.to_csv(RESULTS_DIR / f"rag_{args.split}_{run_name}_summary.csv")
    no_ans = res[res["is_no_answer"]]
    print(f"\nNo-answer accuracy: {no_ans['abstained'].mean():.3f} | "
          f"False abstain rate: {res.loc[~res['is_no_answer'], 'abstained'].mean():.3f}\n")
    print(summary.to_string())

    # ---- side by side with the zero-shot baseline, if its scored CSV is in results/ ----
    base_path = RESULTS_DIR / f"rag_{args.split}_bge-small_qwen2.5-1.5b_k{TOP_K}_scored.csv"
    if base_path.exists():
        base = pd.read_csv(base_path)
        base = base[base["id"].isin(res["id"])]
        print(f"\nbaseline (zero-shot, same {len(base)} questions): ROUGE-L {base['rougeL'].mean():.3f} | "
              f"BERTScore {base['bertscore'].mean():.3f}")
        print(f"fine-tuned ({args.run}):                      ROUGE-L {res['rougeL'].mean():.3f} | "
              f"BERTScore {res['bertscore'].mean():.3f}")


# ------------------------------------------------------------------ command line
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="QLoRA fine-tune on the SyllabusQA train split")
    t.add_argument("--out", default="models/qlora_r16", help="folder (inside the project) for the adapters")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16, help="LoRA rank (alpha = 2 * rank)")
    t.add_argument("--micro_bs", type=int, default=1, help="questions per forward pass (raise only if memory allows)")
    t.add_argument("--grad_accum", type=int, default=16, help="effective batch = micro_bs * grad_accum")
    t.add_argument("--max_len", type=int, default=2048, help="skip examples longer than this many tokens")
    t.add_argument("--max_train", type=int, default=None, help="use only N train questions (smoke test)")
    t.add_argument("--val_n", type=int, default=200, help="val questions used for the validation loss")
    t.add_argument("--save_every", type=int, default=25, help="optimizer steps between safety saves (0 = off)")
    t.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("eval", help="generate + score answers with a trained adapter")
    e.add_argument("--adapter", required=True, help="adapter folder, e.g. models/qlora_r16/final")
    e.add_argument("--split", default="val", choices=["val", "test"])
    e.add_argument("--run", default="qlora", help="name used in the result file names")
    e.add_argument("--n", type=int, default=None, help="only N questions (spread over the 7 types)")
    e.add_argument("--batch_size", type=int, default=8)
    e.add_argument("--no_bertscore", action="store_true", help="skip BERTScore (faster)")

    args = parser.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)
