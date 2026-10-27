"""Answer a question with retrieved chunks + a small local instruct LLM (no training), with citations.

The top-k chunks are shown to the LLM as numbered sources [1]..[k]. The LLM must answer only from
them and cite numbers; we map each number back to its document and section for the citation list.

Run: python src/generate.py --doc "<syllabus or file name>" --question "What is this course about?"
"""
import argparse
import re

from chunking import load_chunks
from eval_retrieval import FINETUNED_DIR
from retrievers import BM25Retriever, DenseRetriever

DEFAULT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
NOT_FOUND = "I could not find this in the course materials."

SYSTEM_PROMPT = f"""You are a helpful teaching assistant answering students' questions about a course.
Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Write a clear, direct answer in plain language (1-5 sentences, or a short list if there are several items).
- After each fact, cite the source number in square brackets, e.g. [2].
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}\""""


class Generator:
    def __init__(self, model_name=DEFAULT_LLM, max_new_tokens=300):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto")
        self.max_new_tokens = max_new_tokens

    def __call__(self, question, sources):
        context = "\n\n".join(f"[{i}] (section: {s['section_title'] or 'n/a'})\n{s['text']}"
                              for i, s in enumerate(sources, 1))
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt").to(self.model.device)
        output = self.model.generate(inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()


class RAGPipeline:
    def __init__(self, chunks, retriever, generator, k=5):
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.retriever, self.generator, self.k = retriever, generator, k

    def answer(self, question, doc_id):
        hits = self.retriever.search(question, doc_id, self.k)
        sources = [self.by_id[cid] for cid, _ in hits]
        text = self.generator(question, sources)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(sources)})
        citations = [{"n": n, "chunk_id": sources[n - 1]["chunk_id"], "doc_id": sources[n - 1]["doc_id"],
                      "section_title": sources[n - 1]["section_title"], "text": sources[n - 1]["text"]}
                     for n in cited]
        return {"answer": text, "citations": citations, "retrieved": [s["chunk_id"] for s in sources],
                "abstained": NOT_FOUND.lower()[:30] in text.lower()}


def build_pipeline(chunks, retriever_name="finetuned", llm=DEFAULT_LLM, k=5):
    retriever = (DenseRetriever(chunks, str(FINETUNED_DIR)) if retriever_name == "finetuned"
                 else BM25Retriever(chunks))
    return RAGPipeline(chunks, retriever, Generator(llm), k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", required=True, help="doc_id, e.g. a syllabus name or own file stem")
    parser.add_argument("--question", required=True)
    parser.add_argument("--retriever", default="finetuned", choices=["finetuned", "bm25"])
    parser.add_argument("--llm", default=DEFAULT_LLM)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    result = build_pipeline(load_chunks(), args.retriever, args.llm, args.k).answer(args.question, args.doc)
    print(result["answer"], "\n\nSources:")
    for c in result["citations"]:
        print(f"  [{c['n']}] {c['doc_id']} - {c['section_title'] or 'chunk ' + c['chunk_id']}")


if __name__ == "__main__":
    main()
