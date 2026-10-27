# Glossary: Technical Words in Plain Language

Sorted A to Z. The number in brackets is the notebook where the word first matters.

| Word | Simple meaning |
|---|---|
| **Abstain** [06] | The AI refuses to answer and says "I could not find this". That's good when the answer really isn't there. |
| **Anchor / positive / negative** [04] | A training triplet: the question, a correct chunk, and a similar-looking wrong chunk. |
| **Answer span** [01] | The exact sentence(s) from the syllabus that support an answer. Given by the dataset. |
| **Baseline** [03] | A simple standard method to compare against. A fancy method must beat it to be worth it. |
| **Batch / batch size** [04] | The number of examples the model looks at in one training step (we use 32). |
| **Bigram** [03] | A pair of consecutive words, like "late work". |
| **BM25** [03] | A classic search-engine formula: word matching with smart weighting (rare words count more, repeats count less). |
| **Bootstrap test** [05] | Re-draw the test questions randomly 1,000 times to check whether a difference is real or luck. |
| **Checkpoint** [04] | A saved copy of the model during training (we save one per epoch). |
| **Chunk** [01] | A piece of a document, about 1,000 characters (about one long paragraph). The unit we search. |
| **Citation** [06] | A number like [2] showing which source chunk a fact came from. |
| **Cosine similarity** [03] | How much two vectors point the same way. 1 = same topic, 0 = unrelated. |
| **CUDA / GPU** [00] | The graphics card and its software. It does the math of neural networks very fast. |
| **Dense retriever / bi-encoder** [04] | Search by meaning: turn question and chunks into vectors with a neural network, return the closest. |
| **Embedding** [04] | The vector (384 numbers) a neural network gives to a text. Similar meaning gives nearby vectors. |
| **Epoch** [04] | One full pass over all the training data. |
| **Fine-tuning** [04] | Extra training of an already-trained model on our specific task. |
| **Fuzzy matching** [02] | Comparing texts while allowing small differences; gives a similarity score from 0 to 100. |
| **Generator** [06] | The part that writes the answer, here an LLM. |
| **Hallucination** [06] | When an AI invents facts that aren't in its sources. |
| **Hard negative** [04] | A wrong chunk that looks very similar to the right one. It teaches the model fine differences. |
| **Hit@k** [03] | 1 if at least one correct chunk is in the top k results, else 0. |
| **Hybrid / RRF** [04] | Combining two retrievers by adding 1/(60 + rank) from each. |
| **IDF** [03] | Inverse document frequency: rare words get high weight, common words low. |
| **Kernel** [00] | The Python engine that runs notebook cells. Use **Python (course-rag)**. |
| **Learning rate** [04] | How big each training adjustment is. Too big ruins the model; too small learns slowly. |
| **LLM** [06] | Large Language Model: an AI that reads and writes text (we use Qwen 2.5, 1.5B parameters). |
| **Loss** [04] | A number for "how wrong the model is" during training. Training makes it smaller. |
| **MAP** [03] | Mean Average Precision: rewards putting **all** correct chunks near the top. |
| **MRR@10** [03] | Mean Reciprocal Rank: 1 / position of the first correct result (1st gives 1, 2nd gives 0.5, ...). |
| **MultipleNegativesRankingLoss** [04] | A training loss like a multiple-choice quiz: pick the right chunk among all chunks in the batch. |
| **Out-of-domain** [07] | Data from a different source than the training data (e.g. AUPP vs. US syllabi). |
| **Overfitting** [04] | Memorising the training data instead of learning general rules, so the model is worse on new data. |
| **Overlap** [01] | The shared ~200 characters between consecutive chunks, so no sentence is lost at a border. |
| **p-value** [05] | The chance a difference is just luck. Below 0.05 is called "significant". |
| **Parameters** [04, 06] | The numbers inside a neural network that training adjusts (33 million for BGE-small). |
| **Precision@k** [03] | The share of the top k results that are correct. |
| **Preprocessing** [03] | Cleaning text before matching: lowercase, remove stopwords, stem. |
| **Prompt** [06] | The text (rules + sources + question) we send to the LLM. |
| **Qrels / relevance labels** [02] | The answer key: which chunks are correct for each question. |
| **RAG** | Retrieval-Augmented Generation: first find relevant text, then let an AI write an answer from it. |
| **Recall@k** [03] | The share of all correct chunks found in the top k. |
| **Retriever** [03] | The search part: ranks chunks for a question. |
| **ROUGE-L** [06] | Word-overlap score between a generated and a reference answer (0 to 1). |
| **Silver labels** [02] | Labels made automatically (vs. "gold" labels made by humans). |
| **Stemming** [03] | Cutting words to a root: "assignments" becomes "assign". |
| **Stopwords** [03] | Very common words ("the", "is", "and") removed because they carry little meaning. |
| **TF-IDF** [03] | Term frequency x inverse document frequency: a word's importance in a chunk. |
| **Token / tokenize** [03] | A word (or word piece) / splitting text into them. |
| **Train / val / test** | Homework / practice exam / final exam. Learn on train, decide on val, report test once. |
| **Triplet** [04] | One training example: (question, correct chunk, wrong chunk). |
| **Vector** [03] | A list of numbers representing a text. |
| **Zero-shot** [04] | Using a model as downloaded, without training it on our data. |
