# Retrieval Evaluation — Recorded Results

Evaluation script: `evaluation/evaluate.py`  
Embedding model: `sentence-transformers/all-MiniLM-L6-v2`  
Question set: 15 total (12 answerable, 3 unanswerable)  
Metric: Hit Rate @3 checks whether the expected source filename appears among the top three retrieved chunks.

| Setting | Chunk size | Overlap | Answerable source hit rate @3 | Unanswerable refusals |
|---|---:|---:|---:|---:|
| A | 500 | 75 | 12/12 (100.0%) | 3/3 |
| B | 800 | 120 | 12/12 (100.0%) | 3/3 |

Both settings produced identical measured results on this 15-question set. The evaluation does not establish a higher-accuracy setting. The smaller setting may return more focused passages; the larger setting may retain more context. A larger test set is needed before choosing based on quality.

Run from the project root:

```bash
python -m evaluation.evaluate
```

The evaluation uses Sentence Transformers locally. The unanswerable-answer check may call the configured local Ollama model if retrieval returns chunks; install/start Ollama and pull the model configured in `src/llm.py` if required. Unit tests are independent of these external local services.
