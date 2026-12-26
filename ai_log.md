# AI Use Log — Assignment 2

## Entry 1 — Project structure
- Task: Plan a Python RAG project according to the assignment requirements.
- AI assistance: Suggested separate source, tests, documents and evaluation folders.
- Verification: Checked the required src/ and tests/ structure.
- My decision: Used modular Python files and a separate evaluation folder.

## Entry 2 — RAG implementation
- Task: Implement chunking, cosine similarity, retrieval, prompt building and answer generation.
- AI assistance: Suggested implementations with input validation and stable retrieval ordering.
- Verification: Ran unit tests for chunking, similarity, retrieval and answer generation.
- My decision: Kept the implementation independent of LangChain and LlamaIndex.

## Entry 3 — Test design
- Task: Create offline tests for the RAG pipeline.
- AI assistance: Suggested fake embedding and language-model objects and boundary-value tests.
- Verification: Ran the complete pytest suite.
- Actual result: 44 tests passed; total coverage was 98.96%.
- My decision: Retained offline tests so that paid APIs are not required.

## Entry 4 — Embedding and evaluation
- Task: Select a free local embedding approach and evaluate retrieval.
- AI assistance: Suggested Sentence Transformers with all-MiniLM-L6-v2.
- Verification: Ran evaluation using the local Sentence Transformers model.
- Actual result:
  - Chunk size 500, overlap 75: 12/12 answerable questions retrieved at Hit Rate @3; 3/3 unanswerable refusals.
  - Chunk size 800, overlap 120: 12/12 answerable questions retrieved at Hit Rate @3; 3/3 unanswerable refusals.
- My decision: Kept semantic evaluation separate from the deterministic hash-based demo embedder.

## Entry 5 — Mutation testing
- Task: Configure and run mutation testing with mutmut.
- AI assistance: Suggested using WSL and a compatible mutmut version.
- Verification: Ran mutmut 2.4.4 successfully in WSL.
- Actual result: 170 mutants; 103 killed, 64 survived and 3 suspicious.
- Approximate mutation score: 60.6% (103/170).
- My decision: Recorded the measured result honestly. The assignment's 80% target was not achieved.

## AI-generated tests comparison
- AI suggestions included boundary-value tests, zero-vector handling, retrieval threshold checks, stable tie ordering and fake-model tests.
- The implemented test suite was executed with pytest and achieved 44 passed tests and 98.96% coverage.
- Mutation testing identified remaining gaps, particularly zero and minimum-value boundary cases in chunking.
- This is a documented qualitative comparison, not a separate controlled experiment between two independent test suites.

## Rejected or corrected AI suggestion
- Suggestion reviewed: Treating hash-based demo embeddings as proof of semantic retrieval quality.
- Decision: Rejected.
- Reason: Hash embeddings are deterministic but do not understand semantic meaning.
- Correction: Used Sentence Transformers for the retrieval evaluation.

## Reflection
AI assistance helped with project structure, implementation ideas, test design and debugging. I verified the implementation by running pytest, coverage, retrieval evaluation and mutation testing. The measured mutation score remained below the required 80%, and this limitation is reported rather than hidden.
