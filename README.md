# Assignment 2 — Document Question Answering with RAG

This repository is an educational implementation of a small RAG pipeline. The core functions are implemented directly in `src/rag.py`; no RAG framework (LangChain/LlamaIndex) is used.

## 1. Requirements

- Python 3.10+ (a tested compatible Python version is recommended; use Python 3.12 if available)
- Git
- WSL2 + Ubuntu on Windows for mutmut
- Ollama for local generated answers (optional for unit tests)

## 2. Windows setup (VS Code terminal / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Python 3.12 is not installed, install it from https://www.python.org/downloads/ and reopen VS Code. The automated tests use fake embeddings and fake LLMs and do not call external services.

## 3. Run automated tests

```powershell
python -m pytest
python -m pytest --cov=src --cov-report=term-missing
```

The target is at least 80% line coverage. Review the actual report; do not claim a target was reached unless the command confirms it.

## 4. Run the demo without downloading a model

```powershell
python -m src.main "What is software testing?" --demo
```

Demo mode uses a deterministic hash embedder and a clearly labelled demo responder. It is for checking the pipeline only, not a semantic-quality evaluation.

## 5. Run with local AI models

Install Ollama from https://ollama.com/download, then run:

```powershell
ollama pull llama3.2
```

Install the optional embedding dependency (already listed in requirements):

```powershell
pip install sentence-transformers
```

First run downloads `sentence-transformers/all-MiniLM-L6-v2`; after download, embeddings run locally. Then:

```powershell
python -m src.main "What is mutation testing?"
```

No API key is required.

## 6. Retrieval evaluation

```powershell
python -m evaluation.evaluate
```

This compares chunk size/overlap settings 500/75 and 800/120, measures Hit Rate@3 for the 12 answerable questions, and checks refusal on the 3 unanswerable questions. It uses Ollama for the refusal check when retrieval returns context; ensure Ollama is running. Record the actual output in `report.pdf`.

## 7. Mutation testing on WSL Ubuntu

The assignment requires mutmut in Linux/WSL. From Ubuntu, access the Windows project under `/mnt/c/Users/<WINDOWS_USER>/...`, or clone your Git repository into Ubuntu. Create a Linux virtual environment and install dependencies:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
cd /mnt/c/Users/<WINDOWS_USER>/path/to/RAG_Assignment_2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest --cov=src
mutmut run
mutmut results
mutmut browse
```

Mutmut versions may differ in command names/output. Save the baseline output and commit the baseline tests before improving survivors. Aim for mutation score >=80%. Explain any equivalent mutants; never label a mutant equivalent without justification.

## 8. Git

```powershell
git init
git add .
git commit -m "Initial RAG implementation and baseline tests"
```

Create an empty GitHub repository, then follow GitHub's instructions to add the remote and push.

## 9. Submission checklist

- [ ] `src/` and `tests/`
- [ ] 10 or more non-personal source documents
- [ ] 15 evaluation questions (12 answerable, 3 unanswerable)
- [ ] evaluation script and measured results
- [ ] README.md
- [ ] report.pdf (maximum 4 pages, replace every placeholder with measured results)
- [ ] ai_log.md (at least 5 honest entries)
- [ ] baseline commit and final mutation score >=80%
- [ ] ZIP archive and GitHub repository link

**Academic integrity:** Review, run, understand, and modify this project yourself. Keep the AI log truthful. Do not submit placeholder report values as results.


## 10. Recorded final results

The final uploaded project was rechecked during packaging with `python -m pytest -q`:
- 44 tests passed.
- Previously measured total line coverage: 98.96%.
- Retrieval evaluation: see `evaluation/results.md`.
- Mutation testing (WSL, mutmut 2.4.4): 170 total, 103 killed, 64 survived, 3 suspicious; approximate raw score 60.6%.

The mutation score is below the assignment target of 80%. This is disclosed in `report.pdf`; do not describe the target as achieved. Five surviving chunking mutants were inspected and follow-up tests are documented in the report. One reported size-zero mutant appears to overlap with an existing parameterized invalid-size test, so its survivor status should be rechecked by rerunning mutmut after confirming the mutation cache and test-selection configuration.

## 11. Submission status

The ZIP contains the source code, tests, documents, evaluation set/script, README, AI-use log and completed report. A GitHub repository URL and evidence of a baseline Git commit were not included in the uploaded archive. Add the actual repository URL to the submission portal if required; do not invent one.
