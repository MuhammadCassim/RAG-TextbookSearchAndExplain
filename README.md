# Ask my course notes

A small RAG (retrieval-augmented generation) app that answers questions about an
850-page software development textbook and cites the pages it used. Built in plain
Python (no LangChain or LlamaIndex) with OpenAI embeddings and a local Chroma store.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your real OpenAI key in .env
```

Put the textbook at `data/textbook.pdf`.

## Run

_Not built yet._ Planned steps: run ingestion once to build `db/`, then start `app.py`.
