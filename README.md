# Ask my course notes

A small RAG (retrieval-augmented generation) app that answers questions about an
850-page software development textbook and cites the pages it used. Built in Python
with LangChain, OpenAI embeddings and a local Chroma store.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then put your real OpenAI key in .env
```

Put the textbook at `data/textbook.pdf`.

## Run

```powershell
python -m src.ingestion        # once: builds db/ (asks y/N before spending)
streamlit run app.py           # opens the web page in your browser
```

Command-line alternatives: `python -m src.retrieval "question"` (chunks and scores only)
and `python -m src.generation "question"` (full answer).
