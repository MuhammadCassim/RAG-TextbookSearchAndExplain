# Ask my course notes

A retrieval-augmented generation (RAG) app that answers questions about an
850-page university textbook (CSC3003S Advanced Software Development) and cites the
printed page numbers it used.

Built from scratch to learn RAG properly: every stage is measured, every design decision
is written down with its trade-offs, and the whole system costs under a cent per question.

**Stack:** Python · LangChain · OpenAI (`text-embedding-3-small`, `gpt-5.6-luna`) · Chroma · Streamlit

![The web page](docs/screenshot.jpg)

---

## Features

- **Page-cited answers.** Every answer ends with the textbook pages it came from, e.g. `p. 325 · p. 326 · p. 328`.
- **Grounded in the textbook.** The model is told to use only the retrieved excerpts, and to say so when they don't answer the question exactly.
- **Refuses off-topic questions for free.** If no chunk scores above a relevance threshold, the app lists the closest pages *without* calling the model.
- **Cost control.** Each question shows an estimated cost, and the model is only called after you click **Confirm**. A sidebar tracks the total spent this session.
- **Transparent retrieval.** The retrieved chunks and their similarity scores are shown under every answer, so you can check what it was based on.
- **Streaming answers**, example questions, and a command-line interface for each stage.

## How it works

![System diagram](planning/system_diagram.svg)

**Indexing (run once):** `src/ingestion.py`

1. **Load:** `PyPDFLoader` reads 850 pages, keeping the printed page label (`xiii`, `325`) rather than the PDF index.
2. **Clean:** maps 1,520 private-use Unicode glyphs back to real symbols (`(`, `)`, `–`, `:` …), expands the `ﬀ` ligature, and re-joins 1,212 words hyphenated across line breaks.
3. **Split:** `RecursiveCharacterTextSplitter`, 1,000 characters with 150 overlap, never crossing a page, giving 2,410 chunks.
4. **Embed and store:** `text-embedding-3-small` vectors in a local Chroma collection using cosine distance. Indexing the whole book cost about **$0.01**.

**Answering (every question):** `src/retrieval.py`, `src/generation.py`, `app.py`

1. **Retrieve** the top 5 chunks by cosine similarity.
2. **Check relevance:** if the best score is below **0.3**, return the closest pages without calling the model.
3. **Build the prompt** from `src/prompt.txt`, with each chunk labelled `[Source i | p. X]`, best first.
4. **Estimate the cost and confirm**, then call `gpt-5.6-luna` (temperature 0, max 500 tokens) and stream the answer.
5. **Cite:** the sources line is built by code from the chunks' metadata, so it always matches what the model was given.

## Results so far

| Question | Top score | Outcome |
|---|---|---|
| "What is regression testing?" | 0.588 | 3-bullet answer citing pp. 325, 326, 328, 334; 1,221 + 77 tokens, **$0.00034** |
| "Deploy Docker to Kubernetes" (software, not in the course) | 0.221 | Refused, no model call |
| "What is the capital of France?" | 0.131 | Refused, no model call |

The 0.3 threshold sits between the relevant and off-topic scores. It leans towards answering, because refusing a real exam question is the worse mistake.

## Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Chunk size and overlap | 1,000 / 150 characters | About one textbook explanation per chunk. Overlap keeps ideas that cross a boundary whole. |
| Separators | `\n`, `. `, ` `, `""` | The extracted text has no blank lines, so the default paragraph separator never matched. |
| Chunks per page | Never cross pages | Every chunk has exactly one page, so citations are exact. |
| Similarity | Cosine | Scores read as similarity (0–1) and are easy to set a threshold on. |
| Top-k | 5 | About 1,000 tokens of context: cheap, and enough for definition-style questions. |
| Model settings | Reasoning off, temperature 0, 500 tokens | Consistent, factual answers with a hard cost cap. |
| Citations | Built by code, not the model | Can't be invented or mislabelled. |

All 49 decisions are in the [decision log](planning/decision_log.md), with advantages,
disadvantages and alternatives in [tradeoffs.md](planning/tradeoffs.md).

## How to run

**Requirements:** Python 3.13 (what it was built and tested on), an OpenAI API key, and the textbook PDF.

```powershell
git clone https://github.com/MuhammadCassim/rag-textbookASD.git
cd rag-textbookASD
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env          # then put your OpenAI key in .env
```

Put the textbook at `data/CSC3003S_Advanced_Software_Development_Textbook.pdf`.
It isn't included in this repository because it's copyrighted course material.
Any text-based PDF works if you change `PDF_PATH` in `src/config.py`.

```powershell
python -m src.ingestion              # once: builds the vector store in db/ (asks before spending)
streamlit run app.py                 # opens the web page at http://localhost:8501
```

Each stage also runs on its own from the command line:

```powershell
python -m src.retrieval "What is regression testing?"    # chunks and scores only, free
python -m src.generation "What is regression testing?"   # full answer, asks y/N first
python -m src.ingestion --rebuild                         # rebuild the vector store
```

## Project structure

```
app.py                  Streamlit web page
src/
  config.py             all settings: models, prices, chunk size, top-k, threshold
  ingestion.py          load → clean → split → embed → store
  retrieval.py          top-k search with relevance scores
  generation.py         threshold check, prompt, cost estimate, model call
  prompt.txt            the prompt template
planning/               goal, decision log, trade-offs, system diagram, RAG concepts guide
tests/test_questions.txt
.streamlit/config.toml  page theme
```

## Limitations and next steps

- **No formal evaluation yet.** Next: add the expected pages for each of the 10 test questions and measure hit rate@5 and MRR.
- **Dense retrieval only.** Exact terms and acronyms ("SOLID") could be missed. Hybrid BM25 + vector search is the next experiment.
- **Near-duplicate chunks.** Overlap can return the same page twice. MMR or de-duplicating by page would fix it.
- **Deterministic chunk IDs** are generated but not yet passed to Chroma.
- **Single-turn:** no conversation memory.

## Documentation

- [Decision log](planning/decision_log.md): every decision, the options and the reason
- [Trade-offs](planning/tradeoffs.md): advantages, disadvantages and alternatives for each decision
- [RAG concepts](planning/rag_concepts.md): a study guide to every concept used here
- [System diagram](planning/system_diagram.svg)

## Licence

[MIT](LICENSE), for the code in this repository. The textbook is not included and is not covered.
