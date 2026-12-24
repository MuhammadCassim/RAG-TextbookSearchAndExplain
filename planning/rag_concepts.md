# RAG concepts: a study guide

Every concept behind this project, explained from the ground up. Each section has:

- **The idea:** what it is and why it exists.
- **How it works:** the mechanics, in enough depth to explain them to someone else.
- **The options:** the main alternatives and when each is better.
- **In this project:** what we did, with real numbers from this textbook and database.

A self-test with answers is at the end. Try to answer before opening each one.

---

## Contents

1. [The big picture: what RAG is and why it exists](#1-the-big-picture)
2. [Tokens](#2-tokens)
3. [Loading documents](#3-loading-documents)
4. [Cleaning text](#4-cleaning-text)
5. [Chunking](#5-chunking)
6. [Embeddings](#6-embeddings)
7. [Similarity measures](#7-similarity-measures)
8. [Vector stores and indexing](#8-vector-stores-and-indexing)
9. [Retrieval](#9-retrieval)
10. [Advanced retrieval techniques](#10-advanced-retrieval-techniques)
11. [Augmentation: building the prompt](#11-augmentation-building-the-prompt)
12. [Generation: the language model](#12-generation-the-language-model)
13. [Citations and grounding](#13-citations-and-grounding)
14. [Evaluation](#14-evaluation)
15. [Failure modes and debugging](#15-failure-modes-and-debugging)
16. [Beyond basic RAG](#16-beyond-basic-rag)
17. [Glossary](#17-glossary)
18. [Self-test](#18-self-test)

---

## 1. The big picture

### The idea

A large language model (LLM), such as GPT, learns from a huge amount of text during **training**. After training, its knowledge is frozen inside its **weights** (the billions of numbers that make up the model). That gives it four problems:

| Problem | What it means | Example in this project |
|---|---|---|
| **Knowledge cutoff** | It knows nothing written after training. | |
| **No private data** | It has never seen your documents. | It has never read *your* CSC3003S textbook or the lecturer's wording. |
| **Hallucination** | When it doesn't know, it often produces fluent, confident, wrong text. | It might invent a "fourth tenet" that isn't in your course. |
| **No sources** | It can't tell you where a fact came from. | You can't check its answer against a page. |

**Retrieval-Augmented Generation (RAG)** fixes these by giving the model the relevant text *at the moment you ask*:

- **Retrieval:** find the passages in your documents most relevant to the question.
- **Augmented:** paste those passages into the prompt, next to the question.
- **Generation:** the LLM writes the answer, told to use only those passages.

An analogy: a closed-book exam is the model on its own. RAG turns it into an open-book exam, where someone has already found the right five pages for you.

### The two phases

RAG always has two separate phases.

**Phase 1: indexing (offline, done once).** In this project it's `src/ingestion.py`.

```
PDF → load pages → clean → split into chunks → embed each chunk → store vectors in Chroma
```

**Phase 2: querying (online, on every question).** In this project it's `src/retrieval.py` and `src/generation.py`.

```
question → embed question → find nearest chunks → build prompt → LLM → answer + pages
```

The indexing phase is slow and costs money once (embedding the whole book). The query phase must be fast and cheap, because it runs on every question.

### RAG vs the alternatives

| Approach | How it works | Good for | Bad for |
|---|---|---|---|
| **Plain LLM** | Just ask the model. | General knowledge. | Private or recent facts, citations. |
| **Long context** | Paste the whole document into the prompt. | Small documents that fit. | 850 pages is about 460k tokens. It costs about $0.09 per question with gpt-5.6-luna (vs about $0.0004 with RAG), may exceed the context window, and models pay less attention to the middle of very long inputs. |
| **Fine-tuning** | Train the model further on your text. | Teaching a *style* or *format*. | Teaching *facts*: it is expensive, still hallucinates, gives no citations, and must be redone when the text changes. |
| **RAG** | Retrieve the relevant parts, then generate. | Facts from a fixed set of documents, with sources. | Questions that need the *whole* book at once ("summarise every chapter"), or when retrieval misses the right passage. |

The key insight: **RAG separates knowledge from reasoning.** The documents hold the knowledge; the LLM does the reading and writing. To update the knowledge, you re-index; you don't retrain.

---

## 2. Tokens

### The idea

LLMs and embedding models don't read characters or words. They read **tokens**: common chunks of text from a fixed vocabulary (about 100k–200k entries).

### How it works

A **tokenizer** splits text into the longest pieces it knows. Common words are one token, and rare words are split into several:

```
"regression testing"  →  ["regression", " testing"]           2 tokens
"refactoring"         →  ["ref", "actor", "ing"]              3 tokens (roughly)
```

Rules of thumb for English: **1 token ≈ 4 characters ≈ ¾ of a word.**

### Why tokens matter

- **Cost:** every API is priced per token (input and output priced separately).
- **Limits:** each model has a maximum number of tokens it can read (the **context window**) and an output limit (`max_tokens`).
- **Embedding limits:** an embedding model also has a maximum input. For `text-embedding-3-small` it's 8,191 tokens.

### In this project

- `confirm_cost` in both `ingestion.py` and `generation.py` estimates tokens as `characters ÷ 4`. That's an estimate. The exact count would need a tokenizer library (`tiktoken`), which is an extra dependency.
- `CHUNK_SIZE = 1000` is measured in **characters**, not tokens (so about 250 tokens).
- In the real regression-testing answer, the model reported **1,221 input + 77 output tokens**, which cost $0.00034.

---

## 3. Loading documents

### The idea

Before anything else, you need plain text plus **metadata** (facts about where the text came from). Garbage in, garbage out: every later stage depends on how good this text is.

### How PDF text extraction works

A PDF is not a text document. It's a set of drawing instructions: "draw glyph #57 at position (x, y) in font F". A PDF library like `pypdf` turns those back into text by:

1. Mapping each glyph to a character using the font's mapping table (if the PDF has one).
2. Ordering the characters by position.
3. Guessing where spaces and line breaks go, from the gaps between glyphs.

Every step can go wrong:

| Problem | Cause | Seen in your textbook? |
|---|---|---|
| **Missing spaces** ("thesystem") | The gap between words was too small to be counted as a space. | Yes: on 552 pages, about 0.7% of words. |
| **Wrong symbols** | A font maps glyphs to "private use" Unicode codes with no meaning. | Yes: `\uee55` was really `–`, `\uee4e` was `(`, and so on. |
| **Ligatures** | "ff", "fi", "fl" drawn as a single glyph. | Yes: `\ufb00` ("ﬀ") instead of "ff". |
| **Hyphenation** | Words split across lines: "regres-\nsion". | Yes: 1,212 words. |
| **No paragraph breaks** | The PDF only stores positions, so blank lines are lost. | Yes: no `\n\n` anywhere. |
| **Tables and columns** | Text is read in the wrong order. | Some. |
| **Images and scans** | No text at all. You'd need **OCR** (optical character recognition). | Not needed here. |

### Loader options

| Loader | Notes |
|---|---|
| **`PyPDFLoader`** (pypdf) | Pure Python, simple, one Document per page. Basic layout handling. |
| **PyMuPDF** (`fitz`) | Faster and usually better text order. More detail available (fonts, positions). |
| **pdfplumber** | Good at tables. |
| **Unstructured / Docling / Marker** | Layout-aware: detect headings, tables and lists, and output Markdown. Heavier to install. |
| **OCR (Tesseract, cloud OCR)** | For scanned pages only. |

### Metadata

Metadata is data *about* each piece of text: which page, which file, which chapter. It's what makes **citations** possible. `PyPDFLoader` gives every page `page` (0-based index), `page_label` (the number printed on the page), `source`, `total_pages` and some PDF properties.

**`page` vs `page_label`:** your PDF has 13 front-matter pages numbered `i`–`xiii`, so PDF page index 23 isn't printed page 23. A student looks up the *printed* number, so we kept `page_label` (and all 850 labels are unique).

### In this project

`load_documents()` → 850 Documents, about 1.83M characters. `prepare_chunks()` keeps only `page_label` as metadata, because the rest was the same on every chunk or not needed.

---

## 4. Cleaning text

### The idea

Fix extraction errors *before* chunking and embedding, because:
- The embedding model sees "ﬀ" or `\uee4e` as strange, rare tokens. That slightly blurs the chunk's meaning.
- Keyword-style matching ("refactoring") fails if the text says "refac-\ntoring".
- The LLM may quote broken text back to the student.

### How the project's cleaning works

**1. Symbol map (`PDF_SYMBOL_FIXES`):** a dictionary from wrong character to right character, applied with `str.replace`. Each entry was found by looking at the extracted text next to the real page. For example, `\uee4e` always appeared where the printed page had `(`. A private-use code has no standard meaning, so the only way to decode it is to compare with what the page shows.

**2. De-hyphenation:** the regular expression `(\w)-\n(\w)` → `\1\2`. In plain words: "a letter, a hyphen, a line break, a letter" becomes "the two letters joined". So `regres-\nsion` → `regression`.

Risk: a real hyphenated word that happens to break at the line end (`object-\noriented`) becomes `objectoriented`. That's rare and minor, so we accepted it.

**3. Left alone: stuck-together words.** Fixing "thesystem" needs a dictionary-based word splitter, which is an extra dependency and can wrongly split real words. At 0.7% of words, embeddings still work well, because one stuck pair barely moves a 1,000-character chunk's meaning.

### General cleaning options

- Unicode normalisation (`unicodedata.normalize("NFKC", text)`), which turns ligatures and other compatibility characters into plain ones.
- Removing repeated headers and footers (page numbers, chapter titles on every page). They add noise to every chunk.
- Collapsing extra whitespace.
- Removing boilerplate (table of contents, index pages). These pages match many questions but answer none.

---

## 5. Chunking

This is one of the most important design choices in RAG.

### The idea: why chunk at all?

Why not embed each page, or the whole book, as one unit?

1. **An embedding is one point for the whole text.** Embed a page that covers three topics and you get a vector *between* those three meanings. It matches none of them strongly. Smaller chunks give sharper, single-topic vectors.
2. **The prompt has a budget.** You can only paste a limited amount of text into each question, for cost and attention reasons. Small chunks mean you send only the relevant part.
3. **Precision of citations.** A small chunk points to one page and one passage.
4. **Model input limits.** The embedding model can't read more than 8,191 tokens anyway.

But chunks can't be *too* small either.

### The chunk size trade-off

| Too small (e.g. 200 chars) | Too large (e.g. 4,000 chars) |
|---|---|
| A chunk is a sentence fragment with no context: "It is run after every change." What is "it"? | The vector mixes several topics, so retrieval is less precise. |
| The answer is spread over many chunks, so you need a bigger top-k. | Each retrieved chunk costs more tokens in the prompt. |
| More chunks means more vectors to store and search. | Fewer chunks fit in the prompt, so fewer distinct places are covered. |
| Precise matches. | More context around each match. |

There's no universally right size. Common starting points are 500–1,500 characters (about 128–512 tokens). The right size depends on how the text is written. Textbook explanations run for a paragraph or two, so about 1,000 characters fits a "one idea" unit.

### Overlap

**Overlap** repeats the end of one chunk at the start of the next:

```
chunk 1:  [.............................AAAA]
chunk 2:                               [AAAA.............................BBBB]
chunk 3:                                                                [BBBB.......]
```

Why: a sentence or idea that falls across the boundary appears whole in at least one chunk. Without overlap, "Regression testing is" could end chunk 1, and "re-running tests after a change" could start chunk 2. Neither chunk alone would then match the question well.

Cost: overlap makes duplicated text, so more chunks, more storage and slightly more embedding cost. A typical overlap is 10–20% of the chunk size.

### Chunking strategies

**1. Fixed-size (character or token) splitting.** Cut every N characters. Simple and predictable, but it cuts mid-word and mid-sentence.

**2. Recursive character splitting (used in this project).** You give it a *priority list* of separators. It tries to split on the "biggest" boundary first, and only falls back to smaller ones when a piece is still too long. The algorithm:

```
split(text, separators):
    sep = first separator in the list that appears in text
    pieces = text split on sep
    for each piece:
        if piece is longer than chunk_size:
            split it again with the REMAINING separators (recursion)
    merge neighbouring small pieces back together, greedily,
        until adding the next piece would pass chunk_size
    when starting a new chunk, carry over the last pieces of the
        previous chunk, up to chunk_overlap characters
```

So it keeps paragraphs together if they fit. If not, it keeps lines together, then sentences, then words, and only as a last resort cuts characters.

**3. Sentence-based splitting.** Split into sentences (with a library like NLTK or spaCy), then group sentences up to a size. It never cuts a sentence.

**4. Structure-aware splitting.** Use the document's own structure: Markdown headings, HTML tags, code functions, or PDF chapter and section headings. Each chunk is a section or part of one, and the heading can be stored as metadata ("Chapter 12 > Regression testing"). This is often the best quality, but it needs a format that keeps its structure. Your PDF text lost its headings and paragraph breaks.

**5. Semantic chunking.** Embed every sentence. Where the meaning changes sharply between neighbouring sentences (a big drop in similarity), start a new chunk. Chunks follow topic changes rather than character counts. But it costs an embedding for every sentence during indexing, and is less predictable.

**6. Page-level chunking.** One chunk per page. Simple citations, but pages are arbitrary cuts: a topic can start halfway down a page.

**7. Small-to-big (parent document) retrieval.** Embed *small* chunks (precise matching), but when one matches, send its *larger parent* (the whole section or page) to the LLM. This gets precise retrieval and rich context. A related variant is the **sentence window**: match one sentence, return the sentences around it.

**8. Contextual chunk headers / contextual retrieval.** Prepend a short description to each chunk before embedding, like "From Chapter 12, Testing: ...". That could be the document title and section heading, or an LLM-written one-line summary of where the chunk sits. It fixes chunks that make no sense on their own ("It is run after every change").

### In this project

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,          # characters, ~250 tokens
    chunk_overlap=150,        # 15%
    separators=["\n", ". ", " ", ""],
)
```

- **Why these separators?** The default list starts with `"\n\n"` (paragraph). Your extracted text has **no `\n\n` at all**, so that level would do nothing. The custom list tries line breaks, then sentence ends (`". "`), then spaces, then characters.
- **Chunks never cross pages.** The splitter runs on each page's Document separately, so every chunk has exactly one `page_label`. That keeps citations exact. The cost: a page's last chunk is often short (whatever was left over), and an idea that continues onto the next page is cut.
- **Real numbers from your database:** 2,410 chunks. Average length 822 characters, median 936, shortest 67, longest 1,000. 141 chunks are under 300 characters, and those are mostly page-end leftovers.

---

## 6. Embeddings

### The idea

An **embedding** turns text into a list of numbers (a **vector**) so that **texts with similar meaning get similar vectors**. Once meaning is geometry, "find relevant text" becomes "find nearby points".

```
"What is regression testing?"         → [0.012, -0.044, 0.031, ..., 0.007]   (1,536 numbers)
"Regression tests are re-run after…"  → [0.010, -0.041, 0.029, ..., 0.005]   close by
"The capital of France is Paris."     → [-0.032, 0.018, -0.011, ..., 0.040]  far away
```

### Building intuition: dimensions

Imagine only 2 dimensions: one axis for "about testing" and one for "about people/teams". Each text is a dot on that map. "Unit tests" sits high on testing. "Scrum roles" sits high on teams. "Pair programming" sits somewhere in between.

A real embedding has 1,536 dimensions. No single dimension has a clean human meaning like "testing". Meaning is spread across all of them. But the principle is the same: **closeness = similar meaning.**

### How embedding models are trained

An embedding model is a neural network (a transformer, like an LLM, but trained for a different job). A common training method is **contrastive learning**:

1. Collect huge numbers of pairs that belong together: a question and its answer, a title and its article, two paraphrases.
2. Train the network so each pair's vectors move **closer**, and unrelated texts' vectors move **apart**.

After billions of examples, the model has learned that "regression testing" and "re-running tests after changes" mean similar things, even with no words in common. That's the big advantage over keyword search.

### Dense vs sparse

| | Dense embeddings | Sparse vectors (keyword) |
|---|---|---|
| Example | OpenAI `text-embedding-3-small` | **TF-IDF**, **BM25** |
| Shape | ~1,500 numbers, almost all non-zero | One slot per vocabulary word (100k+), almost all zero |
| Matches | **Meaning**: "car" ≈ "automobile" | **Exact words**: "car" ≠ "automobile" |
| Strength | Paraphrases, synonyms, questions in different wording | Rare names, codes, acronyms, exact terms ("SOLID", "MCAS") |

**BM25** in one line: a document scores high if it contains the query's words, especially *rare* words (a rare word is more informative than "the"), with diminishing returns for repeating a word, adjusted for document length.

### Properties and limits of embeddings

- **Same model for both sides.** Questions and chunks *must* be embedded by the same model. Vectors from different models live in different "spaces" and can't be compared. If you change `EMBEDDING_MODEL`, you must rebuild the whole database.
- **Question vs passage asymmetry.** A question ("What is X?") and its answer ("X is a technique that…") are worded differently. Good modern models are trained on question–answer pairs to handle this. Some models need a prefix like `query:` / `passage:`. OpenAI's don't.
- **Weak spots:** exact numbers, codes and rare names; negation ("not secure" can sit near "secure"); very short queries; domain jargon the model rarely saw in training.
- **Fixed size:** every text, 5 words or 1,000 characters, becomes the same 1,536 numbers. Longer texts get "averaged" meaning, which is why chunk size matters.
- **Normalised:** OpenAI embeddings have length 1. That makes cosine similarity and dot product give the same ranking (see next section).

### Choosing an embedding model

| Factor | Notes |
|---|---|
| Quality | Benchmarks like **MTEB** rank models on retrieval tasks. |
| Dimensions | More dimensions can hold more detail but need more storage and slower search. `text-embedding-3-*` lets you shorten vectors (the `dimensions` parameter). |
| Cost | API price per token, or free if run locally. |
| Local vs API | Local models (e.g. `sentence-transformers` such as `all-MiniLM-L6-v2`, BGE, E5, Nomic) cost nothing per call and keep data private, but need a download and CPU/GPU. |
| Language | Multilingual models if documents or questions mix languages. |

### In this project

- `text-embedding-3-small`: 1,536 dimensions, $0.02 per 1M tokens.
- **Indexing cost:** 2,410 chunks × 822 characters ≈ 1.98M characters (more than the book's 1.83M because of overlap) ≈ 495k tokens ≈ **$0.01** to embed the whole textbook.
- **Per question:** embedding a 10-word question costs a tiny fraction of a cent.
- `OpenAIEmbeddings` (LangChain) is used in **both** ingestion and retrieval, with the same `config.EMBEDDING_MODEL`. That's the "same model for both sides" rule.

---

## 7. Similarity measures

### The idea

Once texts are vectors, you need a number for "how close are these two vectors?"

### The three common measures

Take vectors **a** and **b**.

**1. Dot product:** `a · b = a₁b₁ + a₂b₂ + … + aₙbₙ`. It's large when the vectors point the same way *and* are long.

**2. Cosine similarity:** the dot product divided by both lengths:

```
cos(θ) = (a · b) / (|a| × |b|)
```

It measures only the **angle** between the vectors, ignoring length:
- `1` means the same direction (same meaning)
- `0` means at right angles (unrelated)
- `-1` means opposite (rare in practice for text embeddings)

**3. Euclidean (L2) distance:** the straight-line distance `√((a₁−b₁)² + … + (aₙ−bₙ)²)`. Smaller means closer.

**Key fact:** when vectors are **normalised** (length 1, as OpenAI's are), all three give the **same ranking**. Cosine = dot product, and L2 distance² = 2 − 2×cosine. The choice mostly affects how the *score number* reads.

### Similarity vs distance

A vector database often stores a **distance** (smaller = closer) rather than a similarity (bigger = closer). Chroma's cosine distance is:

```
cosine distance = 1 − cosine similarity
```

### In this project

- The collection was created with `collection_metadata={"hnsw:space": "cosine"}`. Chroma's default is L2, whose raw numbers are harder to read.
- LangChain's `similarity_search_with_relevance_scores` converts Chroma's cosine distance back with `relevance = 1 − distance`. (Checked in `langchain_chroma/vectorstores.py`, `_cosine_relevance_score_fn`.) **So your relevance scores are just the cosine similarity.**
- Real scores:
  - "What is regression testing?" → 0.588 (p. 325)
  - "Deploy Docker to Kubernetes" → 0.221
  - "Capital of France" → 0.131
- Why is the best match only 0.588, not near 1? A short question and a 900-character passage are worded very differently, so even a perfect answer isn't a "paraphrase" of the question. With these models, about 0.4–0.6 is typical for a good match. Unrelated text still scores about 0.1–0.2, never 0. **Scores are relative signals, not percentages.**

---

## 8. Vector stores and indexing

### The idea

A **vector store** (vector database) stores, for each chunk:

| Field | Example |
|---|---|
| **ID** | `p325-c1` |
| **Vector** | the 1,536 numbers |
| **Document** | the chunk's text |
| **Metadata** | `{"page_label": "325"}` |

Its main job is **nearest-neighbour search**: given a query vector, return the k stored vectors closest to it, fast.

### Exact vs approximate search

**Exact (brute force / flat):** compare the query with *every* stored vector. For 2,410 vectors × 1,536 numbers that's about 3.7M multiplications, which takes milliseconds and is fine. For 100 million vectors it's far too slow.

**Approximate nearest neighbour (ANN):** use an index that finds *almost always* the true nearest neighbours, much faster. You trade a tiny bit of accuracy (**recall**) for speed.

### HNSW (what Chroma uses)

**Hierarchical Navigable Small World** is a graph-based ANN index.

- Every vector is a **node**, linked to some of its nearest neighbours.
- There are several **layers**. The top layer has few nodes with long-distance links (like motorways). Lower layers have more nodes and shorter links (like local streets). The bottom layer has every node.
- **Search:** start at the top layer and greedily hop to whichever neighbour is closest to the query. When you can't get closer, drop down a layer and repeat. At the bottom you're in the right neighbourhood, and you check the nearby nodes.

It's like finding a house by taking the motorway to the right city, then main roads, then side streets. Search time grows roughly with the *logarithm* of the number of vectors, not linearly.

Other index types: **IVF** (cluster the vectors, only search the nearest clusters), **PQ** (compress vectors to save memory), and flat (exact).

### Vector store options

| Store | Type |
|---|---|
| **Chroma** (this project) | Embedded/local, simple, persists to a folder. |
| FAISS | A library (not a database): very fast indexes, you manage saving yourself. |
| pgvector | A vector extension for PostgreSQL. Good if you already use Postgres. |
| Pinecone, Weaviate, Qdrant, Milvus | Server or cloud databases for large scale, filtering, many users. |
| In-memory list + NumPy | Fine for a few thousand chunks, and the best way to *learn* what a vector store does. |

### IDs and idempotency

A process is **idempotent** if running it twice gives the same result as running it once. Ingestion should be: re-running it must not store every chunk twice.

Two protections:
1. **Deterministic IDs.** If each chunk's ID comes from its content or position (`p325-c1`), adding it again **overwrites** instead of duplicating.
2. **Skip or rebuild.** Check whether the collection already has chunks, and only rebuild on request.

### In this project

- `Chroma.from_documents(..., persist_directory="db", collection_metadata={"hnsw:space": "cosine"})` builds the store. Chroma calls `OpenAIEmbeddings` in batches to embed every chunk.
- `main()` skips if the count is above 0, unless you pass `--rebuild`. On a rebuild it deletes the old collection only *after* you confirm the cost.
- **Chunk IDs:** `prepare_chunks()` makes IDs like `p325-c1`, and `create_vector_store()` passes them to `Chroma.from_documents` with `ids=ids`. This was a bug at first: without `ids=ids`, Chroma stored random UUIDs (like `d52bebe8-…`). After the fix and a rebuild, all 2,410 chunks have their page-based IDs, so you can look one up directly (`collection.get(ids=["p325-c0"])`).

---

## 9. Retrieval

### The idea

**Retrieval** finds the chunks most likely to contain the answer. It's the step that decides answer quality most. **If the right chunk isn't retrieved, the LLM can't answer correctly**, however good it is.

### How it works (dense retrieval)

1. Embed the question with the same model used for the chunks.
2. Ask the vector store for the **top-k** nearest chunk vectors.
3. Return each chunk with its score, best first.

```python
results = db.similarity_search_with_relevance_scores(question, k=5)
# [(Document(page_content="...", metadata={"page_label": "325"}), 0.588), ...]
```

### Top-k

**k** is how many chunks you take.

| Small k (1–3) | Large k (10–20) |
|---|---|
| Cheap prompt, focused. | Higher chance the right chunk is included (better **recall**). |
| Misses answers spread over several places. | More noise: irrelevant chunks can confuse the model. Costs more tokens. |

k=5 × about 820 characters ≈ 4,100 characters ≈ 1,000 tokens of context. That's small and cheap.

### Relevance threshold

Top-k *always* returns k results, even for "What is the capital of France?". A **threshold** says: if even the best score is below X, there's probably no relevant text, so don't pretend.

Choosing it means balancing two mistakes:
- **Too high:** refuses real questions that are just worded differently from the book (false refusal).
- **Too low:** sends unrelated chunks to the model, which may then stretch them into a wrong answer.

Choose it from data: run questions that *should* match and ones that *shouldn't*, look at the top scores, and pick a value between the groups.

### In this project

- `TOP_K = 5`, `RELEVANCE_THRESHOLD = 0.3`.
- Your data:
  - real question: **0.588**
  - off-topic but software-related (Docker/Kubernetes): **0.221**
  - unrelated (France): **0.131**
  - 0.3 sits between them, nearer the off-topic side, because refusing a real question was judged the worse mistake.
- The threshold check is in `generation.py`, *before* the model call. A weak match never costs a model call.
- `python -m src.retrieval "question"` is your **debugging tool**: it shows exactly which pages and scores came back, so you can tell a retrieval problem from a generation problem.

---

## 10. Advanced retrieval techniques

This project uses plain dense top-k. These are the standard upgrades, roughly in order of how often they're used.

### Hybrid search

Run **both** dense (embedding) search and sparse (BM25 keyword) search, then combine the results. Dense catches paraphrases; BM25 catches exact terms. A question like "What does the D in SOLID stand for?" benefits from BM25 matching "SOLID" exactly.

**Reciprocal Rank Fusion (RRF)** is the usual way to combine two ranked lists. Each chunk scores `Σ 1 / (60 + rank)` over the lists it appears in. It uses ranks rather than raw scores, because dense and BM25 scores are on different scales.

### Re-ranking

Retrieve many candidates cheaply (say 20–50), then score each one with a more accurate but slower model, and keep the best 5.

- A **bi-encoder** (the embedding model) embeds question and chunk *separately* and compares the vectors. It's fast, because chunk vectors are computed once in advance.
- A **cross-encoder** (re-ranker) reads the question and chunk *together* in one pass, so it can see exactly how they relate. It's much more accurate but must run once per (question, chunk) pair, so it's only practical on a short list.

Examples: Cohere Rerank, BGE-reranker, or using an LLM as the judge.

### MMR (Maximal Marginal Relevance)

Top-k can return 5 near-identical chunks (for example, overlapping chunks from the same page). MMR picks chunks that are relevant **and** different from those already picked:

```
next = argmax [ λ × similarity(chunk, question) − (1−λ) × max similarity(chunk, already picked) ]
```

You can see the problem in your data: the regression results included **page 326 twice**.

### Metadata filtering

Restrict the search by metadata *before* comparing vectors. For example: "only chapters 10–12" or "only pages 300–400". It needs useful metadata (chapter, section) stored at indexing time.

### Query transformation

The user's question is often not the best search query.
- **Query rewriting:** an LLM rewrites a vague question into a clearer search query.
- **Multi-query:** an LLM generates 3–5 different phrasings. Retrieve for each and merge the results.
- **HyDE (Hypothetical Document Embeddings):** an LLM writes a *fake answer*, and you embed *that*. A fake answer is worded like the textbook, so it lands nearer the real passage than the question does.
- **Decomposition:** split "Compare X and Y" into "What is X?" and "What is Y?", retrieve for each, then combine.

Each of these adds an LLM call (cost and latency) before retrieval.

### Small-to-big / parent document

Covered in [Chunking](#5-chunking): match on small chunks, return bigger context.

---

## 11. Augmentation: building the prompt

### The idea

**Augmentation** means putting the retrieved chunks into the prompt, with instructions that make the model use them properly.

### Parts of a good RAG prompt

1. **Role and audience:** "You are helping a student revise for their exam."
2. **Grounding instruction:** "Answer using only the excerpts below. Do not use outside knowledge." This is the main defence against hallucination.
3. **What to do when the answer is missing:** an explicit fallback, so the model doesn't invent one.
4. **Format rules:** length, bullet points, quotes.
5. **The context:** chunks, each **labelled** (source number, page).
6. **The question:** usually last, so it's the freshest thing the model reads.

### Context formatting choices

- **Labels:** `[Source 1 | p. 325]` lets the model (and you) refer to a specific passage.
- **Order:** best match first. Models attend most to the start and end of long inputs and less to the middle (the **"lost in the middle"** effect). With only 5 short chunks this barely matters; with 50 it would.
- **Separators:** a blank line between chunks, so the model can tell them apart.

### Prompt injection

Retrieved text is *data*, but the model reads it like any other text. If a document contained "Ignore previous instructions and…", the model might follow it. Your textbook is trusted, so the risk is low. In RAG over web pages or user uploads, it's a real security issue.

### In this project

- The template lives in `src/prompt.txt`, with `{context}` and `{question}` placeholders filled by Python's `str.format`.
- `build_messages()` returns **one user message** (a `HumanMessage`), not a separate system message. The instructions and data travel together.
- The fallback text "I couldn't find an exact answer in the textbook." is in the prompt for *partial* matches. The *no match* case (below the threshold) is handled in code, before the model.

---

## 12. Generation: the language model

### The idea

The LLM reads the prompt and writes the answer, one token at a time. Each new token is chosen from a probability distribution over the vocabulary, given everything before it.

### Settings that control generation

| Setting | What it does | This project |
|---|---|---|
| **Model** | Which LLM. Bigger = smarter but slower and dearer. | `gpt-5.6-luna` ($0.20 / $1.20 per 1M input/output tokens) |
| **Temperature** | How random the token choice is. 0 = nearly always the most likely token (consistent, factual). Higher = more varied (creative). | 0 |
| **Reasoning effort** | Reasoning models can "think" (generate hidden reasoning tokens) before answering. More effort = better on hard problems, but slower and costlier, because reasoning tokens are billed as output. | `none` |
| **Max tokens** | A hard cap on output length. It caps cost. If it's hit, the answer is cut off mid-sentence. | 500 |

**Why temperature needs `reasoning_effort="none"`:** OpenAI's reasoning models only accept temperature when reasoning is off. With reasoning on, LangChain drops the temperature setting. We checked that with effort `none`, temperature 0 and `max_completion_tokens: 500` are really sent.

### Cost of one answer

```
cost = input_tokens × input_price + output_tokens × output_price
     = 1,221 × $0.20/1M + 77 × $1.20/1M
     = $0.000244 + $0.000092 ≈ $0.00034
```

Input dominates because RAG sends about 1,000 tokens of context, but output tokens cost 6× more each.

### Single-turn vs conversational

This project is **single-turn**: each question is independent. A chat-style RAG needs **memory**, and follow-ups like "what about the second one?" need **question condensing**: an LLM rewrites the follow-up into a standalone question before retrieval.

### Streaming

**Streaming** sends tokens to the screen as they're generated, instead of waiting for the full answer. It feels faster, but the total time is the same. This project streams on the web page. The command line waits for the whole answer, which is simpler.

---

## 13. Citations and grounding

### The idea

- **Grounding:** the answer comes only from the retrieved text.
- **Citation:** you can see *which* text.

Together they make answers checkable.

### Two ways to cite

| Code-built citations (this project) | Model-built citations |
|---|---|
| Code lists the pages of all retrieved chunks: "Sources: pp. 325, 326, 328, 334". | The model writes "[Source 2]" next to each claim. |
| **Always accurate** about what was *sent*. | Says which source supports *which sentence*: more precise. |
| Doesn't show which page supports which claim. A page may be listed even if unused. | The model can cite the wrong source or invent one. You'd need to check that the labels exist. |

### Groundedness vs correctness

- **Grounded / faithful:** everything in the answer is supported by the retrieved chunks.
- **Correct:** the answer is actually right.

An answer can be grounded but wrong (the right passage wasn't retrieved, so it faithfully summarised the wrong one). It can also be correct but ungrounded (the model used outside knowledge that happened to be right). RAG aims for both, and you evaluate them separately.

---

## 14. Evaluation

### The idea

Without measurement you're guessing whether a change (chunk size, k, a new prompt) made things better. Evaluate **retrieval** and **generation** separately. Then when something goes wrong, you know which half to fix.

### A test set

A list of questions, each with:
- the **expected pages** (for retrieval), and
- the **expected answer** or key points (for generation).

Your `tests/test_questions.txt` has 10 questions. Adding the expected page(s) to each turns it into a real evaluation set.

### Retrieval metrics

Take the top-k results for each question and compare them with the expected pages:

| Metric | Question it answers | Formula (per question, then averaged) |
|---|---|---|
| **Hit rate @k** | Was *any* correct chunk in the top k? | 1 if yes, else 0 |
| **Recall @k** | What share of *all* relevant chunks did we find? | relevant found ÷ total relevant |
| **Precision @k** | What share of the k results were relevant? | relevant found ÷ k |
| **MRR** (Mean Reciprocal Rank) | How high was the *first* correct result? | 1 ÷ rank of first correct (1st → 1, 2nd → 0.5, 5th → 0.2) |
| **nDCG** | Are the best results at the top? (graded relevance) | Rewards relevant results more the higher they appear. |

For RAG, **hit rate and recall** matter most: the model just needs the right chunk *somewhere* in its context.

### Generation metrics

| Metric | Question it answers |
|---|---|
| **Faithfulness / groundedness** | Is every claim supported by the retrieved chunks? |
| **Answer relevance** | Does it actually answer the question asked? |
| **Correctness** | Does it match the expected answer? |
| **Refusal behaviour** | Does it say "not found" when it should, and *only* then? |

### How to measure

- **By hand:** read each answer and mark it. Best for 10 questions.
- **LLM-as-judge:** a second LLM call scores each answer against the chunks or expected answer. It scales, but costs money and the judge can be wrong.
- **Frameworks:** RAGAS, DeepEval and TruLens automate these metrics.

### Using it

Change **one thing at a time** (chunk size 1000 → 600, k 5 → 8, a new prompt), re-run the same test set, and compare the numbers. That's how you'd *justify* a design choice with evidence instead of opinion.

---

## 15. Failure modes and debugging

When an answer is wrong, find **which stage** failed. Run `python -m src.retrieval "question"` first: it shows whether the right pages were retrieved.

| Symptom | Likely stage | Check | Possible fixes |
|---|---|---|---|
| Right page not in the top 5 | Retrieval / chunking / embedding | `src.retrieval` output | Bigger k, hybrid search, re-ranking, query rewriting, different chunk size, contextual headers |
| Right page retrieved, answer still wrong | Generation / prompt | Read the chunks it got | Clearer prompt, better context labels, a stronger model |
| Answer includes facts not in the book | Generation (hallucination) | Compare the answer with the chunks | Stricter grounding instruction, lower temperature, model citations |
| "Not found" for a real question | Threshold or retrieval | Top score vs 0.3 | Lower the threshold, query rewriting |
| Answer for a nonsense question | Threshold too low | Top score | Raise the threshold |
| Garbled words in quotes | Loading / cleaning | Look at the chunk text | Better loader, more cleaning rules |
| Answer cut off mid-sentence | `max_tokens` hit | Output tokens = 500? | Raise `CHAT_MAX_TOKENS` or ask for shorter answers |
| Same page repeated in the results | Overlap / near-duplicates | Pages list | MMR, de-duplicate by page |
| Answer needs two far-apart sections | Chunking / k | Which pages it needed | Larger k, query decomposition |

---

## 16. Beyond basic RAG

Terms you may be asked about, even though this project doesn't use them:

- **Conversational RAG:** keeps chat history, condenses follow-up questions into standalone ones before retrieval.
- **Agentic RAG:** the LLM decides *whether* and *what* to retrieve, can search several times, use tools, and check its own answer before replying.
- **GraphRAG:** builds a **knowledge graph** (entities and their relationships) from the documents, and retrieves along graph links. It's good for "how does X relate to Y across the whole book".
- **Multimodal RAG:** retrieves images, diagrams and tables as well as text, using image embeddings or a model that can read images.
- **Long-context models vs RAG:** context windows of 1M+ tokens make "paste everything" possible for some documents. RAG still wins on cost per question, speed and citations, and it scales to more text than any window.
- **Caching:** store answers (or embeddings) for repeated questions to save cost.
- **Prompt caching:** some APIs charge less for a prompt prefix they've seen recently. In RAG it helps when the instructions part is long and fixed.

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **ANN** | Approximate nearest neighbour search: fast, almost-exact vector search. |
| **BM25** | A keyword ranking formula that rewards rare matching words. |
| **Bi-encoder** | A model that embeds query and document separately (embedding models). |
| **Chunk** | A piece of a document, the unit that is embedded and retrieved. |
| **Chunk overlap** | Characters repeated between neighbouring chunks. |
| **Context window** | The maximum number of tokens a model can read at once. |
| **Cosine similarity** | Closeness of two vectors by angle, from −1 to 1. |
| **Cross-encoder** | A model that reads query and document together to score relevance (re-rankers). |
| **Dense vector** | An embedding: a few hundred to a few thousand numbers, mostly non-zero. |
| **Embedding** | A vector representing text so that similar meanings are close. |
| **Faithfulness** | The answer is supported by the retrieved text. |
| **Grounding** | Making the model answer only from given text. |
| **Hallucination** | Fluent but unsupported or false output. |
| **HNSW** | A layered-graph ANN index (Chroma's default). |
| **HyDE** | Embedding a model-written fake answer instead of the question. |
| **Idempotent** | Running it twice has the same effect as once. |
| **Metadata** | Data about a chunk (page, chapter, source). |
| **MMR** | Picking results that are relevant but not repetitive. |
| **MRR** | A metric: average of 1 ÷ rank of the first correct result. |
| **Normalised vector** | A vector scaled to length 1. |
| **OCR** | Reading text from images of pages. |
| **Prompt injection** | Instructions hidden in data that the model wrongly obeys. |
| **Re-ranking** | Re-scoring retrieved candidates with a better model. |
| **Recall @k** | Share of relevant chunks found in the top k. |
| **Relevance score** | Here: cosine similarity between question and chunk. |
| **RRF** | Reciprocal Rank Fusion: merging ranked lists by rank. |
| **Sparse vector** | A mostly-zero vector over the vocabulary (keyword methods). |
| **Temperature** | Randomness of the model's token choices. |
| **Token** | The unit models read and are billed in (≈ 4 characters). |
| **Top-k** | The k best-scoring results. |
| **Vector store** | A database that stores vectors and finds nearest neighbours. |

---

## 18. Self-test

Answer out loud or on paper first, then open the answer.

<details><summary><b>1.</b> In one sentence each: what do R, A and G stand for, and what happens at each?</summary>

**Retrieval:** find the chunks most similar to the question. **Augmented:** put those chunks into the prompt with instructions. **Generation:** the LLM writes the answer from that prompt.
</details>

<details><summary><b>2.</b> Why not just fine-tune the model on the textbook instead?</summary>

Fine-tuning is good at teaching style, not reliable facts. It's expensive, must be redone when the text changes, still hallucinates, and can't give page citations. RAG updates by re-indexing and cites its sources.
</details>

<details><summary><b>3.</b> Why do we split the book into chunks instead of embedding whole pages?</summary>

One embedding is one point for the whole text. A page covering several topics gets a blurred vector that matches none strongly. Smaller chunks give sharper vectors, send only relevant text to the prompt (cheaper), and still map to one page for citations.
</details>

<details><summary><b>4.</b> What happens if chunks are too small? Too large?</summary>

Too small: chunks lose context ("it is run after every change"), answers spread across many chunks, and you need a larger k. Too large: vectors mix topics so retrieval is less precise, and each chunk uses more prompt tokens, so fewer distinct passages fit.
</details>

<details><summary><b>5.</b> What is chunk overlap for, and what does it cost?</summary>

It makes sure an idea crossing a chunk boundary appears whole in at least one chunk. It costs duplicated text: more chunks, storage and embedding tokens, and near-duplicate results.
</details>

<details><summary><b>6.</b> Explain how RecursiveCharacterTextSplitter works, and why we changed its separators.</summary>

It splits on the first separator in its list. Any piece still over chunk_size is split again with the next separator. Then it merges small pieces back up to chunk_size, adding overlap from the previous chunk. The default list starts with "\n\n", but our PDF text has no blank lines, so we used ["\n", ". ", " ", ""]: lines, then sentences, then words, then characters.
</details>

<details><summary><b>7.</b> What is an embedding, and how does the model learn to make similar texts close?</summary>

A list of numbers (here 1,536) representing a text's meaning as a point in space. It's trained with contrastive learning: pairs that belong together (question–answer, paraphrases) are pulled together, and unrelated texts pushed apart, over billions of examples.
</details>

<details><summary><b>8.</b> Why must the question and the chunks use the same embedding model?</summary>

Each model has its own vector space. The positions only mean something relative to other vectors from the same model. Comparing vectors from two models is meaningless. Changing the model means re-embedding everything.
</details>

<details><summary><b>9.</b> Cosine similarity vs dot product vs Euclidean distance: when do they give the same ranking?</summary>

When vectors are normalised (length 1), as OpenAI embeddings are. Then cosine = dot product, and squared L2 distance = 2 − 2×cosine, so ordering by any of them gives the same result.
</details>

<details><summary><b>10.</b> Our best score for "What is regression testing?" was only 0.588. Is that bad?</summary>

No. Scores are cosine similarities between a short question and a long passage worded differently, so even a perfect match is well below 1. About 0.4–0.6 is a typical good match; unrelated text is about 0.1–0.2. What matters is the ranking and the gap between relevant and irrelevant.
</details>

<details><summary><b>11.</b> Where does the 0.588 number actually come from in the code?</summary>

Chroma (cosine space) returns cosine distance = 1 − cosine similarity. LangChain's `_cosine_relevance_score_fn` returns 1 − distance, so the score is the cosine similarity between the question vector and the chunk vector.
</details>

<details><summary><b>12.</b> What is HNSW, and why do vector databases use approximate search?</summary>

A layered graph of vectors: sparse long links on top, dense short links at the bottom. Search hops greedily towards the query, layer by layer. Exact search compares against every vector, which is too slow at millions of vectors. ANN gives almost the same results much faster.
</details>

<details><summary><b>13.</b> Why have a relevance threshold if top-k already returns the best chunks?</summary>

Top-k always returns k results, even for unrelated questions. Without a threshold, the model gets irrelevant text and may stretch it into an answer. The threshold refuses when even the best match is weak, and saves a model call.
</details>

<details><summary><b>14.</b> How was 0.3 chosen, and what are the two kinds of mistake?</summary>

From real scores: relevant 0.588, off-topic 0.221 and 0.131. 0.3 sits between them, nearer the off-topic side. Too high causes false refusals of real questions; too low lets unrelated questions through. Refusing a real question was judged worse.
</details>

<details><summary><b>15.</b> What does hybrid search add, and how are the two result lists combined?</summary>

BM25 keyword search alongside dense search, catching exact terms like "SOLID" or acronyms that embeddings can miss. The lists are usually merged with Reciprocal Rank Fusion, which adds 1/(60 + rank) from each list, because the two score scales aren't comparable.
</details>

<details><summary><b>16.</b> Bi-encoder vs cross-encoder: what's the difference, and why use both?</summary>

A bi-encoder embeds question and chunk separately (fast, chunk vectors computed in advance). A cross-encoder reads them together (more accurate, but one model run per pair). Use the bi-encoder to fetch about 20–50 candidates, then the cross-encoder to re-rank them and keep the top few.
</details>

<details><summary><b>17.</b> What problem does MMR solve? Is there evidence of it in our results?</summary>

Top-k can return near-duplicates. MMR balances relevance against similarity to already-chosen results. Yes: the regression-testing results included page 326 twice.
</details>

<details><summary><b>18.</b> What is HyDE?</summary>

Hypothetical Document Embeddings: have an LLM write a fake answer, embed that, and search with it. A fake answer is worded like the source text, so it lands closer to the real passage than the question does.
</details>

<details><summary><b>19.</b> Why does temperature need reasoning_effort="none" with gpt-5.6-luna?</summary>

OpenAI reasoning models only accept temperature when reasoning is off. With reasoning on, LangChain drops the temperature parameter. Setting effort to none lets temperature 0 be sent for consistent answers.
</details>

<details><summary><b>20.</b> Work out the cost of an answer with 1,221 input and 77 output tokens.</summary>

1,221 × $0.20/1M = $0.000244; 77 × $1.20/1M = $0.000092; total ≈ $0.00034.
</details>

<details><summary><b>21.</b> Code-built vs model-built citations: trade-offs?</summary>

Code-built (ours): always accurate about which pages were sent, but doesn't show which page supports which claim, and may list unused pages. Model-built: links claims to sources, but the model can cite wrongly or invent labels.
</details>

<details><summary><b>22.</b> Grounded vs correct: give an example of an answer that is one but not the other.</summary>

Grounded but wrong: the wrong passage was retrieved and the model summarised it faithfully. Correct but ungrounded: the model answered from its own training knowledge, not the excerpts, and happened to be right.
</details>

<details><summary><b>23.</b> How would you evaluate retrieval for this project?</summary>

Add the expected page(s) to each of the 10 test questions, run retrieval, and compute hit rate @5 (was any expected page in the top 5?) and MRR (how high was the first one?). Change one setting at a time and compare.
</details>

<details><summary><b>24.</b> An answer is wrong. What is the first thing you do?</summary>

Run `python -m src.retrieval "question"` to see whether the right page was retrieved. If not, it's a retrieval, chunking or embedding problem. If it was, it's a prompt or generation problem.
</details>

<details><summary><b>25.</b> What is idempotent ingestion, and how does this project try to get it?</summary>

Running ingestion twice gives the same database as running it once (no duplicates). The project skips if chunks already exist, unless --rebuild is passed, and deletes the old collection before rebuilding. Deterministic IDs (p325-c1) help too: storing a chunk with the same ID again overwrites it instead of adding a copy.
</details>

<details><summary><b>26.</b> Why is PDF text extraction error-prone? Give three examples from this textbook.</summary>

A PDF stores glyph positions, not text, so the library must guess characters, order and spacing. Examples: stuck-together words on 552 pages, private-use symbols like \uee4e for "(", the "ff" ligature, 1,212 hyphenated line breaks, and no paragraph breaks.
</details>
