# Trade-offs of every decision

The advantages, disadvantages and alternatives for each decision in `decision_log.md`, in the order the pipeline runs.
"Alternatives" includes options not considered at the time, so you can discuss what else could have been done.

## Project setup

### Framework: LangChain
- **Advantages:** Ready-made loaders, splitters, embedding and vector-store wrappers, so each stage is a few lines. Swapping one part (another model, store or loader) is small. Widely used, so there are plenty of examples and the experience is useful for jobs.
- **Disadvantages:** Hides what happens underneath (e.g. `from_documents` embeds, batches and stores in one call). Changes often: imports move, and `langchain-community` is being retired (the deprecation warning). Extra layers make errors harder to trace (the long traceback for `TOP_K = None`).
- **Alternatives:** Plain Python with `pypdf`, `openai` and `chromadb` (full understanding and control, more code). LlamaIndex (more focused on RAG, and its defaults do more for you). Haystack.

### Vector store: Chroma, local
- **Advantages:** Free, no account or server, saves to a folder, simple API, and easily handles 2,410 chunks.
- **Disadvantages:** Lives on one machine, so a hosted web app needs the `db/` folder deployed with it. Not built for millions of vectors or many simultaneous writers. Its SQLite file can clash with OneDrive syncing.
- **Alternatives:** FAISS (very fast, in memory, but you store text and metadata yourself). pgvector in Postgres (one database for everything). Hosted services such as Pinecone or Qdrant Cloud (scale and no files to manage, but they cost money and need an account). A plain NumPy array: with 2,410 vectors, brute-force search would be fast enough and fully transparent.

### Settings in `config.py`
- **Advantages:** One source of truth, so ingestion and retrieval can't use different models or paths. Experiments are one-line changes. Paths work from any folder.
- **Disadvantages:** Values are read once when Python imports the file, so changing them while running has no effect. Some values are still duplicated in function signatures as defaults.
- **Alternatives:** Environment variables or `.env` (change settings without editing code). A YAML/TOML file. Command-line flags for experiments (e.g. `--chunk-size 500`). Pydantic settings classes (validated types).

### Running with `python -m src.x`
- **Advantages:** Imports like `from src import config` work, with no path hacks.
- **Disadvantages:** Easy to forget, and VS Code's ▷ Run button doesn't do it, which caused the "No module named 'src'" error.
- **Alternatives:** A VS Code launch configuration that runs the module. Making the project an installable package (`pip install -e .`). Adding the project folder to `sys.path` (works, but is a hack).

## Ingestion: loading the PDF

### Loader: `PyPDFLoader`
- **Advantages:** Pure Python and already installed. One document per page with `page_label` included. Handles this text-based PDF without OCR.
- **Disadvantages:** Loses spaces on some lines (stuck-together words on 552 pages). Can't decode some fonts (the private-use symbols). Ignores layout: headers, footers and figure labels mix into the text. Slow on 850 pages.
- **Alternatives:** PyMuPDF (usually better spacing, faster, one extra dependency). pdfplumber (good with tables and layout). Unstructured or Docling (detect headings, tables and lists, so chunks can follow the book's structure, but heavier). OCR with Tesseract (only needed for scanned PDFs). Converting the book to Markdown first.

### Citing `page_label`
- **Advantages:** Matches the printed page numbers, so a student can find the page in the book.
- **Disadvantages:** Depends on the PDF containing correct labels (this one does). Roman numerals for the front matter look odd in IDs (`pxi-c0`). The PDF viewer's "go to page" uses the PDF index, so p. 325 is PDF page 338.
- **Alternatives:** The PDF index (`page`), which needs a fixed offset to match the book. Section numbers (e.g. §8.8.2) or chapter titles, which are more meaningful to a student. Storing both `page` and `page_label`.

## Ingestion: cleaning the text

### Symbol replacement table
- **Advantages:** Removes about 1,500 meaningless characters, so embeddings and printed text are cleaner. No new dependency. Easy to read and extend.
- **Disadvantages:** Specific to this one PDF, so a new edition or another book needs its own table. Two mappings (`[` and `]`) are educated guesses. Any new garbled symbol is missed silently.
- **Alternatives:** Install `fontTools` so pypdf may decode the fonts itself. Switch loaders (PyMuPDF decodes many such fonts). Delete all private-use characters instead of mapping them (simpler, but loses brackets and dashes). Unicode normalisation (NFKC) for ligatures.

### Replacing the "ff" ligature
- **Advantages:** Searches for words like "different" or "effect" match.
- **Disadvantages:** Only handles the ligature that was found. Others (ﬁ, ﬂ) would slip through if another PDF used them.
- **Alternatives:** `unicodedata.normalize("NFKC", text)`, which turns all ligatures into plain letters at once (it also changes some other characters, such as full-width forms).

### Rejoining hyphenated words
- **Advantages:** Restores 1,183 real words (e.g. `implementation`), improving matches with questions.
- **Disadvantages:** About 29 true hyphenated words lose their hyphen (e.g. `co-located` → `colocated`). A regex can't tell the two cases apart.
- **Alternatives:** Only rejoin when the joined word appears elsewhere in the book (more accurate, more code). Use a dictionary to check. Keep the hyphen but remove the line break (`imple-mentation`: readable, but still doesn't match the word).

### Accepting stuck-together words
- **Advantages:** No extra dependency or work. Testing showed retrieval still finds the right pages.
- **Disadvantages:** About 2,000 words can't be matched by queries containing them, and they look broken if shown to a user. It could matter for a question that depends on one of those passages.
- **Alternatives:** Switch to PyMuPDF. Split words with a word-segmentation library (e.g. `wordninja`). Extract text with layout analysis (pdfplumber with tuned spacing settings).

## Ingestion: chunking

### `RecursiveCharacterTextSplitter`
- **Advantages:** Respects the chunk size whatever the text looks like, falling back from lines to sentences to words. Standard and predictable.
- **Disadvantages:** Ignores meaning and structure: a chunk can start halfway through one topic and end in the next (p. 325's chunk began with top-down testing before reaching regression testing).
- **Alternatives:** Split by headings or sections (e.g. at "8.8.2"), so each chunk is one topic. Semantic chunking (split where embedding similarity between sentences drops). Sentence-window retrieval (embed single sentences, but return the surrounding text). One chunk per page.

### Separators `["\n", ". ", " ", ""]`
- **Advantages:** Uses the break that actually exists in this PDF (single line breaks), then sentence ends.
- **Disadvantages:** PDF line breaks are where the printed line ended, not where meaning ends. `". "` also matches abbreviations like "e.g. ".
- **Alternatives:** Put sentence ends first (`". "` before `"\n"`) to favour whole sentences. Use a proper sentence splitter (NLTK, spaCy). Split on heading patterns first.

### Chunk size: 1000 characters
- **Advantages:** About 235 tokens: specific enough to match well, big enough to keep an explanation together. 2–3 chunks per page. Five chunks make a cheap prompt (~1,250 tokens).
- **Disadvantages:** Untested against other sizes on the full test set. Multi-part answers (lists of 4 items) may be spread over several chunks. Measured in characters, not the tokens the model counts.
- **Alternatives:** 500 (more precise, less context each, so may need a higher `TOP_K`). 1500 (more context, fuzzier matching, more tokens per answer). Token-based sizes (`from_tiktoken_encoder`). Store small chunks but send their parent page to the model ("parent document retrieval").

### Overlap: 150 characters
- **Advantages:** A sentence cut at a boundary appears whole in one chunk.
- **Disadvantages:** About 15% more text to embed and store. Near-duplicate chunks can take two of the five result slots (p. 326 appeared twice).
- **Alternatives:** No overlap (cheaper, more boundary losses). Larger overlap (fewer losses, more duplicates). Sentence-aligned chunks, which make overlap less necessary. MMR at retrieval time to avoid returning duplicates.

### Splitting each page separately
- **Advantages:** Every chunk has exactly one page to cite. Simple: no page-range logic.
- **Disadvantages:** A paragraph or list that continues onto the next page is cut in two, and the second half loses its context (e.g. a section heading on the previous page).
- **Alternatives:** Join the whole book, split it, and store `page_start` and `page_end` per chunk. Split by section, then record which pages each section covers.

### Keeping only `page_label` as metadata
- **Advantages:** Small, clean records. Only what the citations need.
- **Disadvantages:** Loses information that could be useful later: `source` (needed if a second book is added), `page` (to open the PDF at the right place), and chapter or section titles (for filtering, e.g. "only search Chapter 8").
- **Alternatives:** Keep `page` and `source` as well. Add the chapter or section title from the running header, which also allows filtered searches. Add the chunk's position in the page.

### Stable chunk IDs (`p23-c0`)
- **Advantages:** Re-running can't create duplicates. You can trace a chunk to its page from its ID. Easy to delete or update one page's chunks.
- **Disadvantages:** IDs change if the chunk size changes, so they're only stable for the same settings. Not applied yet (`ids=ids` missing), so currently none of the advantages hold.
- **Alternatives:** Random UUIDs (Chroma's default). A hash of the chunk text (the same text always gets the same ID, whatever its position). Global numbering (`chunk-00042`).

## Ingestion: embedding and storing

### Embedding model: `text-embedding-3-small`
- **Advantages:** Very cheap (about $0.01 for the whole book). Good quality for English text. 1,536 dimensions fit easily in Chroma.
- **Disadvantages:** Each run sends the textbook to OpenAI, so it needs internet and an API key. Every query costs a little and adds a small delay. Changing models means re-embedding everything.
- **Alternatives:** `text-embedding-3-large` (better quality, about 6× the price). Local open models via `sentence-transformers` (e.g. BGE or E5: free, private, works offline, but needs a download and runs slower on a laptop). Keyword search (BM25) alone, or combined with embeddings ("hybrid search"), which is better at exact terms like "DORA" or "MCAS".

### Cosine similarity
- **Advantages:** Scores in an easy-to-read 0–1 range, which made the 0.3 threshold possible. The standard choice for text embeddings.
- **Disadvantages:** None in practice here. OpenAI vectors are normalised, so cosine and L2 give the same ranking. The scores are relative, not probabilities: 0.588 doesn't mean "58.8% correct".
- **Alternatives:** L2 distance (Chroma's default, same ranking, less intuitive values). Inner product.

### Cost estimate and y/N before embedding
- **Advantages:** Nothing is spent by accident. It shows the scale of a run before committing. A good habit for paid APIs.
- **Disadvantages:** Characters ÷ 4 is only an estimate. The prompt blocks automated runs: a scheduled or scripted rebuild would wait forever.
- **Alternatives:** Count tokens exactly with `tiktoken`. A `--yes` flag to skip the prompt in scripts. A spending cap in config instead of a prompt. OpenAI's own usage limits on the account.

### Skip unless `--rebuild`
- **Advantages:** No accidental re-embedding. Recovers from a crashed build (0 chunks means rebuild). Explicit when you want a fresh build.
- **Disadvantages:** Doesn't notice when settings change: change the chunk size without `--rebuild` and it silently keeps the old chunks. A rare crash midway through storing could leave a partial collection that counts as "built".
- **Alternatives:** Save the settings used (chunk size, model) with the collection, and rebuild automatically when they differ. Compare the stored count with the expected count. Always rebuild (simple, about 1 cent each time). Version the collection name (e.g. `textbook_1000_150`), so several chunk sizes can be kept and compared.

### Deleting old data only after confirming
- **Advantages:** A cancelled rebuild leaves the working database untouched.
- **Disadvantages:** During a rebuild there's a short window where the old collection is gone and the new one isn't finished. A crash then leaves no working database.
- **Alternatives:** Build into a new collection, then switch over (rename, or point config at it) only when it's complete. The old one stays usable until then.

### Using chromadb's client for count and delete
- **Advantages:** Public, documented API. Needs no embedding model or API key.
- **Disadvantages:** Two libraries now open the same database (chromadb directly, and LangChain's Chroma wrapper), which is slightly more to understand.
- **Alternatives:** LangChain only: `len(vectorstore.get(include=[])["ids"])` to count and `vectorstore.delete_collection()` to delete. LangChain's private `_collection`, which is what was replaced.

### Checking the API key first
- **Advantages:** Fails in a second with a clear message instead of after a minute.
- **Disadvantages:** Only checks that a key exists, not that it's valid or has credit.
- **Alternatives:** A tiny test API call at startup, which checks the key really works (costs a fraction of a cent). Let the first real call fail (no extra code, but slower and less clear).

## Retrieval

### Passing `collection_name`
- **Advantages:** Always opens the right collection. Allows several collections side by side (e.g. different chunk sizes). An empty store gives a clear error.
- **Disadvantages:** The name has to match in two files (handled by `config.py`).
- **Alternatives:** Rely on LangChain's default name in both files (works by accident, and fails silently if one side changes).

### Top-k similarity with scores
- **Advantages:** Simple and predictable: always returns 5 chunks. Scores show match quality and allowed a data-based threshold.
- **Disadvantages:** Always returns 5, even when only 1 is relevant or 8 are needed. Near-duplicates can fill slots. Pure meaning-based search can miss exact terms, acronyms and names.
- **Alternatives:** MMR (more varied results). Hybrid search (BM25 + embeddings), which is better for exact terms. A reranker: retrieve 20, then re-score them with a cross-encoder or an LLM and keep the best 5 (more accurate, extra cost and delay). Query rewriting or HyDE (have the LLM rephrase the question, or draft a hypothetical answer, before searching). Multi-query (search several rephrasings and merge the results).

### `TOP_K = 5`
- **Advantages:** Covered the regression-testing answer across 4 pages. A cheap prompt (~1,250 tokens).
- **Disadvantages:** Fixed for every question. List questions ("name 4 interventions") might need more, and simple definitions need fewer, which adds noise.
- **Alternatives:** 3 (cheaper and tighter). 8–10 (better recall, more noise and cost). Retrieve more, then filter by a score cut-off. Retrieve more, then rerank down to 5.

### Separate retrieval and generation files
- **Advantages:** Each stage can be tested on its own. A wrong answer can be traced to the stage that failed. Retrieval can be checked for free.
- **Disadvantages:** More files, plus an import between them.
- **Alternatives:** One file, like the reference code (simpler to read top to bottom, harder to test). A class (e.g. `RAGPipeline`) that keeps the database open between calls.

## Generation: model

### Chat model: `gpt-5.6-luna`
- **Advantages:** OpenAI's cheapest current tier, and the first answer cost $0.00034. Supports Chat Completions, so it works with `ChatOpenAI`. Plenty of quality for summarising 5 chunks.
- **Disadvantages:** Weaker reasoning than larger models, which may show on multi-part or comparison questions. Sends the excerpts and question to OpenAI. The price and the model may change.
- **Alternatives:** Larger OpenAI models such as GPT-5.6 Terra ($2 / $12 per 1M tokens), which are better on hard questions. Other providers (Anthropic Claude, Google Gemini). Local models via Ollama (free, private, offline, but slower and weaker on a laptop).

### LangChain `ChatOpenAI`
- **Advantages:** Consistent with the rest of the project. Swapping to another provider is a one-line change. Returns token usage in a standard format.
- **Disadvantages:** Another layer: it silently dropped temperature when reasoning wasn't "none", which you'd only find by inspecting the request.
- **Alternatives:** The `openai` SDK directly (exact control, and you see the raw request and response). LangChain's `init_chat_model` (provider-neutral).

### Reasoning effort: `none`
- **Advantages:** Fastest and cheapest. The whole 500-token budget goes to the answer. Temperature takes effect.
- **Disadvantages:** No thinking step, which may hurt questions that need combining several chunks (e.g. Q2: ethics plus the MCAS case).
- **Alternatives:** `low` (a short thinking step: likely better on multi-part questions, but temperature is ignored and the token limit must allow for thinking). `medium` (the default: better reasoning, slower and more expensive). Choose the effort per question type.

### Temperature: 0
- **Advantages:** The most consistent, literal answers. The same question gives (nearly) the same answer, which makes testing fair.
- **Disadvantages:** Can be repetitive or stiff. Not perfectly identical every time, even at 0.
- **Alternatives:** 0.2–0.3 (slightly more natural wording). Higher (more varied, more risk of drifting from the text).

### Max answer length: 500 tokens
- **Advantages:** Limits cost and rambling. Room for 6–10 bullets.
- **Disadvantages:** A long multi-part answer could be cut off mid-sentence, with no warning to the user.
- **Alternatives:** 300 (tighter). 800 or more (safer for long answers). Check whether the response was cut off (`finish_reason == "length"`) and warn the user or retry with more tokens.

## Generation: prompt and answer

### Prompt in `prompt.txt`
- **Advantages:** The wording can be edited without touching code. Easy to compare versions in git.
- **Disadvantages:** Any `{` or `}` other than the placeholders breaks `.format()`. A missing file is only discovered at runtime.
- **Alternatives:** An f-string in code (like the reference). LangChain's `ChatPromptTemplate`. Jinja templates (loops and conditions).

### One user message
- **Advantages:** Simple, matching the reference code. Everything is in one place.
- **Disadvantages:** Models generally follow system-message rules more firmly than rules mixed in with the content. Text inside the excerpts sits in the same message as the instructions, so the model can't as easily tell them apart.
- **Alternatives:** System message for the rules, user message for the excerpts and question (the common practice). Wrap the excerpts in clear tags (e.g. `<excerpts>…</excerpts>`) in either layout.

### Answer only from the chunks
- **Advantages:** Answers match the course material, which is what an exam marks. Reduces made-up answers.
- **Disadvantages:** If retrieval misses the right chunk, the answer is incomplete even when the model knows the topic. Can't add helpful general context.
- **Alternatives:** Allow general knowledge, but label it ("Outside the textbook: …"). No restriction (more complete, less faithful to the course).

### "No exact answer" → give the closest information with a warning
- **Advantages:** Still gives the student something useful. Honest about how good the match is.
- **Disadvantages:** Relies on the model judging what "exact" means, which it may not do consistently. The closest information can still mislead if the warning is skimmed.
- **Alternatives:** Refuse outright. Ask the user to rephrase. Show the retrieved excerpts directly, without a generated answer.

### Short bullets, lecturer quotes, written for a student
- **Advantages:** Suits revision. Quotes match the lecturer's wording, which examiners recognise. Short answers are cheap.
- **Disadvantages:** Short answers can leave out nuance or the "why". Quotes are only accurate if the model copies them exactly; it could paraphrase inside quotation marks.
- **Alternatives:** Exam-length paragraphs. A fixed structure (definition, then example, then why it matters). An adjustable detail level ("brief" or "detailed").

### Context labelled `[Source n | p. X]`, ordered by score
- **Advantages:** The model sees which page each excerpt came from. The strongest evidence comes first.
- **Disadvantages:** Score order can jump around the book, which makes connected explanations harder to follow. Labels add a few tokens.
- **Alternatives:** Page order (reads like the book). Group excerpts by page. Labels without numbers, or numbers without pages.

### Sending overlapping chunks as they are
- **Advantages:** No extra code, and nothing can be lost by a merge going wrong.
- **Disadvantages:** Repeated text wastes tokens and can over-weight one passage (p. 326's box appeared twice).
- **Alternatives:** Merge chunks from the same page. Remove repeated overlap text. MMR at retrieval time.

### Code appends the Sources list
- **Advantages:** Always lists pages that were actually retrieved, so it can't invent a page.
- **Disadvantages:** Lists every retrieved page, including ones the answer didn't use (p. 328 may not have contributed). The student can't tell which bullet came from which page.
- **Alternatives:** The model cites inline (`[p. 325]`) and the code checks each cited page was retrieved. Ask for structured output (JSON with each bullet and its page). List only pages above a score cut-off.

## Generation: weak matches and cost

### Skipping the model below a threshold
- **Advantages:** Off-topic questions cost nothing and can't produce invented answers. Fast reply.
- **Disadvantages:** A real question phrased unusually may score low and be wrongly refused. The threshold must be retuned whenever the embedding model or chunking changes.
- **Alternatives:** Always call the model and rely on the prompt to refuse. Let the model or a classifier decide relevance. Ask the user to rephrase below the threshold.

### Threshold value: 0.3
- **Advantages:** Based on measured scores: it sits between the off-topic maximum (0.221) and the in-book minimum (0.458), leaning towards answering.
- **Disadvantages:** Based on one in-book question and two off-topic ones, so it's a small sample. Questions scoring between 0.221 and 0.458 haven't been tested.
- **Alternatives:** Calibrate on all 10 test questions plus more off-topic ones. Lower (fewer wrong refusals, more weak matches reaching the model). Higher (stricter, more wrong refusals). A relative rule, e.g. "top score far above the 5th score".

### Cost estimate and y/N per question, then actual cost
- **Advantages:** Full visibility of spending while learning. Nothing is spent without a "y". Turned off for the web app (`confirm` defaults to False).
- **Disadvantages:** An extra keypress for every question on the command line. The estimate is a worst case (it assumes all 500 tokens). Prices in config need updating by hand.
- **Alternatives:** Print only (no prompt). Confirm only above a cost limit. Keep a running total in a log file. Read prices from a source that's kept up to date.

### Single-turn questions
- **Advantages:** Simple. Each answer depends only on its own question, so it's easy to test.
- **Disadvantages:** No follow-ups ("explain that more simply" or "give an example") without restating the question.
- **Alternatives:** Keep chat history and send it with each prompt. Rewrite follow-ups into standalone questions before retrieval ("history-aware retrieval").

### `generate_answer` returns a dict
- **Advantages:** The web app and the tests get everything they need (answer, pages, chunks, scores, cost) from one call.
- **Disadvantages:** Dict keys aren't checked: a typo like `result["page"]` only fails at runtime.
- **Alternatives:** A `dataclass` or Pydantic model (named, typed fields, and editor autocomplete). Return the answer only.

### Waiting for the whole answer (no streaming)
- **Advantages:** Simpler code. The cost and the Sources line come together at the end.
- **Disadvantages:** In a web app, the user sees nothing until the whole answer is ready. That's acceptable for short answers, but feels slower.
- **Alternatives:** Stream tokens as they arrive (`model.stream(...)`), which shows text immediately and suits a chat-style web page.
