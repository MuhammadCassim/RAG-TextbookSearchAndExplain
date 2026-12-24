# Decision log

Every design choice in the project, grouped by pipeline stage, in the order the stages run.
Numbers in "Why" were measured on the actual textbook (850 pages) unless stated otherwise.

## Project setup

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Framework | Plain Python; LangChain; LlamaIndex | LangChain | Saves writing the text splitter and the embedding batches by hand (the book is too big for one OpenAI request). For one book, plain Python would also work, so only LangChain's building blocks are used, not chains or agents. |
| Vector store | Chroma (local); FAISS; hosted vector DB | Chroma, persisted to `db/` | Free, runs locally, saves to disk, and one 850-page book is small enough not to need a hosted service. |
| Settings location | Hard-coded in each file; one `config.py` | `src/config.py` | Ingestion, retrieval and generation must agree on the model, paths and collection name; one copy stops them drifting apart. Paths are built from the project folder, so scripts work from any working directory. |
| How scripts are run | `python src/x.py`; `python -m src.x` | `python -m src.x` from `rag-textbook/` | Running as a module lets files import `from src import config`; running the file directly fails with "No module named 'src'". |

## Ingestion: loading the PDF

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| PDF loader | `PyPDFLoader` (pypdf); `PyMuPDFLoader` (PyMuPDF) | `PyPDFLoader` | Gives one document per page with the printed page number. The PDF is a real text PDF (no empty pages), so no OCR is needed. PyMuPDF would add a dependency. |
| Page number to cite | `page` (PDF index, from 0); `page_label` (printed number) | `page_label` | It matches the number printed in the book (`i`–`xiii`, then `1`–`837`). `page` is 13 higher because of the front matter and starts at 0. |

## Ingestion: cleaning the text

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Garbled symbols | Leave them; install `fontTools`; replacement table | Replacement table (`PDF_SYMBOL_FIXES`) | One font maps punctuation to meaningless private-use codes (about 1,500 occurrences, e.g. `\uee55` for "–"). Each code was identified from its surrounding text. Fixing them removes noise from embeddings and prints, with no new dependency. |
| "ff" ligature | Leave; replace | Replace `\ufb00` with `ff` | `di\ufb00erent` is not the same text as `different`, so searches for the word would miss it (190 occurrences). |
| Words hyphenated across lines | Leave; rejoin all; rejoin only known words | Rejoin all (`imple-\nmentation` → `implementation`) | 1,212 found; 1,183 rejoin into words that appear elsewhere in the book. About 29 true hyphenated words lose their hyphen, which is accepted for the simpler rule. |
| Stuck-together words (`Thisbookhasonejob`) | Accept; switch to PyMuPDF | Accept for now | About 0.7% of words, on 552 pages. pypdf's layout mode doesn't fix it. Retrieval tests still found the right pages. Revisit if a test question fails because of it. |

## Ingestion: chunking

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Splitter | `CharacterTextSplitter`; `RecursiveCharacterTextSplitter` | `RecursiveCharacterTextSplitter` | The PDF has no blank lines (`\n\n`), so the character splitter ignored the chunk size and kept whole pages (850 chunks of ~2,300 characters). The recursive splitter respects the size. |
| Separators | Default (`\n\n`, `\n`, space); custom | `["\n", ". ", " ", ""]` | The default starts with `\n\n`, which never occurs in this PDF. Sentence ends are a better fallback than spaces. |
| Chunk size | 500; 800; 1000; 1500; 2000 characters (all measured) | 1000 characters (~235 tokens) | Gives 2–3 chunks per page (2,410 total): small enough for precise matching, large enough to keep an explanation together. A starting point, to compare with 500 and 1500 using the test questions. |
| Chunk overlap | 0; ~15% | 150 characters | With 0, a sentence cut at a boundary is lost from both chunks. 15% keeps it whole in one of them. |
| Chunks across page boundaries | Allow; split each page separately | Each page separately | Every chunk has exactly one page to cite. Pages (~2,300 characters) are bigger than chunks, so little context is lost. |
| Metadata kept per chunk | Everything; page + page_label + source; page_label only | `page_label` only | It's all the citations need. The PDF's own properties (creator, dates, total pages) are noise on every chunk. |
| Chunk IDs | Random (Chroma default); stable `p{page}-c{n}` | Stable, e.g. `p23-c0` | Re-running can't store a chunk twice, and an ID shows its page. **Status: applied.** At first `ids=ids` wasn't passed to `Chroma.from_documents`, so the stored IDs were random. Fixed and rebuilt: all 2,410 chunks now have IDs like `p325-c0`. |

## Ingestion: embedding and storing

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Embedding model | `text-embedding-3-small`; `text-embedding-3-large` | `text-embedding-3-small` | About 495k tokens for the whole book, roughly $0.01 at $0.02 per 1M tokens. Good enough for one book; "large" costs more for small gains. |
| Similarity measure | L2 (Chroma default); cosine | Cosine | Gives a readable 0–1 score for thresholds. OpenAI embeddings rank the same either way, so nothing is lost. |
| Cost safeguard | None; print estimate; print estimate and ask y/N | Print estimate, then ask y/N | Nothing is spent without an explicit "y"; pressing Enter cancels. Good practice on a $5 budget. |
| Rebuild behaviour | Always rebuild; skip if `db/` exists; skip if chunks exist unless `--rebuild`; ask each time | Skip if the collection has chunks, unless `--rebuild` | No accidental re-embedding. A crashed build leaves 0 chunks, so the next run rebuilds automatically; the old "folder exists" check would have got stuck. |
| When old data is deleted | Before the cost prompt; after it | After confirming | Cancelling a `--rebuild` at the prompt leaves the working database untouched. |
| Counting / deleting the collection | LangChain's private `_collection`; chromadb's public client | chromadb client | Public API, less likely to break on library updates, and needs no API key or embedding model. |
| Missing API key | Fail when embedding starts; check first | Check at the start of `main()` | Fails in a second with a clear message instead of after a minute of loading and chunking. |

## Retrieval

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Opening the store | Without a collection name; with `collection_name` | With `collection_name="textbook"` | Without it, Chroma silently opens an empty default collection and every search returns nothing. An empty store now raises a clear error. |
| Search method | Top-k similarity; score threshold; MMR | Top-k with similarity scores | Always returns something, and the scores give real data for setting a threshold. MMR stays an option if overlapping chunks keep filling slots (p. 326 appeared twice in the regression test). |
| `TOP_K` | 3; 5; 8 | 5 | Covered the regression-testing answer, spread across 4 pages. About 1,250 tokens of context per question, which is cheap. |
| Retrieval and generation | One file; separate files | Separate | Retrieval can be checked before paying for answers, and generation reuses `load_vector_store` and `retrieve`. |

## Generation: model

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Chat model | `gpt-5.6-luna`; others on OpenAI's pricing page | `gpt-5.6-luna` | OpenAI's cost-optimised GPT-5.6 tier ($0.20 input / $1.20 output per 1M tokens) and supports Chat Completions. First answer cost $0.00034, so $5 covers thousands of questions. |
| How to call it | LangChain `ChatOpenAI`; `openai` SDK | LangChain `ChatOpenAI` | Consistent with the rest of the project. |
| Reasoning effort | none; low; medium (default); high | none | Luna is a reasoning model. Temperature only applies with effort "none" (LangChain drops it otherwise), and with no thinking step the whole token limit goes to the answer. Fastest and cheapest. |
| Temperature | 0; 0.2; higher | 0 | The most literal, repeatable answers, which suits answering strictly from the book. |
| Max answer length | 300; 500; 800 tokens | 500 | Room for several bullets plus a quote without cutting off list answers. The first answer used only 77. |

## Generation: prompt and answer

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Prompt location | `prompt.txt`; f-string in code | `src/prompt.txt` with `{context}` and `{question}` | The wording can be edited without touching code. |
| Message structure | System + user message; one user message | One user message | Simple, and matches the reference code. |
| Use of knowledge | Only the chunks; chunks plus labelled general knowledge; unrestricted | Only the chunks | Answers must match the course material, and invented answers are the main risk in RAG. |
| No exact answer in the chunks (above the threshold) | Refuse; give the closest information | Say "I couldn't find an exact answer in the textbook", give the closest information, and warn it may not be exact | Still useful to a student while being honest about the match. |
| Answer style | Short or exam-length; bullets or prose | Short bullet points, lecturer quotes allowed, written for a student | Matches revision use. Lecturer quotes are what the exam expects. |
| Context format | Page labels; numbered sources; both. Order by score or by page | Both (`[Source 1 \| p. 325]`), ordered by score | The model sees which page each chunk came from, and the best matches come first. |
| Overlapping chunks | Send as they are; merge by page; drop near-duplicates | Send as they are | Simplest. Duplication was minor in testing. |
| Citations | Model cites inline; code appends a Sources list; both with checking | Code appends `Sources: pp. …` from the retrieved chunks | Always accurate: the model can't cite a page that wasn't retrieved. It may list a retrieved page the answer didn't use. |

## Generation: weak matches and cost

| Decision | Options | Choice | Why |
|----------|---------|--------|-----|
| Low-relevance questions | Always call the model; skip below a threshold | Skip the model below the threshold; list the closest pages instead | Costs nothing for off-topic questions and can't produce a made-up answer. |
| Threshold value | Any value between the off-topic and real-question scores | 0.3 | Off-topic tests scored at most 0.221 ("capital of France" 0.131; "deploy Docker to Kubernetes" 0.221, matched only on the words "container" and "deployment"). The in-book question scored 0.458–0.588. 0.3 sits in the gap, nearer the off-topic side, because refusing a real question is the worse mistake for a revision tool. Recheck once the other test questions have been run. |
| Cost visibility | None; print usage; print and confirm | Print the estimate and ask y/N before each answer (command line only), then print the actual tokens and cost | Nothing is spent without a "y". `confirm=True` is only used in `main()`, so the web app can call `generate_answer()` without a prompt. |
| Conversation | Single question; follow-ups with history | Single question | Simpler. Follow-ups would also need the history fed into retrieval. |
| What `generate_answer` returns | Answer text; answer + pages + chunks | A dict: answer, pages, chunks, scores, usage, cost | The web app can show sources, and testing can check retrieval and answer together. |
| Streaming | Stream; wait for the whole answer | Stream on the web page; wait on the command line | The web page shows the words as they arrive, so it feels faster. The command line keeps the simpler version, because answers are short and arrive quickly. |
