"""Central settings for the RAG app. Placeholder values: decide each one and log it in planning/decision_log.md."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "CSC3003S_Advanced_Software_Development_Textbook.pdf"
DB_DIR = PROJECT_ROOT / "db"
PROMPT_PATH = PROJECT_ROOT / "src" / "prompt.txt"
COLLECTION_NAME = "textbook"

# Models
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_PRICE_PER_1M_TOKENS = 0.02 #est 
CHAT_MODEL = "gpt-5.6-luna"
CHAT_REASONING_EFFORT = "none"  # no thinking step; needed for temperature to apply
CHAT_TEMPERATURE = 0
CHAT_MAX_TOKENS = 500           # longest answer allowed, in tokens
CHAT_PRICE_INPUT_PER_1M_TOKENS = 0.20   # USD; check OpenAI's pricing page
CHAT_PRICE_OUTPUT_PER_1M_TOKENS = 1.20  # USD
# Chunking
CHUNK_SIZE = 1000     # characters
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = 5  # chunks returned per question
RELEVANCE_THRESHOLD = None  # TODO: set from your off-topic retrieval test; below this, the model isn't called