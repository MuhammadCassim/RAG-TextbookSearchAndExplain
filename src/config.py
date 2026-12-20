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
CHAT_MODEL = None  # TODO: choose the cheapest current OpenAI chat model

# Chunking
CHUNK_SIZE = 1000     # characters
CHUNK_OVERLAP = 150

# Retrieval
TOP_K = None  # TODO: decide how many chunks to retrieve per question
