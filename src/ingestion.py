"""Ingestion: turn the textbook PDF into embedded chunks stored in Chroma.

Run once (or whenever chunking settings change) to build the db/ folder.
"""

# TODO: load the PDF page by page (pypdf), keeping each page's number
# TODO: split the text into chunks (CHUNK_SIZE / CHUNK_OVERLAP), tagging each chunk with its page number(s)
# TODO: embed the chunks with EMBEDDING_MODEL (OpenAI), in batches
# TODO: store chunks, embeddings and page metadata in a persistent Chroma collection in DB_DIR
