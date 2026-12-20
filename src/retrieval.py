"""Retrieval: find the textbook chunks most relevant to a question.

Try it from the project folder:  python -m src.retrieval "What is regression testing?"
"""

import sys

from langchain_chroma import Chroma # vector db
from langchain_openai import OpenAIEmbeddings # converting the question to a vector
from dotenv import load_dotenv

from src import config

load_dotenv()

# 1. opening the vector store that ingestion built
def load_vector_store(persist_directory=str(config.DB_DIR)):
    """Open the persisted Chroma collection for searching"""
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL) # nb same model as in ingestion.py

    db = Chroma(
        collection_name=config.COLLECTION_NAME, # without this, Chroma opens an empty default collection
        persist_directory=persist_directory,
        embedding_function=embedding_model,
    ) # cosine was set when ingestion created the collection, so it doesn't need repeating here

    chunk_count = len(db.get(include=[])["ids"])
    if chunk_count == 0:
        raise RuntimeError("The vector store is empty. Run: python -m src.ingestion")

    return db

# 2. searching for the chunks closest to the question
def retrieve(db, question, k=config.TOP_K):
    """Return the k most similar chunks as (document, score) pairs, best first.

    The score is cosine similarity: 1 = identical meaning, lower = less related.
    """
    return db.similarity_search_with_relevance_scores(question, k=k)

# 3. showing the results
def print_results(question, results):
    """Print each retrieved chunk with its page and score"""
    print(f"User Query: {question}")
    print("--- Context ---")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\nDocument {i}  (page {doc.metadata['page_label']}, score {score:.3f}):")
        print(doc.page_content)

def main():
    """Retrieve chunks for a question typed after the command"""
    question = " ".join(sys.argv[1:])
    if not question:
        sys.exit('Usage: python -m src.retrieval "your question"')

    db = load_vector_store()
    results = retrieve(db, question)
    print_results(question, results)

if __name__ == "__main__":
    main()