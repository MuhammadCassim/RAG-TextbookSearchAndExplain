"""Ingestion: turn the textbook PDF into embedded chunks stored in Chroma.

Run once (or whenever chunking settings change) to build the db/ folder.
"""

import os
import re
import sys

import chromadb
from chromadb.errors import NotFoundError
from langchain_community.document_loaders import PyPDFLoader # reading the PDF, one document per page
from langchain_text_splitters import RecursiveCharacterTextSplitter # chunking
from langchain_openai import OpenAIEmbeddings # converting chunks
from langchain_chroma import Chroma # vector db
from dotenv import load_dotenv

from src import config

load_dotenv()
# Symbols this PDF's fonts turn into private-use characters, and what they really are
PDF_SYMBOL_FIXES = {
    "\uee55": "–",   # en dash, e.g. "Notes 21–40"
    "\uee4e": "(",
    "\uee4f": ")",
    "\uee47": ":",
    "\uee52": "[",   # e.g. "ANSWER R1 [2]"
    "\uee53": "]",
    "\uee6a": "+",   # "C++"
    "\uee6c": "×",   # "10× more compute"
    "\ufb00": "ff",  # the "ff" ligature
}
#1. loading the textbook PDF
def load_documents(pdf_path=config.PDF_PATH):
    """Load the textbook PDF, one document per page"""
    print(f"Loading documents from {pdf_path}...")
    
    # Check if the PDF exists
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"The file {pdf_path} does not exist. Please add the textbook PDF to the data folder.")
    
    # Load the PDF: one document per page, with the page number in its metadata
    loader = PyPDFLoader(str(pdf_path))
    
    documents = loader.load()
    
    if len(documents) == 0:
        raise FileNotFoundError(f"No pages found in {pdf_path}.")
    
   
    for i, doc in enumerate(documents[:2]):  # Show first 2 documents
        print(f"\nDocument {i+1}:")
        print(f"  Page: {doc.metadata['page_label']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")
        print(f"Loaded {len(documents)} pages")

    return documents

# 1b. cleaning the text of each page
def clean_text(text):
    """Fix the PDF's garbled symbols and rejoin words hyphenated across line breaks"""
    for bad, good in PDF_SYMBOL_FIXES.items():
        text = text.replace(bad, good)
    # "imple-\nmentation" -> "implementation"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text

def clean_documents(documents):
    """Clean every page's text in place"""
    print("Cleaning page text...")
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
    return documents
# 2. chunking documents into smaller pieces
def split_documents(documents, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP):
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""]  # prefer line breaks, then sentence ends, then words
    )
    
    chunks = text_splitter.split_documents(documents)
    
    if chunks:
    
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Page: {chunk.metadata['page_label']}")            
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("-" * 50)
        
        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks
# 2b. giving each chunk a stable ID and only the metadata we need
def prepare_chunks(chunks):
    """Keep only page_label in metadata and build IDs like 'p23-c2'"""
    ids = []
    chunks_on_page = {}  # page_label -> how many chunks seen so far on that page
    for chunk in chunks:
        page_label = chunk.metadata["page_label"]
        n = chunks_on_page.get(page_label, 0)
        chunks_on_page[page_label] = n + 1
        ids.append(f"p{page_label}-c{n}")
        chunk.metadata = {"page_label": page_label}
    return chunks, ids

# 2c. estimating the embedding cost before spending anything
def confirm_cost(chunks):
    """Print an estimated token count and cost, and ask before continuing"""
    total_chars = sum(len(chunk.page_content) for chunk in chunks)
    est_tokens = total_chars // 4  # rule of thumb: about 4 characters per token in English
    est_cost = est_tokens / 1_000_000 * config.EMBEDDING_PRICE_PER_1M_TOKENS
    print(f"\nAbout to embed {len(chunks)} chunks: ~{est_tokens:,} tokens, ~${est_cost:.4f}")
    answer = input("Continue? [y/N] ").strip().lower()
    return answer == "y"

#3. creating vector store and persisting it to disk
def create_vector_store(chunks, ids, persist_directory=str(config.DB_DIR)):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")
        
    embedding_model = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    
    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        ids=ids,  # our own IDs (p325-c1) instead of random ones
        embedding=embedding_model,
        collection_name=config.COLLECTION_NAME,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

# helpers for checking and resetting the existing collection
def count_existing_chunks(persist_directory):
    """Return how many chunks the collection holds (0 if it doesn't exist)"""
    client = chromadb.PersistentClient(path=persist_directory)
    try:
        return client.get_collection(config.COLLECTION_NAME).count()
    except NotFoundError:
        return 0

def delete_collection(persist_directory):
    """Delete the collection if it exists, so it can be rebuilt from scratch"""
    client = chromadb.PersistentClient(path=persist_directory)
    try:
        client.delete_collection(config.COLLECTION_NAME)
        print("Deleted the old collection.")
    except NotFoundError:
        pass

def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")
    
    # Stop early if the API key is missing
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    
    # Define paths
    pdf_path = config.PDF_PATH
    persistent_directory = str(config.DB_DIR)
    rebuild = "--rebuild" in sys.argv
    
    # Check if the vector store already has chunks
    existing = count_existing_chunks(persistent_directory)
    if existing > 0 and not rebuild:
        print(f"✅ Vector store already has {existing} chunks. Run with --rebuild to build it again.")
        return
    
    # Step 1: Load documents and clean their text
    documents = load_documents(pdf_path)  
    documents = clean_documents(documents)

    # Step 2: Split into chunks, then give them IDs and trimmed metadata
    chunks = split_documents(documents)
    chunks, ids = prepare_chunks(chunks)
    
    # Ask before spending money on embeddings
    if not confirm_cost(chunks):
        print("Cancelled. Nothing was embedded.")
        return
    
    # Start from an empty collection (removes old chunks, or a half-finished build)
    delete_collection(persistent_directory)
    
    # Step 3: Create vector store
    create_vector_store(chunks, ids, persistent_directory)
    
    print(f"\n✅ Ingestion complete! {count_existing_chunks(persistent_directory)} chunks are now ready for RAG queries.")

if __name__ == "__main__":
    main()