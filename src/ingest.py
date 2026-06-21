"""
ingest.py
Pipeline script: reads documents from /data, extracts text, chunks it,
generates embeddings, and persists everything to a local ChromaDB store.

Run this once (or whenever you add/change documents in /data):
    python src/ingest.py
"""

import sys
import os

# Allow running as `python src/ingest.py` from project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import chromadb
from tqdm import tqdm

from config import GEMINI_API_KEY, EMBEDDING_MODEL, DATA_DIR, DB_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from extract import load_documents_from_folder
from chunking import chunk_extracted_pages
from embeddings import GeminiEmbeddingFunction


def save_to_vector_db(chunks: list[dict], db_path: str = DB_DIR):
    """
    Embeds text chunks and saves them into a persistent disk-based ChromaDB.
    """
    if not chunks:
        print("No chunks to index. Did you add documents to the /data folder?")
        return

    client = chromadb.PersistentClient(path=db_path)

    embedding_fn = GeminiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name=EMBEDDING_MODEL,
        task_type="retrieval_document"
    )

    # Drop any existing collection so re-running ingest.py doesn't duplicate data
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print("Cleared previous collection for a fresh re-index.")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [f"id_{i}" for i in range(len(chunks))]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    # ChromaDB has a practical batch limit; embed/add in batches with a progress bar
    batch_size = 50
    for i in tqdm(range(0, len(documents), batch_size), desc="Embedding & indexing"):
        batch_ids = ids[i:i + batch_size]
        batch_docs = documents[i:i + batch_size]
        batch_meta = metadatas[i:i + batch_size]
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta
        )

    print(f"\nSuccessfully indexed {len(chunks)} chunks in the vector database at '{db_path}'.")


def run_ingestion():
    print(f"Scanning documents in: {DATA_DIR}")
    pages = load_documents_from_folder(DATA_DIR)
    print(f"Extracted {len(pages)} page(s)/section(s) of text.")

    chunks = chunk_extracted_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunk(s) with size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}.")

    save_to_vector_db(chunks, db_path=DB_DIR)


if __name__ == "__main__":
    run_ingestion()
