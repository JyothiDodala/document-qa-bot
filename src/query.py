"""
query.py
Core logic for searching the vector database and generating a grounded,
citation-backed answer using Gemini.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import chromadb
import google.generativeai as genai

from config import GEMINI_API_KEY, GENERATION_MODEL, EMBEDDING_MODEL, DB_DIR, COLLECTION_NAME, TOP_K
from embeddings import GeminiEmbeddingFunction

genai.configure(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = (
    "You are a precise document Q&A assistant. "
    "Use ONLY the provided context to answer the user's question. "
    "If the answer cannot be found in the context, say "
    "'I am sorry, but the provided documents do not contain the answer to your question.' "
    "Do not attempt to use your own knowledge to answer. "
    "Cite the sources (filename and page) inline next to facts you mention, "
    "in the format (filename, Page X)."
)


def get_collection():
    """
    Loads the existing persistent ChromaDB collection from disk.
    Raises a helpful error if ingest.py hasn't been run yet.
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    embedding_fn = GeminiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name=EMBEDDING_MODEL,
        task_type="retrieval_query"
    )
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn
        )
    except Exception:
        raise RuntimeError(
            "No vector database found. Run 'python src/ingest.py' first "
            "to index your documents."
        )
    return collection


def query_rag_pipeline(user_query: str, k: int = TOP_K) -> dict:
    """
    Searches the database, builds a grounded prompt, and queries Gemini.
    Returns a dict with the answer, citation list, and raw retrieved context.
    """
    collection = get_collection()

    results = collection.query(
        query_texts=[user_query],
        n_results=k
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return {
            "answer": "I am sorry, but the provided documents do not contain the answer to your question.",
            "citations": [],
            "raw_context": []
        }

    context_blocks = []
    citations = []

    for doc, meta in zip(documents, metadatas):
        source_name = meta.get("source", "unknown")
        page_num = meta.get("page", "?")
        citation_str = f"Source: {source_name}, Page: {page_num}"

        context_blocks.append(f"[{citation_str}]\nContext: {doc}")
        citations.append(citation_str)

    context_payload = "\n\n---\n\n".join(context_blocks)

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"CONTEXT INFORMATION:\n{context_payload}\n\n"
        f"USER QUESTION: {user_query}\n\n"
        f"GROUNDED ANSWER:"
    )

    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)

    return {
        "answer": response.text,
        "citations": citations,
        "raw_context": documents
    }


if __name__ == "__main__":
    # Quick manual test from the command line
    test_query = input("Ask a question about your documents: ")
    result = query_rag_pipeline(test_query)
    print("\n--- ANSWER ---")
    print(result["answer"])
    print("\n--- CITATIONS ---")
    for c in result["citations"]:
        print(f"- {c}")
