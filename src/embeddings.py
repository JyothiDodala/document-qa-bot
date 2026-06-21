"""
embeddings.py
A custom ChromaDB-compatible embedding function that calls the Gemini
embedding API directly via google.generativeai.
"""

import time
import google.generativeai as genai
from chromadb.api.types import Documents, Embeddings


class GeminiEmbeddingFunction:
    def __init__(self, api_key: str, model_name: str = "models/text-embedding-004", task_type: str = "retrieval_document"):
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.task_type = task_type

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            embeddings.append(self._embed_with_retry(text, task_type=self.task_type))
        return embeddings

    def embed_query(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            embeddings.append(self._embed_with_retry(text, task_type="retrieval_query"))
        return embeddings

    def embed_documents(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            embeddings.append(self._embed_with_retry(text, task_type="retrieval_document"))
        return embeddings

    def _embed_with_retry(self, text: str, task_type: str = None, retries: int = 3, delay: float = 2.0):
        last_error = None
        effective_task_type = task_type or self.task_type
        for attempt in range(retries):
            try:
                result = genai.embed_content(
                    model=self.model_name,
                    content=text,
                    task_type=effective_task_type
                )
                return result["embedding"]
            except Exception as e:
                last_error = e
                if attempt < retries - 1:
                    time.sleep(delay)
        raise RuntimeError(f"Failed to embed text after {retries} attempts: {last_error}")

    def name(self) -> str:
        return "gemini_embedding_function"
