"""
config.py
Centralized configuration and constants for the Document Q&A Bot.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- Model Configuration ---
GENERATION_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/gemini-embedding-001"

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "db")

# --- Chunking Configuration ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# --- Retrieval Configuration ---
TOP_K = 3

# --- ChromaDB Configuration ---
COLLECTION_NAME = "document_knowledge_base"

# --- Safety check ---
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Please create a .env file "
        "(copy .env.example to .env) and add your Gemini API key."
    )
