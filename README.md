# Document Q&A Bot (RAG-based)

A Retrieval-Augmented Generation (RAG) system that answers questions strictly from a custom set of documents (PDF, DOCX, TXT), with inline source citations and protection against hallucination.

Built as part of the BookExpert AI Engineering Internship assignment.

## How It Works

1. **Ingestion** (`src/ingest.py`): Reads all documents in `/data`, extracts text page-by-page (tracking source filename + page number), splits the text into overlapping chunks, generates embeddings using Google's `text-embedding-004` model, and stores everything in a local, persistent ChromaDB vector store.
2. **Query** (`src/query.py`): Takes a user's question, embeds it with the same model, retrieves the top-k most semantically similar chunks from ChromaDB, and builds a strict grounding prompt instructing Gemini to answer **only** from the retrieved context — citing the source filename and page for every fact.
3. **Interface** (`src/main.py`): A Streamlit chat UI (with a CLI fallback) for asking questions interactively.

```
Custom Documents (PDF/DOCX/TXT)
        |
        v
  Text Extraction --> Chunking --> Embeddings --> ChromaDB (persisted to /db)
                                                        |
User Question --> Embed Query --> Similarity Search ----+
                                                        |
                                                        v
                                          Grounded Prompt + Context
                                                        |
                                                        v
                                          Gemini 2.5 Flash --> Answer + Citations
```

## Tech Stack

- **Python 3.11+**
- **pypdf** — PDF text extraction
- **python-docx** — Word document parsing
- **chromadb** — local, disk-persistent vector database
- **google-generativeai** — Gemini for embeddings (`text-embedding-004`) and generation (`gemini-2.5-flash-preview-09-2025`)
- **streamlit** — interactive web UI
- **python-dotenv** — secure API key management

## Setup Instructions

### 1. Clone and enter the project
```bash
git clone <your-repo-url>
cd document-qa-bot
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key
Copy the example env file and paste in your key (get one free at https://aistudio.google.com/apikey):
```bash
cp .env.example .env
```
Then edit `.env`:
```
GEMINI_API_KEY=your_actual_key_here
```

### 5. Add your documents
Place 4-5 PDF/DOCX/TXT files into the `/data` folder. Two sample files are included to get you started (`rag_primer.txt` and `factsheet.docx`) — feel free to replace them with your own.

### 6. Run ingestion (index your documents)
```bash
python src/ingest.py
```
This only needs to be run once, or whenever you change the documents in `/data`.

### 7. Launch the Q&A bot

**Web UI (recommended):**
```bash
streamlit run src/main.py
```

**Or command-line mode:**
```bash
python src/main.py
```

## Project Structure

```
document-qa-bot/
├── .env                  # Your private API key (not committed to git)
├── .env.example          # Template for .env
├── .gitignore
├── README.md
├── requirements.txt
├── data/                 # Source documents
│   ├── rag_primer.txt
│   └── factsheet.docx
├── db/                   # Persistent ChromaDB store (auto-generated)
└── src/
    ├── __init__.py
    ├── config.py          # Constants and configuration
    ├── extract.py          # PDF/DOCX/TXT text extraction
    ├── chunking.py         # Recursive-style text chunking
    ├── ingest.py            # Ingestion pipeline (extract -> chunk -> embed -> store)
    ├── query.py             # Retrieval + grounded generation
    └── main.py              # Streamlit UI / CLI entry point
```

## Key Design Decisions

- **Hallucination prevention**: The system prompt explicitly restricts Gemini to only use retrieved context, with a fallback message when the answer isn't found in the documents.
- **Citations**: Every retrieved chunk carries its source filename and page number as metadata, which is surfaced both in the prompt (so Gemini cites it) and separately in the UI (so users can verify it directly).
- **Chunking**: 1000-character chunks with 200-character overlap balance context retention against retrieval precision.
- **Separation of concerns**: Ingestion and querying are fully separate scripts/processes — embeddings are only generated once at ingest time, not on every query.

## Known Limitations / Future Improvements

- DOCX files are currently treated as a single logical page (Word documents don't have a reliable programmatic page concept); page-level granularity is only available for PDFs.
- No automatic re-indexing on file changes — `ingest.py` must be re-run manually after adding/removing documents.
- No relevance-score thresholding yet — all top-k results are used regardless of similarity score, which could be added to filter out weak matches on out-of-scope questions.
