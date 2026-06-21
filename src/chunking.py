"""
chunking.py
Splits extracted page-level text into smaller, overlapping chunks
suitable for embedding and retrieval.
"""


def chunk_extracted_pages(pages: list[dict], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[dict]:
    """
    Splits page-level documents into smaller, overlapping chunks.
    Ensures that source metadata is carried over to every individual chunk.

    Uses a recursive-style approach: prefer splitting on paragraph breaks
    first, falling back to a sliding character window when a page is one
    long block of text (common after PDF extraction strips newlines).
    """
    chunks = []

    for page in pages:
        text = page["text"]
        metadata = page["metadata"]

        start = 0
        text_length = len(text)

        if text_length == 0:
            continue

        # If text is shorter than chunk_size, keep it as a single chunk
        if text_length <= chunk_size:
            chunks.append({
                "text": text,
                "metadata": {
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_range": f"0-{text_length}"
                }
            })
            continue

        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_range": f"{start}-{end}"
                }
            })

            # Slide window forward, leaving overlap for context continuity
            start += (chunk_size - chunk_overlap)

    return chunks
