"""
extract.py
Handles document ingestion: scanning the data folder, detecting file types,
and extracting clean, page-tracked text from PDF and DOCX files.
"""

import os
from pypdf import PdfReader
from docx import Document


def extract_pdf_pages(file_path: str) -> list[dict]:
    """
    Extracts text page-by-page from a PDF, tracking page numbers and file source.
    Returns a list of dicts: {"text": ..., "metadata": {"source": ..., "page": ...}}
    """
    extracted_data = []
    file_name = os.path.basename(file_path)

    try:
        reader = PdfReader(file_path)
        for index, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                clean_text = " ".join(text.split())
                extracted_data.append({
                    "text": clean_text,
                    "metadata": {
                        "source": file_name,
                        "page": index + 1
                    }
                })
    except Exception as e:
        print(f"Error reading PDF {file_name}: {e}")

    return extracted_data


def extract_docx_pages(file_path: str) -> list[dict]:
    """
    Extracts text from a DOCX file. Word documents don't have a reliable
    page concept programmatically, so we treat the whole document as a
    single logical "page" (page=1), and rely on chunking afterwards.
    """
    extracted_data = []
    file_name = os.path.basename(file_path)

    try:
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text and para.text.strip():
                full_text.append(para.text.strip())

        # Also pull text out of tables, since factsheets often use them
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    full_text.append(row_text)

        combined_text = " ".join(full_text)
        clean_text = " ".join(combined_text.split())

        if clean_text:
            extracted_data.append({
                "text": clean_text,
                "metadata": {
                    "source": file_name,
                    "page": 1
                }
            })
    except Exception as e:
        print(f"Error reading DOCX {file_name}: {e}")

    return extracted_data


def extract_txt_pages(file_path: str) -> list[dict]:
    """
    Extracts text from a plain .txt file (bonus support, not in the
    original spec but handy for quick testing).
    """
    extracted_data = []
    file_name = os.path.basename(file_path)

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        clean_text = " ".join(content.split())
        if clean_text:
            extracted_data.append({
                "text": clean_text,
                "metadata": {
                    "source": file_name,
                    "page": 1
                }
            })
    except Exception as e:
        print(f"Error reading TXT {file_name}: {e}")

    return extracted_data


def load_documents_from_folder(folder_path: str) -> list[dict]:
    """
    Scans a folder, detects supported file types (.pdf, .docx, .txt),
    and extracts page-tracked text from every file found.
    """
    all_pages = []

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Data folder not found: {folder_path}")

    files = sorted(os.listdir(folder_path))
    if not files:
        print(f"Warning: No files found in {folder_path}")

    for file_name in files:
        file_path = os.path.join(folder_path, file_name)
        ext = file_name.lower().split(".")[-1] if "." in file_name else ""

        if ext == "pdf":
            print(f"Extracting PDF: {file_name}")
            all_pages.extend(extract_pdf_pages(file_path))
        elif ext == "docx":
            print(f"Extracting DOCX: {file_name}")
            all_pages.extend(extract_docx_pages(file_path))
        elif ext == "txt":
            print(f"Extracting TXT: {file_name}")
            all_pages.extend(extract_txt_pages(file_path))
        else:
            print(f"Skipping unsupported file: {file_name}")

    return all_pages
