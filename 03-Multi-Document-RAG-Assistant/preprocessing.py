# preprocessing.py
import re
import fitz
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_pdf_pages(pdf_path):
    pdf_path = Path(pdf_path)
    match = re.search(r"fy(\d{4})", pdf_path.stem.lower())
    if not match:
        raise ValueError(f"Rename file to include fyYYYY: {pdf_path.name}")
    year = int(match.group(1))
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if len(text) >= 50:
                pages.append({"text": text, "source": pdf_path.name, "fiscal_year": year, "page": i})
    return pages

def create_chunks(pages, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for p in pages:
        for j, text in enumerate(splitter.split_text(p["text"])):
            chunks.append({**p, "text": text, "chunk_id": f'{p["source"]}_p{p["page"]}_c{j}'})
    return chunks