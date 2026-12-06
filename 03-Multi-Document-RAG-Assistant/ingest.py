# ingest.py
from pathlib import Path
from preprocessing import extract_pdf_pages, create_chunks
from vector_store import build_index, save_index

pages = [p for pdf in sorted(Path("data").glob("*.pdf")) for p in extract_pdf_pages(pdf)]
chunks = create_chunks(pages)
save_index(build_index(chunks), chunks)
print(len(chunks))