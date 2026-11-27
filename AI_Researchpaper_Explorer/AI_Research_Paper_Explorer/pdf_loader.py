"""PDF reading and page-preserving chunking."""
from pypdf import PdfReader


def read_pdf(file) -> list[tuple[int, str]]:
    """Return (1-based page number, extracted text) for a path or file-like PDF."""
    reader = PdfReader(file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("\x00", " ").strip()
        if text:
            pages.append((page_number, text))
    return pages


def chunk_pages(pages, size: int, overlap: int) -> list[dict]:
    """Split each page into overlapping chunks while preserving page numbers."""
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be >= 0 and smaller than chunk size.")

    chunks = []
    step = size - overlap
    for page_number, text in pages:
        for start in range(0, len(text), step):
            piece = text[start:start + size].strip()
            if len(piece) > 80:
                chunks.append({"page": int(page_number), "text": piece})
    return chunks
