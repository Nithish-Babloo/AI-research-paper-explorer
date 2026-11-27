"""Session-local vector store for uploaded research papers."""
import hashlib
import numpy as np

import config
import llm
from pdf_loader import read_pdf, chunk_pages


class PaperStore:
    def __init__(self):
        self.papers: dict[str, dict] = {}

    def add_paper(self, filename: str, file) -> str:
        pages = read_pdf(file)
        if not pages:
            raise ValueError(f"No selectable text found in {filename}. It may be scanned; OCR is needed.")
        chunks = chunk_pages(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if not chunks:
            raise ValueError(f"Could not create useful text chunks from {filename}.")

        content_fingerprint = hashlib.sha256(
            "\n".join(text for _, text in pages).encode("utf-8")
        ).hexdigest()
        pid = content_fingerprint[:12]
        if pid in self.papers:
            return pid

        embeddings = llm.embed([chunk["text"] for chunk in chunks])
        self.papers[pid] = {
            "id": pid,
            "filename": filename,
            "chunks": chunks,
            "embeddings": embeddings,
            "info": None,
        }
        return pid

    def retrieve(self, pid: str, query: str, k: int = config.TOP_K) -> list[dict]:
        paper = self.papers[pid]
        if not paper["chunks"]:
            return []
        query_vector = llm.embed([query], query=True)[0]
        scores = paper["embeddings"] @ query_vector
        count = min(max(int(k), 1), len(scores))
        top_indices = np.argsort(-scores)[:count]
        return [
            paper["chunks"][int(index)] | {"score": float(scores[index]), "idx": int(index)}
            for index in top_indices
        ]

    def retrieve_multi(self, pid: str, queries: list[str], k: int = config.TOP_K) -> list[dict]:
        """Union retrieved chunks, remove duplicates, and return document order."""
        seen, output = set(), []
        for query in queries:
            for chunk in self.retrieve(pid, query, k):
                if chunk["idx"] not in seen:
                    seen.add(chunk["idx"])
                    output.append(chunk)
        return sorted(output, key=lambda chunk: chunk["idx"])

    def remove(self, pid: str):
        self.papers.pop(pid, None)

    def label(self, pid: str) -> str:
        paper = self.papers[pid]
        title = (paper.get("info") or {}).get("title")
        return title if isinstance(title, str) and title.strip() else paper["filename"]
