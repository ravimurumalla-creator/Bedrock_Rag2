# rag_pipeline.py
from typing import List, Tuple
from pathlib import Path

from pypdf import PdfReader
import faiss
import numpy as np
import pickle

from bedrock_client import embed_texts


def extract_pdf_text(pdf_path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned.strip():
            pages.append((i + 1, cleaned))
    return pages


def chunk_text(
    pages: List[Tuple[int, str]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[dict]:
    chunks = []
    chunk_id = 0
    for page_num, text in pages:
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            chunks.append(
                {
                    "id": chunk_id,
                    "page": page_num,
                    "text": chunk_text,
                }
            )
            chunk_id += 1
            start += chunk_size - overlap
    return chunks


class RagIndex:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.metadatas: List[dict] = []

    def add_chunks(self, chunks: List[dict]):
        texts = [c["text"] for c in chunks]
        vectors = embed_texts(texts)
        if self.index.ntotal == 0:
            dim = vectors.shape[1]
            if self.index.d != dim:
                self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)
        self.metadatas.extend(chunks)

    def save(self, index_path: str, meta_path: str):
        faiss.write_index(self.index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadatas, f)

    @classmethod
    def load(cls, index_path: str, meta_path: str):
        index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            metadatas = pickle.load(f)
        obj = cls(index.d)
        obj.index = index
        obj.metadatas = metadatas
        return obj

    def search(self, query: str, k: int = 5):
        q_vec = embed_texts([query])
        scores, idxs = self.index.search(q_vec, k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            meta = self.metadatas[idx]
            results.append(
                {
                    "score": float(score),
                    "page": meta["page"],
                    "text": meta["text"],
                }
            )
        return results