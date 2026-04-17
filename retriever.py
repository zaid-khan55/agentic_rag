"""
retriever.py — Vector-store retrieval layer.

Loads the FAISS index and metadata produced by ingest.py, then answers
top-k nearest-neighbour queries.  Returns cosine similarity scores
(because embeddings were L2-normalised at index time, inner-product == cosine).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


class Retriever:
    """
    Wraps the FAISS index for semantic chunk retrieval.

    Usage:
        retriever = Retriever()
        results   = retriever.retrieve("What is the EU AI Act?", top_k=5)
        # results → [{"chunk_id": ..., "source": ..., "text": ..., "score": 0.72}, ...]
    """

    def __init__(self) -> None:
        if not config.INDEX_FILE.exists() or not config.META_FILE.exists():
            raise FileNotFoundError(
                "Index not found. Run `python ingest.py` first."
            )
        self._index: faiss.Index = faiss.read_index(str(config.INDEX_FILE))
        with open(config.META_FILE, encoding="utf-8") as f:
            self._meta: List[Dict] = json.load(f)
        self._model = SentenceTransformer(config.EMBEDDING_MODEL)
        print(f"[Retriever] Loaded index with {self._index.ntotal} vectors "
              f"({len(self._meta)} chunks).")

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> List[Dict]:
        """
        Embed query and return top-k chunks with cosine similarity scores.

        Returns:
            List of dicts sorted descending by score:
            [{"chunk_id", "source", "text", "score"}, ...]
        """
        vec = self._model.encode(
            [query],
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self._index.search(vec, min(top_k, self._index.ntotal))

        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self._meta[idx])
            chunk["score"] = float(score)
            results.append(chunk)

        return results

    @property
    def total_chunks(self) -> int:
        return self._index.ntotal
