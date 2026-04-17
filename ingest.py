"""
ingest.py — Document ingestion pipeline.
 
Steps:
  1. Load PDFs / .txt files from data/
  2. Sentence-aware sliding-window chunking
  3. Embed chunks with sentence-transformers
  4. Build & persist a FAISS flat-L2 index
  5. Persist chunk metadata (text, source, chunk_id) as JSON
 
Run:
    python ingest.py
"""
 
from __future__ import annotations
 
import json
import re
import sys
from pathlib import Path
from typing import List, Dict
 
import faiss
import numpy as np
import pdfplumber
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
 
import config
 
 
# ── Text extraction ─────────────────────────────────────────────────────────
 
def extract_text_from_pdf(path: Path) -> str:
    """Extract all text from a PDF using pdfplumber."""
    text_parts: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            raw = page.extract_text()
            if raw:
                text_parts.append(raw)
    return "\n".join(text_parts)
 
 
def extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
 
 
def load_documents(data_dir: Path) -> List[Dict]:
    """
    Load all .pdf and .txt files from data_dir.
    Returns list of {"source": filename, "text": full_text}.
    """
    docs: List[Dict] = []
    supported = {".pdf", ".txt"}
    files = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in supported)
 
    if not files:
        print(f"[ERROR] No .pdf or .txt files found in '{data_dir}'. "
              "Download the 4 AI-regulation documents and place them there.")
        sys.exit(1)
 
    for f in files:
        print(f"  Loading: {f.name}")
        if f.suffix.lower() == ".pdf":
            text = extract_text_from_pdf(f)
        else:
            text = extract_text_from_txt(f)
        docs.append({"source": f.name, "text": text})
 
    return docs
 
 
# ── Chunking ────────────────────────────────────────────────────────────────
 
def split_into_sentences(text: str) -> List[str]:
    """
    Naive sentence splitter: split on . ! ? followed by whitespace/end,
    keeping the delimiter attached so reconstruction is lossless.
    """
    pattern = r'(?<=[.!?])\s+'
    parts = re.split(pattern, text)
    # Collapse whitespace artefacts from PDF extraction
    return [p.strip() for p in parts if p.strip()]
 
 
def chunk_text(text: str, source: str, chunk_size: int, overlap: int) -> List[Dict]:
    """
    Sentence-aware sliding-window chunking.
 
    Algorithm:
      - Accumulate sentences until adding the next would exceed chunk_size.
      - Emit the accumulated chunk.
      - Back up by `overlap` characters worth of sentences (overlap window).
 
    This guarantees:
      * No mid-sentence splits.
      * Boundary sentences appear in both adjacent chunks (overlap).
    """
    sentences = split_into_sentences(text)
    chunks: List[Dict] = []
    chunk_id = 0
    i = 0
 
    while i < len(sentences):
        start_i = i          # remember where this chunk began
        current: List[str] = []
        current_len = 0
 
        # Build chunk
        while i < len(sentences):
            s = sentences[i]
            if current_len + len(s) + 1 > chunk_size and current:
                break
            current.append(s)
            current_len += len(s) + 1
            i += 1
 
        # Safety: if nothing was consumed (sentence > chunk_size), force advance
        if i == start_i:
            current.append(sentences[i])
            i += 1
 
        chunk_text_str = " ".join(current).strip()
        if chunk_text_str:
            chunks.append({
                "chunk_id": f"{source}_{chunk_id}",
                "source":   source,
                "text":     chunk_text_str,
            })
            chunk_id += 1
 
        # Overlap: step back by sentences, but never back past start_i + 1
        # (guarantees i always advances by at least 1 vs previous iteration)
        backed_up = 0
        while i > start_i + 1 and backed_up < overlap:
            i -= 1
            backed_up += len(sentences[i]) + 1
 
    return chunks
 
 
def chunk_all_documents(docs: List[Dict]) -> List[Dict]:
    all_chunks: List[Dict] = []
    for doc in docs:
        chunks = chunk_text(
            doc["text"],
            doc["source"],
            config.CHUNK_SIZE,
            config.CHUNK_OVERLAP,
        )
        all_chunks.extend(chunks)
    return all_chunks
 
 
# ── Embedding & Indexing ────────────────────────────────────────────────────
 
def embed_chunks(chunks: List[Dict], model: SentenceTransformer) -> np.ndarray:
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via inner product
    )
    return embeddings.astype("float32")
 
 
def build_and_save_index(embeddings: np.ndarray, chunks: List[Dict]) -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
 
    # FlatIP index: exact nearest-neighbour search using inner product.
    # Because embeddings are L2-normalised, IP == cosine similarity.
    index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
    index.add(embeddings)
 
    faiss.write_index(index, str(config.INDEX_FILE))
    print(f"  FAISS index saved → {config.INDEX_FILE}  ({index.ntotal} vectors)")
 
    # Strip embeddings from metadata (not needed at query time)
    meta = [{"chunk_id": c["chunk_id"], "source": c["source"], "text": c["text"]}
            for c in chunks]
    with open(config.META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"  Metadata saved    → {config.META_FILE}  ({len(meta)} chunks)")
 
 
# ── Main ─────────────────────────────────────────────────────────────────────
 
def main() -> None:
    print("=" * 60)
    print("Agentic RAG — Ingestion Pipeline")
    print("=" * 60)
 
    print("\n[1/4] Loading documents …")
    docs = load_documents(config.DATA_DIR)
    print(f"  Loaded {len(docs)} document(s).")
 
    print("\n[2/4] Chunking …")
    chunks = chunk_all_documents(docs)
    print(f"  Created {len(chunks)} chunks  "
          f"(size≈{config.CHUNK_SIZE} chars, overlap={config.CHUNK_OVERLAP} chars).")
    # Per-document breakdown
    from collections import Counter
    counts = Counter(c["source"] for c in chunks)
    for src, n in sorted(counts.items()):
        print(f"    {src}: {n} chunks")
 
    print("\n[3/4] Embedding …")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    embeddings = embed_chunks(chunks, model)
 
    print("\n[4/4] Building FAISS index …")
    build_and_save_index(embeddings, chunks)
 
    print("\n✓ Ingestion complete.")
 
 
if __name__ == "__main__":
    main()