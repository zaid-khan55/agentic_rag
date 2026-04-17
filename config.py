"""
config.py — Central configuration for the Agentic RAG system.
All tunable parameters are defined here for transparency and reproducibility.
"""
 
import os
from pathlib import Path
from dotenv import load_dotenv
 
load_dotenv()  # loads .env file from current directory
 
# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
INDEX_DIR  = BASE_DIR / "index"
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE  = INDEX_DIR / "metadata.json"
 
# ── Embedding Model ────────────────────────────────────────────────────────
# all-MiniLM-L6-v2: 384-dim, ~22 M params, free, no API key, fast on CPU.
# Chosen because AI-regulation text is English prose; this model handles
# sentence-level semantics well within the domain.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384
 
# ── Chunking ───────────────────────────────────────────────────────────────
# Chunk size  : 400 characters (~80–100 words per chunk).
#   Rationale : AI-regulation documents contain dense, self-contained
#               clauses.  400 chars is large enough to preserve semantic
#               context yet small enough for precise retrieval.
# Overlap     : 80 characters (~15–20 words).
#   Rationale : Prevents information loss at chunk boundaries — a clause
#               that straddles two chunks remains fully represented.
# Strategy    : Sentence-aware sliding window — never split mid-sentence.
CHUNK_SIZE    = 400   # characters
CHUNK_OVERLAP = 80    # characters
 
# ── Retrieval ──────────────────────────────────────────────────────────────
TOP_K = 6   # chunks to retrieve before routing decision
 
# ── Router Thresholds (explicit, inspectable) ──────────────────────────────
# OUT_OF_SCOPE_THRESHOLD : cosine similarity below which we consider the
#                          knowledge base to lack relevant information.
# SYNTHESIS_THRESHOLD    : combined keyword + multi-doc signal above which
#                          we classify a query as requiring synthesis.
OUT_OF_SCOPE_THRESHOLD = 0.32
SYNTHESIS_THRESHOLD    = 0.38
 
# Synthesis keyword set — queries containing ≥1 of these words/phrases are
# candidates for the synthesis routing branch.
SYNTHESIS_KEYWORDS = [
    "compare", "contrast", "difference", "differences", "similar",
    "similarities", "across", "between", "summarize", "summary",
    "overall", "various", "multiple", "both", "all", "each",
    "common", "themes", "approaches", "how do", "what are the",
    "in general", "tend to", "collectively",
]
 
# ── Generation ─────────────────────────────────────────────────────────────
# Using Groq (free tier) with llama-3.3-70b-versatile
GROQ_MODEL  = "llama-3.3-70b-versatile"
MAX_TOKENS  = 512
 
# ── Evaluation ─────────────────────────────────────────────────────────────
RESULTS_CSV = BASE_DIR / "results.csv"
 
# ── API ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
 