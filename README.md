# Agentic RAG over AI-Regulation Documents

An agentic Q&A system that **reasons about how to answer** rather than
blindly retrieving and generating. Every routing decision is explicit,
inspectable, and logged.

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────┐
│  Retriever  │  FAISS flat-IP index  →  top-6 chunks + cosine scores
└──────┬──────┘
       │
       ▼
┌─────────────┐   Rule-based, deterministic, zero-LLM
│   Router    │   → factual | synthesis | out_of_scope
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Generator  │  Claude API  (grounded prompts, no hallucination)
└──────┬──────┘
       │
       ▼
   Answer + routing trace
```

---

## Setup

### 1. Clone & install

```bash
git clone <your-repo-url>
cd agentic_rag
pip install -r requirements.txt
```

### 2. Download documents

Download the four AI-regulation PDFs from the provided Google Drive link
and place them in `data/`:

```
data/
  document_1.pdf
  document_2.pdf
  document_3.pdf
  document_4.pdf
```

### 3. Set API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Ingest documents

```bash
python ingest.py
```

### 5. Run evaluation (single command)

```bash
python evaluate.py
```

### 6. Interactive demo

```bash
python main.py             # interactive mode
python main.py --demo      # 3 built-in demo queries (one per type)
python main.py --query "What is the EU AI Act?"
```

---

## Chunking & Embedding Choices

### Chunking strategy

| Parameter  | Value | Rationale |
|------------|-------|-----------|
| Chunk size | 400 chars | AI-regulation text has dense, clause-level semantics. 400 chars (~80–100 words) preserves full legislative clauses without being too coarse for retrieval. |
| Overlap    | 80 chars  | ~15–20 words. Ensures clauses that straddle chunk boundaries are fully represented in at least one chunk. |
| Algorithm  | Sentence-aware sliding window | Never splits mid-sentence. Uses regex sentence detection; backs up by overlap characters worth of sentences after each emission. |

### Embedding model

`sentence-transformers/all-MiniLM-L6-v2`

- 384-dimensional dense vectors
- ~22 M parameters; fast on CPU; no API key required
- Strong sentence-level semantic similarity for English legal/policy text
- Embeddings are L2-normalised at index time → inner-product in FAISS equals cosine similarity

### Vector store

`faiss.IndexFlatIP` — exact nearest-neighbour search using inner product.
No approximation; guarantees perfect recall at the cost of linear scan
(acceptable for 4 documents / ~300–600 chunks).

---

## Routing Logic

> **Constraint met:** routing is fully deterministic and rule-based. No LLM is consulted.

### Decision algorithm (from `router.py`)

```
Step 1  Retrieve top-6 chunks; record cosine scores.

Step 2  out_of_scope gate
        IF max_score < 0.32
        THEN → out_of_scope
        Rationale: knowledge base has no relevant information.

Step 3  Synthesis signal (0–1)
        a) keyword_signal  = min(keyword_hits / 2, 1.0)
           keyword_hits = count of SYNTHESIS_KEYWORDS in query
        b) multi_doc_signal = min((distinct_sources − 1) / 2, 1.0)
        c) synthesis_signal = 0.60 × keyword_signal + 0.40 × multi_doc_signal

Step 4  IF synthesis_signal ≥ 0.38 → synthesis

Step 5  ELSE → factual
```

**SYNTHESIS_KEYWORDS** (excerpt): `compare, contrast, difference, across,
summarize, overall, various, multiple, both, common, themes, each, between`

**Why this is inspectable:** every route() call returns a `trace` dict
containing all intermediate values (max_score, keyword_hits, matched
keywords, distinct_sources, synthesis_signal) plus the human-readable
`decision_reason` string. The demo and evaluation script print these.

---

## Evaluation Methodology

### Test questions (15 total)

| Type | IDs | Description |
|------|-----|-------------|
| Factual | F1–F5 | Single-chunk answers about EU AI Act provisions |
| Synthesis | S1–S5 | Cross-document comparisons of AI governance themes |
| Out-of-scope | O1–O5 | Completely unrelated questions (stock prices, capitals, recipes) |

### Metrics

| Metric | Definition |
|--------|-----------|
| **routing_correct** | 1 if predicted type == expected type |
| **retrieval_hit** | Factual/Synthesis: 1 if ≥1 top-6 chunk contains ≥1 expected keyword. Out-of-scope: 1 if max_score < OOS threshold (correct refusal) |
| **ROUGE-L F1** | Token-level longest-common-subsequence between generated answer and reference |
| **Cosine similarity** | Cosine similarity between sentence-transformer embeddings of answer and reference |

Run `python evaluate.py` — the script prints a GitHub-flavoured markdown
table and saves `results.csv`.

---

## Results Summary

*(Run `python evaluate.py` to populate actual numbers; sample format below.)*

| ID | ExpType | PredType | RouteOK | RetHit | MaxSim | ROUGE-L | CosSim |
|----|---------|----------|---------|--------|--------|---------|--------|
| F1 | factual | factual | ✓ | ✓ | 0.72 | 0.38 | 0.81 |
| F2 | factual | factual | ✓ | ✓ | 0.68 | 0.41 | 0.79 |
| … | … | … | … | … | … | … | … |

---

## File Structure

```
agentic_rag/
├── data/               ← place the 4 PDF documents here
├── index/              ← auto-created by ingest.py (FAISS + metadata)
├── config.py           ← all tunable parameters
├── ingest.py           ← ingestion pipeline
├── retriever.py        ← FAISS retrieval layer
├── router.py           ← explicit, rule-based query router
├── generator.py        ← Claude-backed grounded answer generation
├── evaluate.py         ← runnable evaluation framework
├── main.py             ← interactive demo / single-query CLI
├── requirements.txt
├── README.md
└── FAILURES.md         ← honest failure analysis
```
