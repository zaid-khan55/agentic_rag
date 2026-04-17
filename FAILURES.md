# Failure Analysis

This document honestly identifies at least three cases where the system
underperforms, explains the root cause, and proposes concrete remedies.

---

## Failure 1 — Synthesis queries misrouted as factual when synthesis keywords are absent

### Description

A query such as:
> *"How do the four documents address algorithmic accountability?"*

may be routed as **factual** rather than **synthesis**, because it uses
none of the explicit `SYNTHESIS_KEYWORDS` (compare, contrast, across, …).
Despite requiring cross-document reasoning, the keyword signal is 0 and
the routing logic falls through to the factual branch.

### Root cause

The keyword-based component of `synthesis_signal` relies on a manually
curated keyword list.  Natural-language paraphrases of synthesis intent
that avoid those exact words will produce a zero keyword score.  Even if
the multi-doc signal fires (because top-k chunks come from multiple
sources), it alone (weight 0.40) may not push `synthesis_signal` above
`SYNTHESIS_THRESHOLD = 0.38`.

### Proposed fix

1. **Expand keyword set** with synonym groups (e.g., "summarise",
   "overview", "aggregate", "in general", "collectively", "together").
2. **Raise multi-doc weight** from 0.40 → 0.55 so that retrieving chunks
   from 2+ documents is itself a stronger synthesis signal.
3. **Sentence-transformer intent classifier** (trained on a small labelled
   set of ~50 factual vs synthesis questions) as a secondary signal — still
   inspectable because the cosine distance to class centroids is logged.

---

## Failure 2 — Borderline out-of-scope queries are answered with hallucinated confidence

### Description

A query such as:
> *"What is the EU AI Act's position on quantum computing?"*

may retrieve chunks that mention "computing" or "technology" with a
similarity score just above `OUT_OF_SCOPE_THRESHOLD = 0.32`.  The system
routes this as **factual** and generates an answer that sounds authoritative
but is extrapolated rather than grounded.

### Root cause

The out-of-scope threshold was tuned to reject clearly unrelated queries
(stock prices, geography).  It does not catch **topically adjacent but
informationally absent** queries — cases where the documents discuss a
related domain but not the specific concept asked about.  The generator
prompt says *"if excerpts do not contain enough information, say so"* but
the instruction is underspecified; Claude may partially comply.

### Proposed fix

1. **Raise the out-of-scope threshold** to ~0.37–0.40 and add a
   **coverage score**: after retrieval, check whether the top-1 chunk
   contains all major noun phrases from the query.  If coverage < 0.5 →
   out_of_scope.
2. **Stricter generator prompt** with an explicit negative example:
   *"If none of the excerpts directly address the query, output exactly:
   'I cannot answer this from the provided documents.' Do not add
   speculative sentences."*
3. Add a **post-generation hallucination check**: embed the answer and
   each retrieved chunk; if mean cosine similarity < 0.40, flag the answer
   as potentially unsupported.

---

## Failure 3 — Contradictory information across documents handled inconsistently

### Description

The four documents are intentionally imperfect and may contain partially
contradictory claims (e.g., different definitions of "high-risk" or
different penalty thresholds).  When both contradictory chunks appear in
the top-5 for a synthesis query, the generator sometimes picks one without
acknowledging the contradiction.

### Root cause

The synthesis generation prompt says *"note contradictions"*, but this
relies on Claude spontaneously detecting and flagging them.  If the
contradictory sentences are phrased differently (paraphrases rather than
direct contradictions), the model may not recognise the conflict.

### Proposed fix

1. **Explicit contradiction detection step** before generation: compute
   pairwise cosine similarity between top-5 chunks' embeddings.  Pairs
   with similarity 0.55–0.75 (semantically related but not identical) and
   different source documents are flagged as *potentially contradictory*.
   Pass a list of these flagged pairs to the generator.
2. **Modified synthesis prompt**: *"The following pairs of excerpts may
   contain conflicting information: {contradictory_pairs}.  Explicitly
   compare and reconcile these before drawing conclusions."*
3. **Structured output** for synthesis answers: require JSON with fields
   `agreements`, `contradictions`, `synthesised_conclusion` — makes it
   impossible to silently ignore conflicts.

---

## Additional Limitations (not full failures but worth noting)

| Limitation | Impact | Mitigation |
|------------|--------|-----------|
| Sentence splitter is regex-based | Abbreviations (e.g., "Art. 5") cause spurious splits | Use spaCy sentencizer |
| FAISS flat index scales linearly | Fine for 4 docs; slow for 400+ | Switch to IndexIVFFlat with nlist=100 |
| ROUGE-L only measures token overlap | Paraphrased correct answers score low | Add BERTScore or embedding-based similarity |
| evaluation.py expected_keywords are manually curated | Keyword list may not match actual document vocabulary | Run ingest first and extract TF-IDF keywords per topic |
