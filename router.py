"""
router.py — Explicit, inspectable query router.

The router classifies each query into one of three types:
  • factual      — answer exists directly in one document chunk
  • synthesis    — answer requires combining info from multiple chunks / docs
  • out_of_scope — documents do not contain enough relevant information

Routing is fully deterministic and rule-based.  No LLM is involved.
Every decision is accompanied by a detailed trace dictionary so the
reasoning can be inspected and logged.

Decision algorithm
──────────────────
Step 1  Retrieve top-k chunks with cosine similarity scores.
Step 2  If max_score < OUT_OF_SCOPE_THRESHOLD  →  out_of_scope
        Rationale: the knowledge base simply does not have relevant info.

Step 3  Compute synthesis_signal (0–1):
          a) keyword_signal  = min(keyword_hits / KEYWORD_HIT_TARGET, 1.0)
             where keyword_hits = number of SYNTHESIS_KEYWORDS found in query
          b) multi_doc_signal = min((distinct_sources - 1) / 2, 1.0)
             where distinct_sources = number of different source docs in top-k
          c) synthesis_signal = 0.60 * keyword_signal + 0.40 * multi_doc_signal

Step 4  If synthesis_signal ≥ SYNTHESIS_THRESHOLD  →  synthesis
Step 5  Otherwise                                  →  factual
"""

from __future__ import annotations

from typing import List, Dict, Tuple

import config

# Minimum keyword hits before keyword_signal reaches its maximum contribution
KEYWORD_HIT_TARGET = 2


class QueryRouter:
    """
    Explicit, rule-based query router.

    All thresholds and the full decision trace are exposed as attributes
    after each call to :meth:`route` so callers can log / inspect them.
    """

    def __init__(
        self,
        out_of_scope_threshold: float = config.OUT_OF_SCOPE_THRESHOLD,
        synthesis_threshold: float    = config.SYNTHESIS_THRESHOLD,
    ) -> None:
        self.out_of_scope_threshold = out_of_scope_threshold
        self.synthesis_threshold    = synthesis_threshold

    # ── Public API ──────────────────────────────────────────────────────────

    def route(
        self,
        query: str,
        retrieved_chunks: List[Dict],
    ) -> Tuple[str, Dict]:
        """
        Classify *query* given already-retrieved chunks.

        Parameters
        ----------
        query            : the user's natural-language question
        retrieved_chunks : output from Retriever.retrieve()

        Returns
        -------
        (query_type, trace)
          query_type : "factual" | "synthesis" | "out_of_scope"
          trace      : dict explaining every intermediate value
        """
        trace: Dict = {
            "query":                 query,
            "num_chunks_considered": len(retrieved_chunks),
        }

        # ── Step 1: gather scores ────────────────────────────────────────
        scores = [c["score"] for c in retrieved_chunks]
        max_score = max(scores) if scores else 0.0
        avg_score = sum(scores) / len(scores) if scores else 0.0
        trace["max_similarity"]     = round(max_score, 4)
        trace["avg_similarity"]     = round(avg_score, 4)
        trace["oos_threshold"]      = self.out_of_scope_threshold

        # ── Step 2: out-of-scope gate ────────────────────────────────────
        if max_score < self.out_of_scope_threshold:
            trace["decision"]         = "out_of_scope"
            trace["decision_reason"]  = (
                f"max_similarity ({max_score:.4f}) < "
                f"out_of_scope_threshold ({self.out_of_scope_threshold})"
            )
            return "out_of_scope", trace

        # ── Step 3a: keyword signal ──────────────────────────────────────
        query_lower  = query.lower()
        matched_kws  = [kw for kw in config.SYNTHESIS_KEYWORDS if kw in query_lower]
        keyword_hits = len(matched_kws)
        keyword_signal = min(keyword_hits / KEYWORD_HIT_TARGET, 1.0)
        trace["synthesis_keywords_matched"] = matched_kws
        trace["keyword_signal"]             = round(keyword_signal, 4)

        # ── Step 3b: multi-document signal ──────────────────────────────
        distinct_sources = len({c["source"] for c in retrieved_chunks})
        multi_doc_signal = min((distinct_sources - 1) / 2.0, 1.0)
        trace["distinct_sources_in_top_k"] = distinct_sources
        trace["multi_doc_signal"]          = round(multi_doc_signal, 4)

        query_lower = query.lower().strip()

        FACTUAL_PATTERNS = [
            "what is", "what are", "define", "who is"
        ]

        if any(query_lower.startswith(p) for p in FACTUAL_PATTERNS):
            trace["decision"] = "factual"
            trace["decision_reason"] = "matched explicit factual pattern"
            return "factual", trace

        # ── Step 3c: combined synthesis signal ──────────────────────────
        synthesis_signal = 0.60 * keyword_signal + 0.40 * multi_doc_signal
        trace["synthesis_signal"]    = round(synthesis_signal, 4)
        trace["synthesis_threshold"] = self.synthesis_threshold

        # ── Step 4 / 5: synthesis vs factual ────────────────────────────
        if synthesis_signal >= self.synthesis_threshold:
            trace["decision"]        = "synthesis"
            trace["decision_reason"] = (
                f"synthesis_signal ({synthesis_signal:.4f}) >= "
                f"synthesis_threshold ({self.synthesis_threshold})"
            )
            return "synthesis", trace

        trace["decision"]        = "factual"
        trace["decision_reason"] = (
            f"synthesis_signal ({synthesis_signal:.4f}) < "
            f"synthesis_threshold ({self.synthesis_threshold}); "
            f"max_similarity ({max_score:.4f}) >= "
            f"out_of_scope_threshold ({self.out_of_scope_threshold})"
        )
        return "factual", trace

    # ── Convenience ─────────────────────────────────────────────────────────

    def explain(self, trace: Dict) -> str:
        """Return a human-readable explanation of a routing decision."""
        lines = [
            f"Query      : {trace['query']}",
            f"Decision   : {trace['decision'].upper()}",
            f"Reason     : {trace['decision_reason']}",
            f"max_sim    : {trace['max_similarity']}  "
            f"(threshold={trace['oos_threshold']})",
        ]
        if "synthesis_signal" in trace:
            lines += [
                f"synth_sig  : {trace['synthesis_signal']}  "
                f"(threshold={trace['synthesis_threshold']})",
                f"kw_signal  : {trace['keyword_signal']}  "
                f"matched={trace['synthesis_keywords_matched']}",
                f"multi_doc  : {trace['multi_doc_signal']}  "
                f"({trace['distinct_sources_in_top_k']} distinct sources)",
            ]
        return "\n".join(lines)
