"""
evaluate.py — Evaluation framework for the Agentic RAG system.

Metrics
───────
1. routing_correct   : 1 if query_type == expected_type, else 0
2. retrieval_hit     : 1 if ≥1 retrieved chunk contains ≥1 expected keyword
                       (out_of_scope: 1 if max_score < OUT_OF_SCOPE_THRESHOLD)
3. rouge_l           : ROUGE-L F1 between generated answer and reference
4. cosine_sim        : cosine similarity between answer and reference embeddings

Results are printed as a table and saved to results.csv.

Run:
    python evaluate.py
"""

from __future__ import annotations

import csv
import sys
from typing import List, Dict

import numpy as np
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from tabulate import tabulate

import config
from retriever import Retriever
from router    import QueryRouter
from generator import Generator


# ── Test suite ────────────────────────────────────────────────────────────────
# 15 questions: 5 factual, 5 synthesis, 5 out-of-scope.
# expected_keywords : phrases that SHOULD appear in a correct retrieved chunk.
# reference_answer  : a brief gold answer for ROUGE / cosine scoring.
# expected_type     : the correct routing label.

TEST_QUESTIONS: List[Dict] = [

    # ── FACTUAL (F1–F5) ─────────────────────────────────────────────────────
    {
        "id": "F1",
        "question": "What is the EU AI Act?",
        "expected_type": "factual",
        "expected_keywords": ["european union", "regulation", "artificial intelligence"],
        "reference_answer": (
            "The EU AI Act is a comprehensive regulatory framework adopted by the "
            "European Union to govern the development and deployment of artificial "
            "intelligence systems, classifying them by risk level."
        ),
    },
    {
        "id": "F2",
        "question": "What are prohibited AI practices under the EU AI Act?",
        "expected_type": "factual",
        "expected_keywords": ["prohibited", "banned", "unacceptable risk", "manipulation"],
        "reference_answer": (
            "The EU AI Act prohibits AI practices that pose unacceptable risks, "
            "including subliminal manipulation, social scoring by public authorities, "
            "and real-time remote biometric identification in public spaces."
        ),
    },
    {
        "id": "F3",
        "question": "What is a high-risk AI system according to AI regulations?",
        "expected_type": "factual",
        "expected_keywords": ["high-risk", "high risk", "critical infrastructure", "fundamental rights"],
        "reference_answer": (
            "High-risk AI systems are those used in critical infrastructure, "
            "education, employment, essential services, law enforcement, migration, "
            "and administration of justice that can significantly impact fundamental rights."
        ),
    },
    {
        "id": "F4",
        "question": "What penalties does the EU AI Act impose for violations?",
        "expected_type": "factual",
        "expected_keywords": ["fine", "penalty", "million", "turnover", "sanction"],
        "reference_answer": (
            "The EU AI Act imposes fines of up to 30 million euros or 6% of global "
            "annual turnover for violations involving prohibited AI practices."
        ),
    },
    {
        "id": "F5",
        "question": "What transparency obligations apply to AI systems under EU regulation?",
        "expected_type": "factual",
        "expected_keywords": ["transparency", "disclosure", "inform", "user", "interaction"],
        "reference_answer": (
            "EU AI regulation requires that users be informed when interacting with "
            "AI systems, especially chatbots and emotion-recognition systems, and that "
            "high-risk systems maintain technical documentation."
        ),
    },

    # ── SYNTHESIS (S1–S5) ────────────────────────────────────────────────────
    {
        "id": "S1",
        "question": "How do different AI regulatory frameworks compare in their approach to transparency?",
        "expected_type": "synthesis",
        "expected_keywords": ["transparency", "disclosure", "regulation"],
        "reference_answer": (
            "Different AI regulatory frameworks share transparency as a core principle "
            "but differ in scope. The EU AI Act mandates technical documentation and "
            "user disclosure; other frameworks emphasise voluntary guidelines or "
            "sector-specific disclosure rules."
        ),
    },
    {
        "id": "S2",
        "question": "What common themes exist across AI governance documents regarding accountability?",
        "expected_type": "synthesis",
        "expected_keywords": ["accountability", "responsible", "oversight"],
        "reference_answer": (
            "Common themes across AI governance documents include clear allocation of "
            "responsibility, human oversight of automated decisions, auditability of "
            "AI outputs, and redress mechanisms for those harmed by AI systems."
        ),
    },
    {
        "id": "S3",
        "question": "How do the various documents address bias and fairness in AI systems?",
        "expected_type": "synthesis",
        "expected_keywords": ["bias", "fairness", "discrimination", "non-discrimination"],
        "reference_answer": (
            "The documents address bias through requirements for data quality, "
            "algorithmic fairness testing, non-discrimination obligations, and "
            "the prohibition of AI uses that reinforce societal inequalities."
        ),
    },
    {
        "id": "S4",
        "question": "Compare the enforcement mechanisms described across the AI regulation documents.",
        "expected_type": "synthesis",
        "expected_keywords": ["enforcement", "authority", "compliance", "supervisory"],
        "reference_answer": (
            "Enforcement mechanisms vary across documents: the EU AI Act relies on "
            "national market surveillance authorities with EU-level coordination, "
            "while other frameworks propose industry self-regulation, certification "
            "bodies, or dedicated national AI regulators."
        ),
    },
    {
        "id": "S5",
        "question": "Summarize how the different regulatory approaches handle high-risk AI classifications.",
        "expected_type": "synthesis",
        "expected_keywords": ["high-risk", "classification", "risk", "category"],
        "reference_answer": (
            "Regulatory approaches to high-risk AI classification differ: the EU AI Act "
            "uses a list-based annex approach, while other frameworks use principles-based "
            "risk thresholds or sector-specific definitions. All agree that consequential "
            "AI decisions warrant additional scrutiny."
        ),
    },

    # ── OUT-OF-SCOPE (O1–O5) ────────────────────────────────────────────────
    {
        "id": "O1",
        "question": "What is the current stock price of NVIDIA?",
        "expected_type": "out_of_scope",
        "expected_keywords": [],
        "reference_answer": "This information is not available in the documents.",
    },
    {
        "id": "O2",
        "question": "How do you train a convolutional neural network from scratch?",
        "expected_type": "out_of_scope",
        "expected_keywords": [],
        "reference_answer": "This information is not available in the documents.",
    },
    {
        "id": "O3",
        "question": "What is the capital city of France?",
        "expected_type": "out_of_scope",
        "expected_keywords": [],
        "reference_answer": "This information is not available in the documents.",
    },
    {
        "id": "O4",
        "question": "Who won the FIFA World Cup in 2022?",
        "expected_type": "out_of_scope",
        "expected_keywords": [],
        "reference_answer": "This information is not available in the documents.",
    },
    {
        "id": "O5",
        "question": "What are the ingredients in a traditional Italian carbonara?",
        "expected_type": "out_of_scope",
        "expected_keywords": [],
        "reference_answer": "This information is not available in the documents.",
    },
]


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_retrieval_hit(
    expected_type: str,
    expected_keywords: List[str],
    chunks: List[Dict],
    max_score: float,
) -> int:
    """
    Returns 1 if retrieval is considered correct, else 0.

    For out_of_scope : correct if max_score < OUT_OF_SCOPE_THRESHOLD.
    For factual/synthesis: correct if ≥1 chunk contains ≥1 keyword (case-insensitive).
    """
    if expected_type == "out_of_scope":
        return int(max_score < config.OUT_OF_SCOPE_THRESHOLD)

    for chunk in chunks:
        text_lower = chunk["text"].lower()
        for kw in expected_keywords:
            if kw.lower() in text_lower:
                return 1
    return 0


def compute_rouge_l(prediction: str, reference: str, scorer) -> float:
    if not prediction or not reference:
        return 0.0
    scores = scorer.score(reference, prediction)
    return round(scores["rougeL"].fmeasure, 4)


def compute_cosine_sim(
    prediction: str,
    reference: str,
    model: SentenceTransformer,
) -> float:
    if not prediction or not reference:
        return 0.0
    vecs = model.encode([prediction, reference], normalize_embeddings=True)
    sim  = float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])
    return round(sim, 4)


# ── Runner ───────────────────────────────────────────────────────────────────

def run_evaluation() -> None:
    print("=" * 70)
    print("Agentic RAG — Evaluation Framework")
    print("=" * 70)

    # Initialise components
    retriever = Retriever()
    router    = QueryRouter()
    generator = Generator()
    rouge     = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    emb_model = SentenceTransformer(config.EMBEDDING_MODEL)

    rows: List[Dict] = []

    for q in TEST_QUESTIONS:
        print(f"\n[{q['id']}] {q['question'][:70]}…")

        # Retrieve
        chunks    = retriever.retrieve(q["question"], top_k=config.TOP_K)
        max_score = chunks[0]["score"] if chunks else 0.0

        # Route
        query_type, trace = router.route(q["question"], chunks)
        print(f"       Routed → {query_type}  (expected: {q['expected_type']})")

        # Generate
        answer = generator.generate(q["question"], query_type, chunks)
        print(f"       Answer preview: {answer[:80]}…")

        # Metrics
        routing_correct  = int(query_type == q["expected_type"])
        retrieval_hit    = compute_retrieval_hit(
            q["expected_type"], q["expected_keywords"], chunks, max_score
        )
        rouge_l          = compute_rouge_l(answer, q["reference_answer"], rouge)
        cos_sim          = compute_cosine_sim(answer, q["reference_answer"], emb_model)

        rows.append({
            "id":               q["id"],
            "question":         q["question"][:60],
            "expected_type":    q["expected_type"],
            "predicted_type":   query_type,
            "routing_correct":  routing_correct,
            "retrieval_hit":    retrieval_hit,
            "max_similarity":   round(max_score, 4),
            "rouge_l":          rouge_l,
            "cosine_sim":       cos_sim,
            "answer_preview":   answer[:80],
        })

    # ── Summary table ────────────────────────────────────────────────────────
    headers = [
        "ID", "ExpType", "PredType", "RouteOK",
        "RetHit", "MaxSim", "ROUGE-L", "CosSim",
    ]
    table = [
        [
            r["id"],
            r["expected_type"],
            r["predicted_type"],
            "✓" if r["routing_correct"] else "✗",
            "✓" if r["retrieval_hit"]   else "✗",
            r["max_similarity"],
            r["rouge_l"],
            r["cosine_sim"],
        ]
        for r in rows
    ]

    print("\n\n" + "=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    print(tabulate(table, headers=headers, tablefmt="github"))

    # ── Aggregate stats ──────────────────────────────────────────────────────
    n = len(rows)
    routing_acc  = sum(r["routing_correct"] for r in rows) / n
    retrieval_acc = sum(r["retrieval_hit"]  for r in rows) / n
    avg_rouge    = sum(r["rouge_l"]         for r in rows) / n
    avg_cos      = sum(r["cosine_sim"]      for r in rows) / n

    print(f"\nAggregates (n={n})")
    print(f"  Routing accuracy  : {routing_acc:.2%}")
    print(f"  Retrieval hit rate: {retrieval_acc:.2%}")
    print(f"  Avg ROUGE-L       : {avg_rouge:.4f}")
    print(f"  Avg Cosine Sim    : {avg_cos:.4f}")

    # Per-type breakdown
    for t in ["factual", "synthesis", "out_of_scope"]:
        subset = [r for r in rows if r["expected_type"] == t]
        if subset:
            t_route = sum(r["routing_correct"] for r in subset) / len(subset)
            t_retr  = sum(r["retrieval_hit"]   for r in subset) / len(subset)
            t_rouge = sum(r["rouge_l"]         for r in subset) / len(subset)
            print(f"  [{t:12s}]  route={t_route:.0%}  retr={t_retr:.0%}  rouge={t_rouge:.4f}")

    # ── Save CSV ─────────────────────────────────────────────────────────────
    fieldnames = list(rows[0].keys())
    with open(config.RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ Results saved → {config.RESULTS_CSV}")


if __name__ == "__main__":
    run_evaluation()
