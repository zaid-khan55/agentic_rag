"""
main.py — Interactive demo for the Agentic RAG system.

Handles all three query types live.  Each response includes the routing
decision trace so the reasoning is always visible.

Usage:
    python main.py
    python main.py --query "What is the EU AI Act?"
"""

from __future__ import annotations

import argparse
import sys

from retriever import Retriever
from router    import QueryRouter
from generator import Generator
import config


DEMO_QUERIES = [
    # factual
    "What are the prohibited AI practices under the EU AI Act?",
    # synthesis
    "How do different AI regulation documents compare in their approach to accountability?",
    # out-of-scope
    "What is the current stock price of NVIDIA?",
]


def run_query(
    query: str,
    retriever: Retriever,
    router: QueryRouter,
    generator: Generator,
    verbose: bool = True,
) -> dict:
    """
    Run the full pipeline for a single query.

    Returns a dict with keys:
      query, query_type, trace, chunks, answer
    """
    # 1. Retrieve
    chunks = retriever.retrieve(query, top_k=config.TOP_K)

    # 2. Route (explicit, inspectable)
    query_type, trace = router.route(query, chunks)

    # 3. Generate
    answer = generator.generate(query, query_type, chunks)

    if verbose:
        print("\n" + "─" * 65)
        print(f"QUERY : {query}")
        print(f"TYPE  : {query_type.upper()}")
        print()
        print("── Routing trace ──────────────────────────────────────────")
        print(router.explain(trace))
        print()
        if query_type != "out_of_scope":
            n_show = 3 if query_type == "factual" else 5
            print(f"── Top {n_show} retrieved chunks ───────────────────────────────")
            for i, c in enumerate(chunks[:n_show], 1):
                print(f"  [{i}] {c['source']}  (sim={c['score']:.4f})")
                print(f"      {c['text'][:120].strip()}…")
        print()
        print("── Answer ─────────────────────────────────────────────────")
        print(answer)
        print("─" * 65)

    return {
        "query":      query,
        "query_type": query_type,
        "trace":      trace,
        "chunks":     chunks,
        "answer":     answer,
    }


def interactive_loop(
    retriever: Retriever,
    router: QueryRouter,
    generator: Generator,
) -> None:
    print("\nAgentic RAG — Interactive Mode")
    print("Type a question and press Enter.  Type 'quit' to exit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            break
        run_query(query, retriever, router, generator)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG demo")
    parser.add_argument(
        "--query", "-q",
        type=str,
        default=None,
        help="Single query to answer (skips interactive mode).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the three built-in demo queries.",
    )
    args = parser.parse_args()

    # Initialise components
    retriever = Retriever()
    router    = QueryRouter()
    generator = Generator()

    if args.query:
        run_query(args.query, retriever, router, generator)
    elif args.demo:
        print("=" * 65)
        print("Running demo queries (one per routing type)…")
        print("=" * 65)
        for q in DEMO_QUERIES:
            run_query(q, retriever, router, generator)
    else:
        interactive_loop(retriever, router, generator)


if __name__ == "__main__":
    main()
