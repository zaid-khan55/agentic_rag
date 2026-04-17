"""
generator.py — Grounded answer generation via Groq API (free tier).
 
Uses llama-3.3-70b-versatile model via Groq.
 
Behaviour per query type:
  factual      → Generate a concise, grounded answer from top-3 chunks.
  synthesis    → Generate a comparative/synthesised answer from top-5 chunks.
  out_of_scope → Return a canned refusal; never call the LLM.
"""
 
from __future__ import annotations
 
from typing import List, Dict
 
from groq import Groq
 
import config
 
 
# ── Prompt templates ─────────────────────────────────────────────────────────
 
_FACTUAL_SYSTEM = (
    "You are a precise research assistant. "
    "Answer the question using ONLY the provided document excerpts. "
    "If the excerpts do not contain enough information, say so clearly. "
    "Cite the source document name for every factual claim. "
    "Do not speculate or add external knowledge."
)
 
_SYNTHESIS_SYSTEM = (
    "You are an analytical research assistant. "
    "The user's question requires combining information from multiple sources. "
    "Synthesise the provided excerpts into a coherent comparative answer. "
    "Explicitly note agreements, differences, or contradictions between sources. "
    "Cite document names for each point. "
    "Do not add information not present in the excerpts."
)
 
_FACTUAL_USER_TMPL = """\
Question: {question}
 
Relevant document excerpts:
{excerpts}
 
Provide a direct, grounded answer."""
 
_SYNTHESIS_USER_TMPL = """\
Question: {question}
 
Relevant document excerpts from multiple sources:
{excerpts}
 
Synthesise these excerpts to answer the question. \
Compare and contrast where relevant, noting any contradictions."""
 
_OUT_OF_SCOPE_REPLY = (
    "I cannot answer this question from the available documents. "
    "The provided AI-regulation documents do not contain sufficient information "
    "to address this query. Please consult an appropriate external source."
)
 
 
# ── Helper ───────────────────────────────────────────────────────────────────
 
def _format_excerpts(chunks: List[Dict]) -> str:
    parts: List[str] = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Excerpt {i}] Source: {c['source']}\n"
            f"{c['text'].strip()}"
        )
    return "\n\n".join(parts)
 
 
# ── Generator ────────────────────────────────────────────────────────────────
 
class Generator:
    """
    Produces grounded answers using the Groq API (free tier).
 
    Parameters
    ----------
    api_key : Groq API key (defaults to GROQ_API_KEY env var)
    model   : Groq model identifier
    """
 
    def __init__(
        self,
        api_key: str    = None,
        model: str      = config.GROQ_MODEL,
        max_tokens: int = config.MAX_TOKENS,
    ) -> None:
        import os
        from dotenv import load_dotenv
        load_dotenv()
        resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
        if not resolved_key:
            raise ValueError(
                "GROQ_API_KEY not found. "
                "Add GROQ_API_KEY=gsk_... to your .env file."
            )
        self._client     = Groq(api_key=resolved_key)
        self._model      = model
        self._max_tokens = max_tokens
 
    def generate(
        self,
        query: str,
        query_type: str,
        chunks: List[Dict],
    ) -> str:
        """
        Generate an answer for *query* given *query_type* and retrieved *chunks*.
 
        Parameters
        ----------
        query      : user question
        query_type : "factual" | "synthesis" | "out_of_scope"
        chunks     : retrieved chunks from Retriever
 
        Returns
        -------
        str — the generated (or canned) answer
        """
        if query_type == "out_of_scope":
            return _OUT_OF_SCOPE_REPLY
 
        if query_type == "factual":
            top_chunks   = chunks[:3]
            system_msg   = _FACTUAL_SYSTEM
            user_content = _FACTUAL_USER_TMPL.format(
                question=query,
                excerpts=_format_excerpts(top_chunks),
            )
        else:  # synthesis
            top_chunks   = chunks[:5]
            system_msg   = _SYNTHESIS_SYSTEM
            user_content = _SYNTHESIS_USER_TMPL.format(
                question=query,
                excerpts=_format_excerpts(top_chunks),
            )
 
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_content},
            ],
        )
        return response.choices[0].message.content.strip()
 