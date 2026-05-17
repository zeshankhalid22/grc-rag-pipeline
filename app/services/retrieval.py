import asyncio
from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import settings
from app.db.vector_store import VectorStore
from app.services.embedding import embed_query
from app.services.llm import generate_answer
from app.services.reranker import hybrid_rerank


def _compact_sources(results: List[Dict]) -> List[Dict]:
    max_sources = settings.RESPONSE_MAX_SOURCES
    excerpt_len = settings.RESPONSE_SOURCE_EXCERPT_CHARS

    compact: List[Dict] = []
    for r in results[:max_sources]:
        metadata = r.get("metadata", {})
        text = (r.get("text", "") or "").strip().replace("\n", " ")
        control_raw = (metadata.get("control") or metadata.get("article") or "").strip()
        control = control_raw[:50] + ("…" if len(control_raw) > 50 else "")
        compact.append(
            {
                "score": round(float(r.get("score", 0.0)), 4),
                "standard": metadata.get("standard"),
                "control": control,
                "title": metadata.get("title"),
                "section": metadata.get("section"),
                "excerpt": text[:excerpt_len] + ("..." if len(text) > excerpt_len else ""),
            }
        )
    return compact


def _apply_filters(result: Dict, filters: Dict) -> bool:
    meta = result["metadata"]

    standard = filters.get("standard")
    control = filters.get("control")
    section = filters.get("section")

    if standard and meta.get("standard") != standard:
        return False

    if control and meta.get("control") != control:
        return False

    if section and meta.get("section") != section:
        return False

    return True


def _retrieve_from_store(
    query: str, vector_store: VectorStore, k: int, filters: Dict
) -> List[Dict]:
    if vector_store.index is None or getattr(vector_store.index, "ntotal", 0) == 0:
        return []

    q_emb = embed_query(query)
    if q_emb is None:
        return []

    # shape: (384,)
    q_emb_array = (
        np.array(q_emb, dtype="float32") if not isinstance(q_emb, np.ndarray) else q_emb
    )

    results = vector_store.search(q_emb_array, k=k)

    if not results:
        return []

    results = [r for r in results if _apply_filters(r, filters)]

    if not results:
        return []

    results = hybrid_rerank(query, results)

    return results[:k]


async def retrieve(
    query: str, vector_store: VectorStore, k: Optional[int] = None, **filters
) -> List[Dict]:

    if k is None:
        k = settings.RETRIEVAL_K

    return await asyncio.to_thread(
        _retrieve_from_store, query, vector_store, k, filters
    )


async def retrieve_and_generate(
    query: str, vector_store: VectorStore, k: Optional[int] = None
) -> Dict[str, Any]:
    if k is None:
        k = settings.RETRIEVAL_K

    results = await retrieve(query, vector_store, k=k)

    context = "\n\n".join([r.get("text", "") for r in results])

    answer = await generate_answer(query, context)

    return {"response": answer, "sources": _compact_sources(results)}
