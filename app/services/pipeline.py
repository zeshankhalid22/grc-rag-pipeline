import asyncio
import json
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.db.vector_store import VectorStore
from app.services.chunking import chunk_cis, chunk_gdpr, chunk_iso, chunk_text_to_dict
from app.services.embedding import embed_texts

# Maps filename keyword → (chunker, standard_label).
# Add a new entry here to support additional compliance standards.
_CHUNKERS: Dict[str, Tuple[Callable, str]] = {
    "cis": (chunk_cis, "CIS"),
    "iso": (chunk_iso, "ISO27002"),
    "gdpr": (chunk_gdpr, "GDPR"),
}


def _parse_json_data(data: str) -> Optional[Dict]:
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


async def run_ingestion_pipeline(
    json_content: str, filename: str, vector_store: VectorStore
) -> Dict:
    # CPU-bound parsing and chunking run in worker threads.
    parsed_data = await asyncio.to_thread(_parse_json_data, json_content)
    if parsed_data is None:
        return {"chunks_created": 0, "error": "Invalid JSON format"}

    name = filename.lower()
    match = next(((fn, label) for key, (fn, label) in _CHUNKERS.items() if key in name), None)

    if match:
        chunker, standard = match
        chunks = await asyncio.to_thread(
            chunker,
            parsed_data,
            settings.CHUNK_SIZE,
            settings.CHUNK_OVERLAP_RATIO,
            settings.MIN_CHARS,
        )
    else:
        standard = "TEXT"
        data_str = (
            json.dumps(parsed_data) if isinstance(parsed_data, dict) else str(parsed_data)
        )
        chunks = await asyncio.to_thread(
            chunk_text_to_dict,
            data_str,
            settings.CHUNK_SIZE,
            None,
            settings.MIN_CHARS,
        )

    if not chunks:
        return {"chunks_created": 0, "standard": standard}

    texts = [c["text"] for c in chunks]
    # shape: (n_chunks, 384)
    embeddings = await asyncio.to_thread(embed_texts, texts)
    embeddings = np.array(embeddings, dtype="float32")

    vector_store.add(embeddings, chunks)

    return {
        "chunks_created": len(chunks),
        "standard": standard,
        "filename": filename,
    }
