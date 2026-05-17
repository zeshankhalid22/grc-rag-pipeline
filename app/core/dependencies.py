from functools import lru_cache

from app.core.config import settings
from app.db.vector_store import VectorStore


@lru_cache()
def get_vector_store() -> VectorStore:
    store = VectorStore(dim=settings.EMBEDDING_DIM)
    store.load(settings.VECTOR_STORE_PATH)
    return store
