from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from app.core.config import settings

_model: "SentenceTransformer | None" = None


def _get_model() -> "SentenceTransformer":
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(settings.EMBEDDINGS_MODEL)
    return _model


def embed_texts(texts: list[str]):
    model = _get_model()
    # shape: (n, 384)
    return model.encode(texts, normalize_embeddings=True)


def embed_query(query: str):
    model = _get_model()
    # shape: (384,)
    return model.encode([query], normalize_embeddings=True)[0]
