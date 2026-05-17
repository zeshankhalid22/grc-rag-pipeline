from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # API
    APP_NAME: str = "GRC RAG System"
    APP_DESCRIPTION: str = "Compliance + RAG + Checklist Engine"
    APP_VERSION: str = "0.1"
    DEBUG: bool = False

    # Embeddings
    EMBEDDINGS_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIM: int = 384

    # Vector Store
    VECTOR_STORE_PATH: str = "data/index"

    # Chunking
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP_RATIO: float = 0.1
    MIN_CHARS: int = 40

    # Retrieval
    RETRIEVAL_K: int = 5
    RESPONSE_MAX_SOURCES: int = 3
    RESPONSE_SOURCE_EXCERPT_CHARS: int = 240

    # LLM
    LLM_MODEL: str = "google/flan-t5-small"
    LLM_MAX_NEW_TOKENS: int = 220


settings = Settings()
