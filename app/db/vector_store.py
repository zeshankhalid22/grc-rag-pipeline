import os
import pickle
from typing import Any, Dict, List

import faiss
import numpy as np


class VectorStore:
    def __init__(self, dim: int = 384):
        self.dim: int = dim
        self.index: Any = None
        self.metadata: List[Dict] = []

    def _ensure_index(self, dim: int) -> None:
        if self.index is None:
            self.dim = dim
            self.index = faiss.IndexFlatIP(self.dim)
        else:
            if dim != self.dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index dim={self.dim} != embeddings dim={dim}"
                )

    def add(self, embeddings: np.ndarray, metadata_list: List[Dict]) -> None:
        embeddings = np.array(embeddings).astype("float32")
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2D array of shape (n_vectors, dim)")
        # shape: (n_vectors, dim)
        n, dim = embeddings.shape
        self._ensure_index(dim)
        self.index.add(embeddings)
        self.metadata.extend(metadata_list)

    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[Dict]:
        if self.index is None or (
            hasattr(self.index, "ntotal") and self.index.ntotal == 0
        ):
            return []

        # shape: (1, dim)
        query_array = np.array([query_embedding]).astype("float32")
        scores, indices = self.index.search(query_array, k)

        results: List[Dict] = []

        for rank, idx in enumerate(indices[0]):
            if idx == -1:
                continue

            item = self.metadata[idx]

            results.append(
                {
                    "score": float(scores[0][rank]),
                    "text": item["text"],
                    "metadata": item["metadata"],
                }
            )

        return results

    def save(self, path: str = "data/index") -> None:
        os.makedirs(path, exist_ok=True)
        if self.index is None:
            raise RuntimeError("Cannot save: index is empty or not initialized")
        faiss.write_index(self.index, f"{path}/faiss.index")

        with open(f"{path}/meta.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self, path: str = "data/index") -> None:
        index_file = f"{path}/faiss.index"
        meta_file = f"{path}/meta.pkl"
        if not os.path.exists(index_file):
            return
        try:
            index = faiss.read_index(index_file)
            if not os.path.exists(meta_file):
                raise FileNotFoundError(f"Index found but metadata missing: {meta_file}")
            with open(meta_file, "rb") as f:
                metadata = pickle.load(f)
            if len(metadata) != index.ntotal:
                raise ValueError(
                    f"Index/metadata size mismatch: {index.ntotal} vectors vs {len(metadata)} entries"
                )
            self.index = index
            self.dim = index.d
            self.metadata = metadata
        except Exception as e:
            print(f"Warning: Could not load vector store from {path}: {e}")
