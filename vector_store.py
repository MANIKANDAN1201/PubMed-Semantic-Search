from __future__ import annotations

from typing import Tuple

import faiss
import numpy as np


def build_faiss_ip_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32, copy=False)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def search_index(
    index: faiss.Index,
    query_embeddings: np.ndarray,
    top_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    if query_embeddings.dtype != np.float32:
        query_embeddings = query_embeddings.astype(np.float32, copy=False)
    scores, indices = index.search(query_embeddings, top_k)
    return scores, indices
