"""Content-based retrieval по item embeddings.

User profile = mean(emb(item)) по items, с которыми пользователь позитивно
взаимодействовал в train. Затем профиль L2-нормируется.
Score(u, i) = profile · emb(i).

Если item embeddings тоже L2-нормированы, score соответствует cosine similarity.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import BaseRecommender


class ContentModel(BaseRecommender):
    name = "content"

    def __init__(self, emb_dim: int | None = None, aggregation: str = "mean") -> None:
        self.emb_dim = emb_dim
        self.aggregation = aggregation
        self.user_profiles: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "ContentModel":
        if item_embeddings is None:
            raise ValueError("ContentModel требует item_embeddings.")
        if train_binary_csr is None:
            raise ValueError("ContentModel требует train_binary_csr (positives).")

        emb = item_embeddings
        if self.emb_dim is not None and self.emb_dim < emb.shape[1]:
            emb = emb[:, : self.emb_dim]
        self.item_embeddings = np.ascontiguousarray(emb, dtype=np.float32)

        # user_profile = (binary_csr @ emb) [/ count_per_user]
        n_users = train_binary_csr.shape[0]
        sums = train_binary_csr.dot(self.item_embeddings)  # (n_users, dim)
        if self.aggregation == "mean":
            counts = np.asarray(train_binary_csr.sum(axis=1)).ravel()
            counts = np.where(counts > 0, counts, 1.0)
            profiles = sums / counts[:, None]
        elif self.aggregation == "sum":
            profiles = sums
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        # L2-нормируем профиль, чтобы score попадал в [-1, 1].
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        profiles = profiles / norms

        self.user_profiles = np.asarray(profiles, dtype=np.float32)
        assert self.user_profiles.shape == (n_users, self.item_embeddings.shape[1])
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        assert self.user_profiles is not None and self.item_embeddings is not None
        u = self.user_profiles[user_idx]
        return self.item_embeddings[candidate_items].dot(u).astype(np.float32, copy=False)
