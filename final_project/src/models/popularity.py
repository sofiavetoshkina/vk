"""Базлайн: ранжирование по суммарному весу items в train."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import BaseRecommender


class PopularityModel(BaseRecommender):
    name = "popularity"

    def __init__(self) -> None:
        self.scores: np.ndarray | None = None

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "PopularityModel":
        # Сумма по столбцам — сколько суммарного "веса" набрал каждый item.
        col_sum = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)
        self.scores = col_sum
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        assert self.scores is not None, "Popularity model is not fit yet."
        return self.scores[candidate_items]
