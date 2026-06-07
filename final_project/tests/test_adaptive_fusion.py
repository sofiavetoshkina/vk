"""Быстрая проверка: разные α для cold/warm items меняют скоры по маске."""
from __future__ import annotations

import unittest

import numpy as np
import scipy.sparse as sp

from src.models.base import BaseRecommender
from src.models.fusion import AdaptiveLateFusionModel


class _ConstScores(BaseRecommender):
    name = "const"

    def __init__(self, value: float) -> None:
        self._v = float(value)

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> _ConstScores:
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        return np.full(candidate_items.shape, self._v, dtype=np.float32)


class TestAdaptiveFusion(unittest.TestCase):
    def test_per_item_alpha_without_normalize(self) -> None:
        # item 0 cold (0 <= 0), item 1 warm; CF=1, content=0; α_cold=0 → только контент → 0; α_warm=1 → только CF → 1
        counts = np.array([0, 10], dtype=np.int64)
        m = AdaptiveLateFusionModel(
            cf_model=_ConstScores(1.0),
            content_model=_ConstScores(0.0),
            item_train_counts=counts,
            cold_item_max_train=0,
            alpha_cold_item=0.0,
            alpha_warm_item=1.0,
            normalize_scores=False,
        )
        cand = np.array([0, 1], dtype=np.int32)
        s = m.score_candidates(0, cand)
        np.testing.assert_allclose(s, [0.0, 1.0], rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
