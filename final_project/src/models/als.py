"""ALS для implicit feedback через библиотеку `implicit`.

В implicit AlternatingLeastSquares.fit ожидает CSR (users x items) с весами
"уверенности" (confidence). У нас уже посчитанные веса в train_csr — отдадим их
напрямую.
"""
from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp

from .base import BaseRecommender


class ALSModel(BaseRecommender):
    name = "als"

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 15,
        use_gpu: bool = False,
    ) -> None:
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.iterations = int(iterations)
        self.use_gpu = bool(use_gpu)

        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "ALSModel":
        # implicit ругается на BLAS-многопоточность, поэтому ограничиваем явно.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

        from implicit.als import AlternatingLeastSquares

        model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            use_gpu=self.use_gpu,
            random_state=seed,
        )
        # implicit >= 0.6 ожидает (users, items)
        model.fit(train_csr.astype(np.float32), show_progress=False)

        self.user_factors = np.asarray(model.user_factors, dtype=np.float32)
        self.item_factors = np.asarray(model.item_factors, dtype=np.float32)
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        if user_idx >= self.user_factors.shape[0]:
            return np.zeros(len(candidate_items), dtype=np.float32)
        u = self.user_factors[user_idx]
        return self.item_factors[candidate_items].dot(u).astype(np.float32, copy=False)
