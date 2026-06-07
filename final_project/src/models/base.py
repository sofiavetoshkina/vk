"""Минимальный единый интерфейс для всех моделей рекомендаций.

Все модели в проекте принимают sparse train CSR (users x items) и возвращают
для одного пользователя скоры по заданному списку candidate items.

Это намеренно скромный интерфейс — он удобен для evaluator с sampled negatives.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp


class BaseRecommender(ABC):
    """Базовый класс. Каждый наследник реализует fit() и score_candidates()."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "BaseRecommender":
        """Обучает модель.

        Args:
            train_csr: weighted CSR (users x items), используется CF-моделями.
            train_binary_csr: 0/1 CSR с positives — нужно content-моделям, чтобы
                собирать профили пользователей по позитивным items.
            item_embeddings: (n_items, dim) контентные эмбеддинги, обрезанные до dim.
            seed: для моделей, использующих случайность (ALS).
        """

    @abstractmethod
    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        """Возвращает массив скоров формы (len(candidate_items),)."""
