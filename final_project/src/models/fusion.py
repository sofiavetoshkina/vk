"""Late fusion двух моделей: score = alpha * cf + (1 - alpha) * content.

Скоры моделей живут на разных шкалах, поэтому перед сложением делаем
min-max нормировку внутри одного пользователя (по candidate set).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import BaseRecommender


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo = float(scores.min())
    hi = float(scores.max())
    if hi - lo < 1e-12:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - lo) / (hi - lo)).astype(np.float32, copy=False)


class LateFusionModel(BaseRecommender):
    name = "fusion_als_content"

    def __init__(
        self,
        cf_model: BaseRecommender,
        content_model: BaseRecommender,
        alpha: float = 0.5,
        normalize_scores: bool = True,
    ) -> None:
        self.cf_model = cf_model
        self.content_model = content_model
        self.alpha = float(alpha)
        self.normalize_scores = bool(normalize_scores)

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "LateFusionModel":
        # Предполагаем, что cf и content уже обучены — fit для совместимости.
        # Если нет — обучаем здесь.
        if getattr(self.cf_model, "user_factors", None) is None and getattr(
            self.cf_model, "scores", None
        ) is None and getattr(self.cf_model, "sim", None) is None:
            self.cf_model.fit(
                train_csr,
                train_binary_csr=train_binary_csr,
                item_embeddings=item_embeddings,
                seed=seed,
            )
        if getattr(self.content_model, "user_profiles", None) is None:
            self.content_model.fit(
                train_csr,
                train_binary_csr=train_binary_csr,
                item_embeddings=item_embeddings,
                seed=seed,
            )
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        cf_scores = self.cf_model.score_candidates(user_idx, candidate_items)
        content_scores = self.content_model.score_candidates(user_idx, candidate_items)

        if self.normalize_scores:
            cf_scores = _minmax_normalize(cf_scores)
            content_scores = _minmax_normalize(content_scores)

        return (self.alpha * cf_scores + (1.0 - self.alpha) * content_scores).astype(
            np.float32, copy=False
        )

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)


class AdaptiveLateFusionModel(BaseRecommender):
    """Late fusion с разными α для cold / warm items (по числу позитивных train-взаимодействий item).

    Для каждого кандидата i: если item_train_counts[i] <= cold_item_max_train,
    используется alpha_cold_item, иначе alpha_warm_item.
    После опциональной min-max нормировки по кандидатам: score_i = α_i·cf_i + (1−α_i)·content_i.
    """

    name = "fusion_als_content_adaptive"

    def __init__(
        self,
        cf_model: BaseRecommender,
        content_model: BaseRecommender,
        item_train_counts: np.ndarray,
        cold_item_max_train: int,
        alpha_cold_item: float = 0.5,
        alpha_warm_item: float = 0.5,
        normalize_scores: bool = True,
    ) -> None:
        self.cf_model = cf_model
        self.content_model = content_model
        self.item_train_counts = np.asarray(item_train_counts, dtype=np.int64)
        self.cold_item_max_train = int(cold_item_max_train)
        self.alpha_cold_item = float(alpha_cold_item)
        self.alpha_warm_item = float(alpha_warm_item)
        self.normalize_scores = bool(normalize_scores)

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "AdaptiveLateFusionModel":
        if getattr(self.cf_model, "user_factors", None) is None and getattr(
            self.cf_model, "scores", None
        ) is None and getattr(self.cf_model, "sim", None) is None:
            self.cf_model.fit(
                train_csr,
                train_binary_csr=train_binary_csr,
                item_embeddings=item_embeddings,
                seed=seed,
            )
        if getattr(self.content_model, "user_profiles", None) is None:
            self.content_model.fit(
                train_csr,
                train_binary_csr=train_binary_csr,
                item_embeddings=item_embeddings,
                seed=seed,
            )
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        cand = candidate_items.astype(np.int64, copy=False)
        cf_scores = self.cf_model.score_candidates(user_idx, candidate_items)
        content_scores = self.content_model.score_candidates(user_idx, candidate_items)

        if self.normalize_scores:
            cf_scores = _minmax_normalize(cf_scores)
            content_scores = _minmax_normalize(content_scores)

        is_cold = self.item_train_counts[cand] <= self.cold_item_max_train
        alphas = np.where(
            is_cold, self.alpha_cold_item, self.alpha_warm_item
        ).astype(np.float32, copy=False)

        return (alphas * cf_scores + (1.0 - alphas) * content_scores).astype(
            np.float32, copy=False
        )

    def set_alphas(self, alpha_cold_item: float, alpha_warm_item: float) -> None:
        self.alpha_cold_item = float(alpha_cold_item)
        self.alpha_warm_item = float(alpha_warm_item)
