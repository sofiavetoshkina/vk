"""Метрики ранжирования: Recall@K, NDCG@K, MRR@K.

Все функции работают с одним пользователем за раз: на вход — отсортированные по
скорам id (по убыванию) и множество "правильных" ответов. Это удобно для
sampled-ranking evaluation.
"""
from __future__ import annotations

import numpy as np


def _hits_at_k(ranked_items: np.ndarray, positives: np.ndarray, k: int) -> np.ndarray:
    """Возвращает булев массив длины min(k, len(ranked_items)) — попал ли item в positives."""
    top = ranked_items[:k]
    pos_set = set(int(x) for x in positives.tolist())
    return np.fromiter((int(it) in pos_set for it in top.tolist()), dtype=bool, count=len(top))


def recall_at_k(ranked_items: np.ndarray, positives: np.ndarray, k: int) -> float:
    if positives.size == 0:
        return 0.0
    hits = _hits_at_k(ranked_items, positives, k).sum()
    return float(hits) / float(positives.size)


def ndcg_at_k(ranked_items: np.ndarray, positives: np.ndarray, k: int) -> float:
    """Бинарная релевантность: gain = 1 если item в positives, иначе 0.

    DCG = sum_{i=0..k-1} hit_i / log2(i + 2)
    IDCG = sum_{i=0..min(|positives|, k)-1} 1 / log2(i + 2)
    """
    if positives.size == 0:
        return 0.0
    hits = _hits_at_k(ranked_items, positives, k).astype(np.float32)
    if hits.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, hits.size + 2, dtype=np.float32))
    dcg = float((hits * discounts).sum())
    n_ideal = int(min(positives.size, k))
    idcg = float((1.0 / np.log2(np.arange(2, n_ideal + 2, dtype=np.float32))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_items: np.ndarray, positives: np.ndarray, k: int) -> float:
    """1 / rank первого попадания в positives (rank считается с 1)."""
    if positives.size == 0:
        return 0.0
    hits = _hits_at_k(ranked_items, positives, k)
    if not hits.any():
        return 0.0
    first = int(np.argmax(hits)) + 1
    return 1.0 / float(first)
