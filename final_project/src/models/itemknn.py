"""ItemKNN: item-item cosine на топ-K соседях.

Реализация без зависимости от implicit, чтобы было видно "что внутри":
  - L2-нормируем столбцы train_csr (items как векторы по пользователям)
  - sim = items.T @ items
  - оставляем top-K соседей в каждой строке (без self-similarity)
  - score(u, i) = train_user_row(u) · sim_row(i)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import BaseRecommender


def _l2_normalize_columns(matrix: sp.csr_matrix) -> sp.csr_matrix:
    csc = matrix.tocsc(copy=True).astype(np.float32)
    norms = np.sqrt(np.asarray(csc.multiply(csc).sum(axis=0)).ravel()).astype(np.float32)
    norms[norms == 0] = 1.0
    inv = (1.0 / norms).astype(np.float32)
    # column-scaling: matrix @ diag(inv)
    scaled = csc @ sp.diags(inv)
    return sp.csr_matrix(scaled)


def _topk_per_row(sim: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Оставляет только top-k по значению в каждой строке.

    Работаем напрямую с CSR-представлением (без .tolil) — это сильно быстрее
    на больших матрицах. Self-similarity (диагональ) предполагается уже убранной.
    """
    sim = sim.tocsr(copy=True)
    indptr = sim.indptr
    indices = sim.indices
    data = sim.data

    new_indptr = [0]
    new_indices_chunks = []
    new_data_chunks = []
    for i in range(sim.shape[0]):
        start, end = indptr[i], indptr[i + 1]
        row_data = data[start:end]
        row_idx = indices[start:end]
        if row_data.size > k:
            top = np.argpartition(-row_data, k - 1)[:k]
            row_idx = row_idx[top]
            row_data = row_data[top]
        new_indices_chunks.append(row_idx)
        new_data_chunks.append(row_data)
        new_indptr.append(new_indptr[-1] + row_data.size)

    if not new_data_chunks:
        return sp.csr_matrix(sim.shape, dtype=np.float32)

    new_indices = np.concatenate(new_indices_chunks).astype(np.int32, copy=False)
    new_data = np.concatenate(new_data_chunks).astype(np.float32, copy=False)
    new_indptr_arr = np.asarray(new_indptr, dtype=np.int64)
    return sp.csr_matrix(
        (new_data, new_indices, new_indptr_arr), shape=sim.shape, dtype=np.float32
    )


class ItemKNNModel(BaseRecommender):
    name = "itemknn"

    def __init__(self, k_neighbors: int = 200, similarity: str = "cosine") -> None:
        self.k_neighbors = int(k_neighbors)
        self.similarity = similarity
        self.train_csr: sp.csr_matrix | None = None
        self.sim: sp.csr_matrix | None = None

    def fit(
        self,
        train_csr: sp.csr_matrix,
        train_binary_csr: sp.csr_matrix | None = None,
        item_embeddings: np.ndarray | None = None,
        seed: int = 42,
    ) -> "ItemKNNModel":
        self.train_csr = train_csr.tocsr()

        if self.similarity != "cosine":
            raise NotImplementedError(
                f"Поддерживается только cosine, получено: {self.similarity}"
            )

        normalized = _l2_normalize_columns(train_csr)
        # items.T @ items -> (n_items, n_items)
        items = normalized.T.tocsr()
        sim = items @ items.T
        # обнуляем диагональ
        sim.setdiag(0)
        sim.eliminate_zeros()
        self.sim = _topk_per_row(sim, self.k_neighbors)
        return self

    def score_candidates(self, user_idx: int, candidate_items: np.ndarray) -> np.ndarray:
        assert self.train_csr is not None and self.sim is not None
        # user_row: (1, n_items)
        user_row = self.train_csr.getrow(user_idx)
        if user_row.nnz == 0:
            return np.zeros(len(candidate_items), dtype=np.float32)

        # sim_sub: (len(candidates), n_items) — выбираем нужные строки
        sim_sub = self.sim[candidate_items]
        # score = sim_sub @ user_row.T -> (len(candidates), 1)
        scores = sim_sub.dot(user_row.T).toarray().ravel()
        return scores.astype(np.float32, copy=False)
