"""Семплирование негативов для оценки.

Для каждого пользователя строим candidate set:
    candidates = positives_eval(user) ∪ negatives,
где negatives — случайные item_idx, которые не входят в позитивные взаимодействия пользователя в train ∪ val ∪ test.

Реализация:
- предвычисляем для каждого пользователя set позитивных items;
- сэмплируем с запасом и фильтруем — это быстрее, чем seen-aware reservoir.
"""
from __future__ import annotations

import numpy as np


def _seen_for_user(
    user: int,
    pos_train: dict[int, np.ndarray],
    pos_val: dict[int, np.ndarray],
    pos_test: dict[int, np.ndarray],
    train_csr_seen: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    chunks = []
    if train_csr_seen is not None and user in train_csr_seen:
        chunks.append(train_csr_seen[user])
    elif user in pos_train:
        chunks.append(pos_train[user])
    if user in pos_val:
        chunks.append(pos_val[user])
    if user in pos_test:
        chunks.append(pos_test[user])
    if not chunks:
        return np.empty(0, dtype=np.int32)
    return np.unique(np.concatenate(chunks).astype(np.int32, copy=False))


def sample_negatives_for_user(
    user: int,
    n_items: int,
    n_negatives: int,
    pos_train: dict[int, np.ndarray],
    pos_val: dict[int, np.ndarray],
    pos_test: dict[int, np.ndarray],
    rng: np.random.Generator,
    train_csr_seen: dict[int, np.ndarray] | None = None,
    max_attempts: int = 8,
) -> np.ndarray:
    """Возвращает массив длины <= n_negatives с item_idx, которые не входят в позитивы пользователя."""
    seen = _seen_for_user(user, pos_train, pos_val, pos_test, train_csr_seen)
    seen_set = set(seen.tolist())

    needed = n_negatives
    collected: list[int] = []
    attempts = 0
    # сэмплируем партиями с запасом
    batch_size = max(needed * 2, 1024)
    while needed > 0 and attempts < max_attempts:
        sample = rng.integers(low=0, high=n_items, size=batch_size, dtype=np.int64)
        for s in sample:
            si = int(s)
            if si in seen_set:
                continue
            collected.append(si)
            seen_set.add(si)
            if len(collected) >= n_negatives:
                break
        needed = n_negatives - len(collected)
        attempts += 1

    return np.asarray(collected[:n_negatives], dtype=np.int32)


def sample_negatives_for_users(
    users: np.ndarray,
    n_items: int,
    n_negatives: int,
    pos_train: dict[int, np.ndarray],
    pos_val: dict[int, np.ndarray],
    pos_test: dict[int, np.ndarray],
    rng: np.random.Generator,
    train_csr_seen: dict[int, np.ndarray] | None = None,
) -> dict[int, np.ndarray]:
    """Семплирует негативы для группы пользователей."""
    out: dict[int, np.ndarray] = {}
    for u in users:
        out[int(u)] = sample_negatives_for_user(
            int(u),
            n_items=n_items,
            n_negatives=n_negatives,
            pos_train=pos_train,
            pos_val=pos_val,
            pos_test=pos_test,
            rng=rng,
            train_csr_seen=train_csr_seen,
        )
    return out
