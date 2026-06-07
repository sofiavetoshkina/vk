"""Evaluator: считает метрики по пользователям с разрезом cold/warm.

API:
    ev = Evaluator(
        n_items=...,
        pos_train=..., pos_val=..., pos_test=...,
        ks=[10, 50], n_negatives=1000,
        cold_user_max_pos=5, warm_user_min_pos=20,
        cold_item_max_train=5, item_train_counts=...,
        rng_seed=42, max_eval_users=5000,
    )
    rows = ev.evaluate(model, split='val', model_name='als', emb_dim=None, seed=42)
    rows_grouped = ev.evaluate_groups(model, split='val', model_name='als', emb_dim=None, seed=42)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from tqdm import tqdm

from src.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from src.evaluation.sampling import sample_negatives_for_user
from src.models.base import BaseRecommender


METRIC_FUNCS = {
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "mrr": mrr_at_k,
}


@dataclass
class Evaluator:
    n_items: int
    pos_train: dict[int, np.ndarray]
    pos_val: dict[int, np.ndarray]
    pos_test: dict[int, np.ndarray]
    item_train_counts: np.ndarray  # (n_items,) — для cold-items
    ks: list[int] = field(default_factory=lambda: [10, 50])
    n_negatives: int = 1000
    cold_user_max_pos: int = 5
    warm_user_min_pos: int = 20
    cold_item_max_train: int = 5
    rng_seed: int = 42
    max_eval_users: int | None = 5000

    def _split_positives(self, split: str) -> dict[int, np.ndarray]:
        if split == "val":
            return self.pos_val
        if split == "test":
            return self.pos_test
        raise ValueError(f"Unknown split: {split}")

    def _select_users(self, split_positives: dict[int, np.ndarray]) -> np.ndarray:
        users = np.array(sorted(int(u) for u in split_positives.keys()), dtype=np.int32)
        if self.max_eval_users is not None and users.size > self.max_eval_users:
            rng = np.random.default_rng(self.rng_seed)
            users = np.sort(rng.choice(users, size=self.max_eval_users, replace=False))
        return users

    def _user_group(self, user: int) -> str:
        n = int(self.pos_train.get(user, np.empty(0, dtype=np.int32)).size)
        if n <= self.cold_user_max_pos:
            return "cold_user"
        if n >= self.warm_user_min_pos:
            return "warm_user"
        return "mid_user"

    def _evaluate_one_user(
        self,
        model: BaseRecommender,
        user: int,
        positives: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[tuple[str, int], float] | None:
        if positives.size == 0:
            return None

        negatives = sample_negatives_for_user(
            user=user,
            n_items=self.n_items,
            n_negatives=self.n_negatives,
            pos_train=self.pos_train,
            pos_val=self.pos_val,
            pos_test=self.pos_test,
            rng=rng,
        )
        candidates = np.concatenate([positives, negatives]).astype(np.int32)
        if candidates.size == 0:
            return None

        scores = model.score_candidates(user, candidates)
        order = np.argsort(-scores, kind="stable")
        ranked = candidates[order]

        out: dict[tuple[str, int], float] = {}
        for k in self.ks:
            for name, fn in METRIC_FUNCS.items():
                out[(name, k)] = fn(ranked, positives, k)
        return out

    def evaluate(
        self,
        model: BaseRecommender,
        split: str,
        model_name: str,
        emb_dim: int | None,
        seed: int,
        progress: bool = True,
    ) -> list[dict]:
        """Метрики усреднены по пользователям split-а (без разрезов)."""
        split_pos = self._split_positives(split)
        users = self._select_users(split_pos)

        per_user: list[dict[tuple[str, int], float]] = []
        rng = np.random.default_rng(self.rng_seed + seed * 1000)

        iterator: Iterable[int] = users.tolist()
        if progress:
            iterator = tqdm(iterator, desc=f"eval {model_name} {split}", unit="user", leave=False)

        for u in iterator:
            res = self._evaluate_one_user(model, int(u), split_pos[int(u)], rng)
            if res is not None:
                per_user.append(res)

        if not per_user:
            return []

        rows = []
        for k in self.ks:
            for name in METRIC_FUNCS:
                vals = np.array([d[(name, k)] for d in per_user], dtype=np.float32)
                rows.append(
                    {
                        "model": model_name,
                        "emb_dim": emb_dim if emb_dim is not None else "",
                        "seed": seed,
                        "split": split,
                        "group": "all",
                        "metric": name,
                        "k": k,
                        "n_users": len(per_user),
                        "value": float(vals.mean()),
                    }
                )
        return rows

    def evaluate_groups(
        self,
        model: BaseRecommender,
        split: str,
        model_name: str,
        emb_dim: int | None,
        seed: int,
        progress: bool = True,
    ) -> list[dict]:
        """Метрики в разрезе cold_user / warm_user / cold_item / warm_item.

        cold_item: в positives остаются только items с train_count <= cold_item_max_train.
        warm_item: только items с train_count > cold_item_max_train (дополнение к cold_item).
        Если после фильтра нет позитивов — пользователь не учитывается в этой группе.
        """
        split_pos = self._split_positives(split)
        users = self._select_users(split_pos)

        cold_items_set = set(
            np.flatnonzero(self.item_train_counts <= self.cold_item_max_train).tolist()
        )

        warm_items_set = set(
            int(i)
            for i in np.flatnonzero(self.item_train_counts > self.cold_item_max_train).tolist()
        )

        # копим per_user: { group: list[ {(metric,k): val} ] }
        per_group: dict[str, list[dict[tuple[str, int], float]]] = {
            "cold_user": [],
            "warm_user": [],
            "cold_item": [],
            "warm_item": [],
        }

        rng = np.random.default_rng(self.rng_seed + seed * 1000 + 7)

        iterator: Iterable[int] = users.tolist()
        if progress:
            iterator = tqdm(
                iterator, desc=f"eval-grp {model_name} {split}", unit="user", leave=False
            )

        for u in iterator:
            user = int(u)
            positives = split_pos[user]
            if positives.size == 0:
                continue

            negatives = sample_negatives_for_user(
                user=user,
                n_items=self.n_items,
                n_negatives=self.n_negatives,
                pos_train=self.pos_train,
                pos_val=self.pos_val,
                pos_test=self.pos_test,
                rng=rng,
            )
            candidates = np.concatenate([positives, negatives]).astype(np.int32)
            scores = model.score_candidates(user, candidates)
            order = np.argsort(-scores, kind="stable")
            ranked = candidates[order]

            grp = self._user_group(user)
            if grp in per_group:
                row = {}
                for k in self.ks:
                    for name, fn in METRIC_FUNCS.items():
                        row[(name, k)] = fn(ranked, positives, k)
                per_group[grp].append(row)

            cold_pos = np.array(
                [int(p) for p in positives.tolist() if int(p) in cold_items_set],
                dtype=np.int32,
            )
            if cold_pos.size > 0:
                row = {}
                for k in self.ks:
                    for name, fn in METRIC_FUNCS.items():
                        row[(name, k)] = fn(ranked, cold_pos, k)
                per_group["cold_item"].append(row)

            warm_pos = np.array(
                [int(p) for p in positives.tolist() if int(p) in warm_items_set],
                dtype=np.int32,
            )
            if warm_pos.size > 0:
                row = {}
                for k in self.ks:
                    for name, fn in METRIC_FUNCS.items():
                        row[(name, k)] = fn(ranked, warm_pos, k)
                per_group["warm_item"].append(row)

        rows = []
        for grp, vals_list in per_group.items():
            if not vals_list:
                continue
            for k in self.ks:
                for name in METRIC_FUNCS:
                    vals = np.array([d[(name, k)] for d in vals_list], dtype=np.float32)
                    rows.append(
                        {
                            "model": model_name,
                            "emb_dim": emb_dim if emb_dim is not None else "",
                            "seed": seed,
                            "split": split,
                            "group": grp,
                            "metric": name,
                            "k": k,
                            "n_users": len(vals_list),
                            "value": float(vals.mean()),
                        }
                    )
        return rows
