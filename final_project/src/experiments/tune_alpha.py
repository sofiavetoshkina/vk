"""Подбор alpha для late fusion на validation.

Для каждого emb_dim из конфига:
  1) обучаем ALS и ContentModel один раз;
  2) перебираем alpha из experiments.fusion_alpha_grid;
  3) оцениваем NDCG@10 на validation;
  4) выбираем лучший alpha.

Результат сохраняется в results/fusion_alpha_tuning.csv с колонкой best=True.
Этот файл потом подхватывает run_experiments.py.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation.evaluator import Evaluator
from src.experiments.run_experiments import _load_processed
from src.models.als import ALSModel
from src.models.content import ContentModel
from src.models.fusion import LateFusionModel
from src.utils.io import ensure_dir, load_yaml
from src.utils.seed import set_global_seed


def _ndcg10_value(rows: list[dict]) -> float:
    for r in rows:
        if r["metric"] == "ndcg" and r["k"] == 10:
            return float(r["value"])
    return float("nan")


def tune_alpha(cfg: dict) -> None:
    artifacts = _load_processed(cfg["dataset"]["processed_dir"])
    eval_cfg = cfg["evaluation"]
    seeds = cfg["experiments"]["seeds"]
    seed = int(seeds[0]) if seeds else 42
    set_global_seed(seed)

    evaluator = Evaluator(
        n_items=artifacts["n_items"],
        pos_train=artifacts["pos_train"],
        pos_val=artifacts["pos_val"],
        pos_test=artifacts["pos_test"],
        item_train_counts=artifacts["item_train_counts"],
        ks=list(eval_cfg["ks"]),
        n_negatives=int(eval_cfg["n_negatives"]),
        cold_user_max_pos=int(eval_cfg["cold_user_max_pos"]),
        warm_user_min_pos=int(eval_cfg["warm_user_min_pos"]),
        cold_item_max_train=int(eval_cfg["cold_item_max_train"]),
        rng_seed=seed,
        max_eval_users=eval_cfg.get("max_eval_users"),
    )

    alpha_grid: list[float] = list(cfg["experiments"]["fusion_alpha_grid"])
    emb_dims: list[int] = list(cfg["embeddings"]["dims"])

    out_path = Path(cfg["paths"]["alpha_csv"])
    ensure_dir(out_path.parent)
    rows_out: list[dict] = []

    train_csr = artifacts["train_csr"]
    train_bin = artifacts["train_binary_csr"]
    embeddings = artifacts["embeddings"]

    als_cfg = cfg["models"]["als"]
    cnt_cfg = cfg["models"]["content"]
    fusion_cfg = cfg["models"]["fusion"]

    for emb_dim in emb_dims:
        print(f"[tune_alpha] emb_dim={emb_dim}: обучаем ALS и Content ...")
        als = ALSModel(
            factors=als_cfg.get("factors", 64),
            regularization=als_cfg.get("regularization", 0.05),
            iterations=als_cfg.get("iterations", 15),
            use_gpu=als_cfg.get("use_gpu", False),
        )
        als.fit(train_csr, train_binary_csr=train_bin, item_embeddings=embeddings, seed=seed)

        cnt = ContentModel(
            emb_dim=emb_dim,
            aggregation=cnt_cfg.get("user_profile_aggregation", "mean"),
        )
        cnt.fit(train_csr, train_binary_csr=train_bin, item_embeddings=embeddings, seed=seed)

        scores: list[tuple[float, float]] = []
        for alpha in alpha_grid:
            fusion = LateFusionModel(
                cf_model=als,
                content_model=cnt,
                alpha=alpha,
                normalize_scores=fusion_cfg.get("normalize_scores", True),
            )
            rows = evaluator.evaluate(
                model=fusion,
                split="val",
                model_name="fusion_als_content",
                emb_dim=emb_dim,
                seed=seed,
                progress=False,
            )
            ndcg10 = _ndcg10_value(rows)
            scores.append((alpha, ndcg10))
            print(f"  alpha={alpha:.2f} → NDCG@10(val)={ndcg10:.4f}")

        best_alpha, best_score = max(scores, key=lambda x: (x[1] if not np.isnan(x[1]) else -1.0))
        print(f"  >>> best alpha for emb_dim={emb_dim}: {best_alpha:.2f} (NDCG@10={best_score:.4f})")
        if best_alpha >= 1.0 - 1e-9:
            print(
                "     (при α=1 late fusion совпадает с чистым ALS — контентный сигнал в итоговый скор не входит)"
            )

        for alpha, ndcg10 in scores:
            rows_out.append(
                {
                    "emb_dim": emb_dim,
                    "alpha": alpha,
                    "metric": "ndcg",
                    "k": 10,
                    "split": "val",
                    "value": round(ndcg10, 6),
                    "best": (alpha == best_alpha),
                }
            )

    if out_path.exists():
        out_path.unlink()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["emb_dim", "alpha", "metric", "k", "split", "value", "best"]
        )
        writer.writeheader()
        for r in rows_out:
            writer.writerow(r)
    print(f"[tune_alpha] saved → {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Подбор alpha для late fusion.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    tune_alpha(cfg)


if __name__ == "__main__":
    main()
