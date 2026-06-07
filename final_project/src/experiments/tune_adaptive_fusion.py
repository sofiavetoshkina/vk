"""Подбор (α_cold_item, α_warm_item) для adaptive late fusion на validation.

Для каждого emb_dim:
  1) один раз обучаем ALS и ContentModel;
  2) полный перебор декартова произведения experiments.fusion_adaptive_alpha_grid;
  3) критерий выбора — NDCG@10 на группе ALL (см. metrics.csv, group=all);
  4) в CSV пишутся также метрики cold_item / warm_item (k=10) для каждой пары.

Результат: paths.adaptive_alpha_csv (столбец best=True для победителя по каждому emb_dim).
Файл подхватывает run_experiments.py для модели fusion_als_content_adaptive.
"""
from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from src.evaluation.evaluator import Evaluator
from src.experiments.run_experiments import _load_processed
from src.models.als import ALSModel
from src.models.content import ContentModel
from src.models.fusion import AdaptiveLateFusionModel
from src.utils.io import ensure_dir, load_yaml
from src.utils.seed import set_global_seed


def _metric_group(rows: list[dict], group: str, name: str, k: int) -> float:
    for r in rows:
        if r["group"] == group and r["metric"] == name and int(r["k"]) == k:
            return float(r["value"])
    return float("nan")


def tune_adaptive_fusion(cfg: dict) -> None:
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

    grid: list[float] = list(cfg["experiments"]["fusion_adaptive_alpha_grid"])
    emb_dims: list[int] = list(cfg["embeddings"]["dims"])

    out_path = Path(cfg["paths"]["adaptive_alpha_csv"])
    ensure_dir(out_path.parent)
    rows_out: list[dict] = []

    train_csr = artifacts["train_csr"]
    train_bin = artifacts["train_binary_csr"]
    embeddings = artifacts["embeddings"]
    cold_th = int(eval_cfg["cold_item_max_train"])

    als_cfg = cfg["models"]["als"]
    cnt_cfg = cfg["models"]["content"]
    fusion_cfg = cfg["models"]["fusion"]

    fieldnames = [
        "emb_dim",
        "alpha_cold_item",
        "alpha_warm_item",
        "split",
        "ndcg10_all",
        "ndcg10_cold_item",
        "ndcg10_warm_item",
        "recall10_all",
        "recall10_cold_item",
        "recall10_warm_item",
        "mrr10_all",
        "mrr10_cold_item",
        "mrr10_warm_item",
        "best",
    ]

    for emb_dim in emb_dims:
        print(f"[tune_adaptive_fusion] emb_dim={emb_dim}: обучаем ALS и Content ...")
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

        trials: list[tuple[float, float, float]] = []
        for ac, aw in itertools.product(grid, grid):
            fusion = AdaptiveLateFusionModel(
                cf_model=als,
                content_model=cnt,
                item_train_counts=artifacts["item_train_counts"],
                cold_item_max_train=cold_th,
                alpha_cold_item=ac,
                alpha_warm_item=aw,
                normalize_scores=fusion_cfg.get("normalize_scores", True),
            )
            rows_all = evaluator.evaluate(
                model=fusion,
                split="val",
                model_name="fusion_als_content_adaptive",
                emb_dim=emb_dim,
                seed=seed,
                progress=False,
            )
            rows_grp = evaluator.evaluate_groups(
                model=fusion,
                split="val",
                model_name="fusion_als_content_adaptive",
                emb_dim=emb_dim,
                seed=seed,
                progress=False,
            )
            ndcg10_all = _metric_group(rows_all, "all", "ndcg", 10)
            trials.append((ac, aw, ndcg10_all))

            row = {
                "emb_dim": emb_dim,
                "alpha_cold_item": ac,
                "alpha_warm_item": aw,
                "split": "val",
                "ndcg10_all": round(ndcg10_all, 6),
                "ndcg10_cold_item": round(_metric_group(rows_grp, "cold_item", "ndcg", 10), 6),
                "ndcg10_warm_item": round(_metric_group(rows_grp, "warm_item", "ndcg", 10), 6),
                "recall10_all": round(_metric_group(rows_all, "all", "recall", 10), 6),
                "recall10_cold_item": round(_metric_group(rows_grp, "cold_item", "recall", 10), 6),
                "recall10_warm_item": round(_metric_group(rows_grp, "warm_item", "recall", 10), 6),
                "mrr10_all": round(_metric_group(rows_all, "all", "mrr", 10), 6),
                "mrr10_cold_item": round(_metric_group(rows_grp, "cold_item", "mrr", 10), 6),
                "mrr10_warm_item": round(_metric_group(rows_grp, "warm_item", "mrr", 10), 6),
                "best": False,
            }
            rows_out.append(row)
            print(
                f"  α_cold={ac:.2f} α_warm={aw:.2f} → "
                f"NDCG@10 ALL={ndcg10_all:.4f} | "
                f"cold_item={row['ndcg10_cold_item']:.4f} warm_item={row['ndcg10_warm_item']:.4f}"
            )

        best_ac, best_aw, best_ndcg = max(
            trials,
            key=lambda t: (t[2] if not np.isnan(t[2]) else -1.0),
        )
        print(
            f"  >>> best для emb_dim={emb_dim}: α_cold={best_ac:.2f} α_warm={best_aw:.2f} "
            f"(NDCG@10 ALL={best_ndcg:.4f})"
        )
        for r in rows_out:
            if int(r["emb_dim"]) == emb_dim:
                r["best"] = (r["alpha_cold_item"] == best_ac and r["alpha_warm_item"] == best_aw)

    if out_path.exists():
        out_path.unlink()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_out:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"[tune_adaptive_fusion] saved → {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grid search α_cold/α_warm для adaptive fusion.")
    p.add_argument("--config", type=str, default="configs/base.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tune_adaptive_fusion(load_yaml(args.config))


if __name__ == "__main__":
    main()
