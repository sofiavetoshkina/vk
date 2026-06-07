"""Запуск всех экспериментов: модели × emb_dim × seeds → metrics CSV.

Из конфига берёт список моделей, размерности эмбеддингов и seed-ы, формирует
сетку прогонов и собирает результаты в:
    results/metrics.csv           — общие метрики по всем пользователям split-а
    results/metrics_by_group.csv  — то же в разрезе групп (cold/warm users и items)

Колонки `alpha`, `alpha_cold_item`, `alpha_warm_item` заполняются для соответствующих гибридов.

Пример запуска (вся сетка):
    python -m src.experiments.run_experiments --config configs/base.yaml

Ограничить набор моделей или seeds:
    python -m src.experiments.run_experiments --models als content --seeds 42
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.evaluation.evaluator import Evaluator
from src.models.als import ALSModel
from src.models.base import BaseRecommender
from src.models.content import ContentModel
from src.models.fusion import AdaptiveLateFusionModel, LateFusionModel
from src.models.itemknn import ItemKNNModel
from src.models.popularity import PopularityModel
from src.utils.io import (
    ProcessedPaths,
    ensure_dir,
    load_json,
    load_sparse,
    load_yaml,
)
from src.utils.seed import set_global_seed


# --------------------------------------------------------------------------- #
#                              loading артефактов                              #
# --------------------------------------------------------------------------- #


def _load_processed(processed_dir: str | Path):
    proc = ProcessedPaths(Path(processed_dir))
    mappings = load_json(proc.mappings_json)
    n_users = int(mappings["n_users"])
    n_items = int(mappings["n_items"])

    train_csr = load_sparse(proc.train_csr)
    train_binary_csr = load_sparse(proc.train_binary_csr)

    embeddings = np.load(str(proc.embeddings))["embeddings"]
    item_train_counts = np.load(str(proc.item_train_counts))["counts"]

    from src.preprocess import load_positives  # локальный импорт, чтобы избежать циклов

    pos_train = load_positives(proc.positives_train)
    pos_val = load_positives(proc.positives_val)
    pos_test = load_positives(proc.positives_test)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "train_csr": train_csr,
        "train_binary_csr": train_binary_csr,
        "embeddings": embeddings,
        "item_train_counts": item_train_counts,
        "pos_train": pos_train,
        "pos_val": pos_val,
        "pos_test": pos_test,
    }


# --------------------------------------------------------------------------- #
#                                 фабрики моделей                              #
# --------------------------------------------------------------------------- #


def _make_model(name: str, cfg: dict, emb_dim: int | None) -> BaseRecommender:
    if name == "popularity":
        return PopularityModel()
    if name == "itemknn":
        m_cfg = cfg["models"]["itemknn"]
        return ItemKNNModel(
            k_neighbors=m_cfg.get("k_neighbors", 200),
            similarity=m_cfg.get("similarity", "cosine"),
        )
    if name == "als":
        m_cfg = cfg["models"]["als"]
        return ALSModel(
            factors=m_cfg.get("factors", 64),
            regularization=m_cfg.get("regularization", 0.05),
            iterations=m_cfg.get("iterations", 15),
            use_gpu=m_cfg.get("use_gpu", False),
        )
    if name == "content":
        m_cfg = cfg["models"]["content"]
        return ContentModel(
            emb_dim=emb_dim,
            aggregation=m_cfg.get("user_profile_aggregation", "mean"),
        )
    raise ValueError(f"Unknown model: {name}")


def _train_als_content(
    cfg: dict,
    emb_dim: int,
    train_csr,
    train_binary_csr,
    embeddings,
    seed: int,
) -> tuple[ALSModel, ContentModel]:
    cf = ALSModel(
        factors=cfg["models"]["als"].get("factors", 64),
        regularization=cfg["models"]["als"].get("regularization", 0.05),
        iterations=cfg["models"]["als"].get("iterations", 15),
        use_gpu=cfg["models"]["als"].get("use_gpu", False),
    )
    cf.fit(train_csr, train_binary_csr=train_binary_csr, item_embeddings=embeddings, seed=seed)

    cnt = ContentModel(
        emb_dim=emb_dim,
        aggregation=cfg["models"]["content"].get("user_profile_aggregation", "mean"),
    )
    cnt.fit(train_csr, train_binary_csr=train_binary_csr, item_embeddings=embeddings, seed=seed)
    return cf, cnt


def _make_fusion(
    cfg: dict, emb_dim: int, alpha: float, train_csr, train_binary_csr, embeddings, seed: int
) -> LateFusionModel:
    cf, cnt = _train_als_content(cfg, emb_dim, train_csr, train_binary_csr, embeddings, seed)
    return LateFusionModel(
        cf_model=cf,
        content_model=cnt,
        alpha=alpha,
        normalize_scores=cfg["models"]["fusion"].get("normalize_scores", True),
    )


def _make_adaptive_fusion(
    cfg: dict,
    emb_dim: int,
    alpha_cold_item: float,
    alpha_warm_item: float,
    train_csr,
    train_binary_csr,
    embeddings,
    item_train_counts: np.ndarray,
    cold_item_max_train: int,
    seed: int,
) -> AdaptiveLateFusionModel:
    cf, cnt = _train_als_content(cfg, emb_dim, train_csr, train_binary_csr, embeddings, seed)
    return AdaptiveLateFusionModel(
        cf_model=cf,
        content_model=cnt,
        item_train_counts=item_train_counts,
        cold_item_max_train=cold_item_max_train,
        alpha_cold_item=alpha_cold_item,
        alpha_warm_item=alpha_warm_item,
        normalize_scores=cfg["models"]["fusion"].get("normalize_scores", True),
    )


# --------------------------------------------------------------------------- #
#                                запись CSV                                    #
# --------------------------------------------------------------------------- #


METRICS_FIELDS = [
    "model",
    "emb_dim",
    "seed",
    "split",
    "group",
    "metric",
    "k",
    "n_users",
    "value",
    "alpha",
    "alpha_cold_item",
    "alpha_warm_item",
    "elapsed_sec",
]


def _write_rows(rows: list[dict], path: Path) -> None:
    ensure_dir(path.parent)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if write_header:
            writer.writeheader()
        for r in rows:
            full = {k: r.get(k, "") for k in METRICS_FIELDS}
            writer.writerow(full)


def _annotate(
    rows: list[dict],
    elapsed_sec: float,
    *,
    alpha: float | None = None,
    alpha_cold_item: float | None = None,
    alpha_warm_item: float | None = None,
) -> list[dict]:
    for r in rows:
        r["alpha"] = alpha if alpha is not None else ""
        r["alpha_cold_item"] = alpha_cold_item if alpha_cold_item is not None else ""
        r["alpha_warm_item"] = alpha_warm_item if alpha_warm_item is not None else ""
        r["elapsed_sec"] = round(elapsed_sec, 3)
    return rows


# --------------------------------------------------------------------------- #
#                                  один прогон                                 #
# --------------------------------------------------------------------------- #


def _run_single(
    model_name: str,
    emb_dim: int | None,
    seed: int,
    cfg: dict,
    artifacts: dict,
    evaluator: Evaluator,
    metrics_csv: Path,
    by_group_csv: Path,
    fusion_alpha: float | None = None,
    fusion_alpha_cold: float | None = None,
    fusion_alpha_warm: float | None = None,
    splits: tuple[str, ...] = ("val", "test"),
) -> None:
    """Обучаем модель и сразу считаем метрики на val/test."""
    set_global_seed(seed)
    train_csr: sp.csr_matrix = artifacts["train_csr"]
    train_bin: sp.csr_matrix = artifacts["train_binary_csr"]
    embeddings: np.ndarray = artifacts["embeddings"]

    started = time.time()
    if model_name == "fusion_als_content":
        if emb_dim is None:
            emb_dim = int(cfg["embeddings"]["default_dim"])
        alpha = fusion_alpha if fusion_alpha is not None else 0.5
        model = _make_fusion(cfg, emb_dim, alpha, train_csr, train_bin, embeddings, seed)
    elif model_name == "fusion_als_content_adaptive":
        if emb_dim is None:
            emb_dim = int(cfg["embeddings"]["default_dim"])
        ac = fusion_alpha_cold if fusion_alpha_cold is not None else 0.5
        aw = fusion_alpha_warm if fusion_alpha_warm is not None else 0.5
        eval_cfg = cfg["evaluation"]
        model = _make_adaptive_fusion(
            cfg,
            emb_dim,
            ac,
            aw,
            train_csr,
            train_bin,
            embeddings,
            artifacts["item_train_counts"],
            int(eval_cfg["cold_item_max_train"]),
            seed,
        )
    else:
        model = _make_model(model_name, cfg, emb_dim)
        model.fit(
            train_csr,
            train_binary_csr=train_bin,
            item_embeddings=embeddings,
            seed=seed,
        )
    fit_elapsed = time.time() - started

    for split in splits:
        eval_started = time.time()
        rows = evaluator.evaluate(
            model=model,
            split=split,
            model_name=model_name,
            emb_dim=emb_dim,
            seed=seed,
        )
        rows_grp = evaluator.evaluate_groups(
            model=model,
            split=split,
            model_name=model_name,
            emb_dim=emb_dim,
            seed=seed,
        )
        eval_elapsed = time.time() - eval_started
        elapsed = fit_elapsed + eval_elapsed

        rows = _annotate(
            rows,
            elapsed,
            alpha=fusion_alpha,
            alpha_cold_item=fusion_alpha_cold,
            alpha_warm_item=fusion_alpha_warm,
        )
        rows_grp = _annotate(
            rows_grp,
            elapsed,
            alpha=fusion_alpha,
            alpha_cold_item=fusion_alpha_cold,
            alpha_warm_item=fusion_alpha_warm,
        )

        _write_rows(rows, metrics_csv)
        _write_rows(rows_grp, by_group_csv)

        if rows:
            ndcg10 = next(
                (r["value"] for r in rows if r["metric"] == "ndcg" and r["k"] == 10), None
            )
            if model_name == "fusion_als_content_adaptive":
                ac_s = f"{fusion_alpha_cold}" if fusion_alpha_cold is not None else "?"
                aw_s = f"{fusion_alpha_warm}" if fusion_alpha_warm is not None else "?"
                alpha_s = f"α_cold={ac_s} α_warm={aw_s}"
            else:
                alpha_s = f"alpha={fusion_alpha}"
            print(
                f"  [{split}] {model_name:<28} dim={emb_dim} seed={seed} "
                f"{alpha_s} → NDCG@10={ndcg10:.4f} (fit+eval {elapsed:.1f}s)"
            )


# --------------------------------------------------------------------------- #
#                                grid runner                                   #
# --------------------------------------------------------------------------- #


def _load_adaptive_alpha_table(path: Path) -> dict[int, tuple[float, float]]:
    """Читает adaptive tuning CSV → {emb_dim: (α_cold_item, α_warm_item)}."""
    if not path.exists():
        return {}
    out: dict[int, tuple[float, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if row.get("best") in ("True", "true", "1"):
                    out[int(row["emb_dim"])] = (
                        float(row["alpha_cold_item"]),
                        float(row["alpha_warm_item"]),
                    )
            except (ValueError, KeyError):
                continue
    return out


def _load_alpha_table(path: Path) -> dict[int, float]:
    """Читает results/fusion_alpha_tuning.csv → {emb_dim: best_alpha}."""
    if not path.exists():
        return {}
    out: dict[int, float] = {}
    import csv as _csv

    with open(path, "r", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            try:
                if row.get("best") in ("True", "true", "1"):
                    out[int(row["emb_dim"])] = float(row["alpha"])
            except (ValueError, KeyError):
                continue
    return out


def run_grid(cfg: dict, models: list[str], seeds: list[int], emb_dims: list[int]) -> None:
    artifacts = _load_processed(cfg["dataset"]["processed_dir"])
    eval_cfg = cfg["evaluation"]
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
        rng_seed=int(seeds[0]) if seeds else 42,
        max_eval_users=eval_cfg.get("max_eval_users"),
    )

    metrics_csv = Path(cfg["paths"]["metrics_csv"])
    by_group_csv = Path(cfg["paths"]["metrics_by_group_csv"])
    alpha_csv = Path(cfg["paths"]["alpha_csv"])
    adaptive_alpha_csv = Path(cfg["paths"]["adaptive_alpha_csv"])
    if metrics_csv.exists():
        metrics_csv.unlink()
    if by_group_csv.exists():
        by_group_csv.unlink()

    alpha_table = _load_alpha_table(alpha_csv)
    if alpha_table:
        print(f"[run_experiments] using tuned fusion alphas: {alpha_table}")

    adaptive_alpha_table = _load_adaptive_alpha_table(adaptive_alpha_csv)
    if adaptive_alpha_table:
        print(f"[run_experiments] using tuned adaptive fusion: {adaptive_alpha_table}")

    splits_avail: list[str] = ["val"]
    if any(len(v) > 0 for v in artifacts["pos_test"].values()):
        splits_avail.append("test")

    for model_name in models:
        if model_name in {"content", "fusion_als_content", "fusion_als_content_adaptive"}:
            dims_to_run = emb_dims
        else:
            dims_to_run = [None]

        for emb_dim in dims_to_run:
            for seed in seeds:
                fusion_alpha = None
                fusion_alpha_cold = None
                fusion_alpha_warm = None
                if model_name == "fusion_als_content":
                    fusion_alpha = alpha_table.get(
                        int(emb_dim) if emb_dim is not None else -1, 0.5
                    )
                elif model_name == "fusion_als_content_adaptive":
                    ed = int(emb_dim) if emb_dim is not None else -1
                    fusion_alpha_cold, fusion_alpha_warm = adaptive_alpha_table.get(
                        ed, (0.5, 0.5)
                    )
                    if ed not in adaptive_alpha_table:
                        print(
                            f"[run_experiments] WARNING: нет best-строки в "
                            f"{adaptive_alpha_csv} для emb_dim={emb_dim}; "
                            f"берём α_cold=α_warm=0.5 (запустите tune_adaptive_fusion)"
                        )

                print(
                    f"[run_experiments] model={model_name} emb_dim={emb_dim} seed={seed} "
                    f"alpha={fusion_alpha} alpha_cold={fusion_alpha_cold} "
                    f"alpha_warm={fusion_alpha_warm}"
                )
                _run_single(
                    model_name=model_name,
                    emb_dim=emb_dim,
                    seed=seed,
                    cfg=cfg,
                    artifacts=artifacts,
                    evaluator=evaluator,
                    metrics_csv=metrics_csv,
                    by_group_csv=by_group_csv,
                    fusion_alpha=fusion_alpha,
                    fusion_alpha_cold=fusion_alpha_cold,
                    fusion_alpha_warm=fusion_alpha_warm,
                    splits=tuple(splits_avail),
                )

    print(f"[run_experiments] done. CSV: {metrics_csv}, {by_group_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Прогон экспериментов на сетке.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Подмножество моделей; по умолчанию из конфига experiments.models.",
    )
    parser.add_argument(
        "--seeds",
        nargs="*",
        type=int,
        default=None,
        help="Подмножество seeds; по умолчанию из конфига experiments.seeds.",
    )
    parser.add_argument(
        "--emb-dims",
        nargs="*",
        type=int,
        default=None,
        help="Подмножество размерностей эмбеддинга; по умолчанию из конфига embeddings.dims.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    models = args.models or cfg["experiments"]["models"]
    seeds = args.seeds or cfg["experiments"]["seeds"]
    emb_dims = args.emb_dims or cfg["embeddings"]["dims"]
    run_grid(cfg, models=models, seeds=seeds, emb_dims=emb_dims)


if __name__ == "__main__":
    main()
