"""Построение базовых графиков по results/metrics.csv.

Используем только matplotlib (без seaborn) — меньше зависимостей.
Сохраняем PNG в results/plots/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _aggregate(df: pd.DataFrame, by: list[str], value: str = "value") -> pd.DataFrame:
    grouped = df.groupby(by, dropna=False)[value].agg(["mean", "std"]).reset_index()
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def _model_label(row: pd.Series) -> str:
    name = str(row["model"])
    dim = row.get("emb_dim", "")
    if pd.notna(dim) and str(dim) not in ("", "nan"):
        return f"{name}@d{int(dim)}"
    return name


def plot_models_ndcg10(metrics: pd.DataFrame, out_path: Path) -> Path:
    """Bar-plot: NDCG@10 на test для каждой модели (mean ± std по seeds, max по emb_dim)."""
    sub = metrics[
        (metrics["metric"] == "ndcg")
        & (metrics["k"] == 10)
        & (metrics["split"] == "test")
        & (metrics["group"] == "all")
    ].copy()
    if sub.empty:
        sub = metrics[
            (metrics["metric"] == "ndcg")
            & (metrics["k"] == 10)
            & (metrics["split"] == "val")
            & (metrics["group"] == "all")
        ].copy()
    if sub.empty:
        return out_path

    sub["emb_dim_int"] = pd.to_numeric(sub["emb_dim"], errors="coerce").fillna(-1)
    grouped = _aggregate(sub, ["model", "emb_dim_int"])
    # для моделей без emb_dim — одна строка; для остальных — берём лучший emb_dim по mean
    grouped = grouped.sort_values("mean", ascending=False)
    grouped = grouped.drop_duplicates(subset=["model"], keep="first")

    grouped = grouped.sort_values("mean", ascending=True)
    labels = [
        _model_label(pd.Series({"model": r["model"], "emb_dim": r["emb_dim_int"]}))
        for _, r in grouped.iterrows()
    ]
    means = grouped["mean"].to_numpy()
    stds = grouped["std"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=stds, color="#3776ab", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("NDCG@10 (test)")
    ax.set_title("Сравнение моделей: NDCG@10 на test (лучший emb_dim)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_emb_dim_effect(metrics: pd.DataFrame, out_path: Path) -> Path:
    """NDCG@10 vs emb_dim: content и fusion; горизонтальная полоса — ALS (тот же split).

    Важно для интерпретации: ALS не зависит от emb_dim (одна и та же CF-модель).
    Если на validation выбрано α=1, fusion численно совпадает с ALS — большой зазор
    между синей (content) и оранжевой (fusion) линией отражает слабость **чистого
    контента** на этой выборке, а не «×10 от эмбеддингов в гибриде».
    """
    sub = metrics[
        (metrics["metric"] == "ndcg")
        & (metrics["k"] == 10)
        & (metrics["split"] == "test")
        & (metrics["group"] == "all")
        & (metrics["model"].isin(["content", "fusion_als_content"]))
    ].copy()
    if sub.empty:
        sub = metrics[
            (metrics["metric"] == "ndcg")
            & (metrics["k"] == 10)
            & (metrics["split"] == "val")
            & (metrics["group"] == "all")
            & (metrics["model"].isin(["content", "fusion_als_content"]))
        ].copy()
    if sub.empty:
        return out_path

    split_used = str(sub["split"].iloc[0])

    sub["emb_dim_int"] = pd.to_numeric(sub["emb_dim"], errors="coerce")
    sub = sub.dropna(subset=["emb_dim_int"])
    grouped = _aggregate(sub, ["model", "emb_dim_int"])

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for model_name, color in [("content", "#3776ab"), ("fusion_als_content", "#d95f02")]:
        m = grouped[grouped["model"] == model_name].sort_values("emb_dim_int")
        if m.empty:
            continue
        ax.errorbar(
            m["emb_dim_int"],
            m["mean"],
            yerr=m["std"],
            marker="o",
            label=model_name,
            color=color,
            capsize=3,
            zorder=3,
        )

    ax.set_xlabel("emb_dim (первые N компонент контентного эмбеддинга)")
    ax.set_ylabel(f"NDCG@10 ({split_used})")
    ax.set_title("Content и fusion vs emb_dim (пунктир — ALS на той же выборке)")
    ax.set_xscale("log", base=2)
    dims_sorted = sorted(grouped["emb_dim_int"].unique())
    ax.set_xticks(dims_sorted)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    als_sub = metrics[
        (metrics["model"] == "als")
        & (metrics["split"] == split_used)
        & (metrics["group"] == "all")
        & (metrics["metric"] == "ndcg")
        & (metrics["k"] == 10)
    ]
    if not als_sub.empty:
        am = float(als_sub["value"].mean())
        astd = float(als_sub["value"].std())
        x0, x1 = ax.get_xlim()
        ax.fill_between(
            [x0, x1],
            am - astd,
            am + astd,
            facecolor="#555555",
            alpha=0.15,
            zorder=1,
        )
        ax.axhline(
            am,
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            zorder=2,
            label="ALS (база CF, mean; полоса — std по seeds)",
        )

    ax.grid(linestyle="--", alpha=0.5, zorder=0)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fusion_gain_over_als(metrics: pd.DataFrame, out_path: Path) -> Path:
    """Δ NDCG@10 = fusion − ALS при каждом seed; по оси X — emb_dim (лог₂).

    Показывает реальный вклад гибрида относительно чистого ALS при подобранном α.
    При α=1 ожидаем Δ≈0; при малых α доминирует content — Δ может быть заметно отличным от нуля или отрицательным.
    """
    split = "test" if (metrics["split"] == "test").any() else "val"
    sub_f = metrics[
        (metrics["model"] == "fusion_als_content")
        & (metrics["split"] == split)
        & (metrics["group"] == "all")
        & (metrics["metric"] == "ndcg")
        & (metrics["k"] == 10)
    ].copy()
    sub_a = metrics[
        (metrics["model"] == "als")
        & (metrics["split"] == split)
        & (metrics["group"] == "all")
        & (metrics["metric"] == "ndcg")
        & (metrics["k"] == 10)
    ][["seed", "value"]].rename(columns={"value": "als_ndcg"})
    if sub_f.empty or sub_a.empty:
        return out_path

    sub_f["emb_dim_int"] = pd.to_numeric(sub_f["emb_dim"], errors="coerce")
    sub_f = sub_f.dropna(subset=["emb_dim_int"])
    merged = sub_f.merge(sub_a, on="seed", how="inner")
    if merged.empty:
        return out_path

    merged["gain"] = merged["value"].astype(float) - merged["als_ndcg"].astype(float)
    agg = (
        merged.groupby("emb_dim_int", as_index=False)["gain"]
        .agg(mean="mean", std="std")
        .sort_values("emb_dim_int")
    )
    agg["std"] = agg["std"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.axhline(0.0, color="#888888", linestyle="-", linewidth=1.0)
    ax.errorbar(
        agg["emb_dim_int"],
        agg["mean"],
        yerr=agg["std"],
        marker="s",
        color="#d95f02",
        capsize=3,
        linewidth=1.5,
    )
    ax.set_xlabel("emb_dim")
    ax.set_ylabel(f"Δ NDCG@10 (fusion − ALS), {split}")
    ax.set_title("Прирост fusion относительно ALS (те же seed и пользователи)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(agg["emb_dim_int"].unique()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cold_vs_warm(metrics_grp: pd.DataFrame, out_path: Path) -> Path:
    """Сравнение моделей по NDCG@10 на cold_user vs warm_user (test)."""
    split = "test" if (metrics_grp["split"] == "test").any() else "val"
    sub = metrics_grp[
        (metrics_grp["metric"] == "ndcg")
        & (metrics_grp["k"] == 10)
        & (metrics_grp["split"] == split)
        & (metrics_grp["group"].isin(["cold_user", "warm_user"]))
    ].copy()
    if sub.empty:
        return out_path

    sub["emb_dim_int"] = pd.to_numeric(sub["emb_dim"], errors="coerce").fillna(-1)
    grouped = _aggregate(sub, ["model", "emb_dim_int", "group"])
    # для каждой (model, group) — лучший emb_dim
    grouped = grouped.sort_values("mean", ascending=False)
    grouped = grouped.drop_duplicates(subset=["model", "group"], keep="first")

    models = sorted(grouped["model"].unique())
    cold = (
        grouped[grouped["group"] == "cold_user"]
        .set_index("model")
        .reindex(models)
    )
    warm = (
        grouped[grouped["group"] == "warm_user"]
        .set_index("model")
        .reindex(models)
    )

    x = np.arange(len(models))
    width = 0.4

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(
        x - width / 2,
        cold["mean"].fillna(0),
        width,
        yerr=cold["std"].fillna(0),
        label="cold users (≤5 pos)",
        color="#1b9e77",
    )
    ax.bar(
        x + width / 2,
        warm["mean"].fillna(0),
        width,
        yerr=warm["std"].fillna(0),
        label="warm users (≥20 pos)",
        color="#d95f02",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel(f"NDCG@10 ({split})")
    ax.set_title("Cold vs Warm users")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def make_all_plots(
    metrics_csv: Path, by_group_csv: Path, out_dir: Path
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(metrics_csv)
    metrics_grp = pd.read_csv(by_group_csv)

    plots = {}
    plots["models_ndcg10"] = plot_models_ndcg10(metrics, out_dir / "models_ndcg10.png")
    plots["emb_dim_effect"] = plot_emb_dim_effect(metrics, out_dir / "emb_dim_effect.png")
    plots["fusion_gain_vs_als"] = plot_fusion_gain_over_als(
        metrics, out_dir / "fusion_gain_vs_als.png"
    )
    plots["cold_vs_warm"] = plot_cold_vs_warm(metrics_grp, out_dir / "cold_vs_warm.png")
    return plots


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Построение графиков по CSV-метрикам.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    from src.utils.io import load_yaml

    args = parse_args()
    cfg = load_yaml(args.config)

    metrics_csv = Path(cfg["paths"]["metrics_csv"])
    by_group_csv = Path(cfg["paths"]["metrics_by_group_csv"])
    out_dir = Path(cfg["paths"]["plots_dir"])

    plots = make_all_plots(metrics_csv, by_group_csv, out_dir)
    print("[plots] saved:")
    for name, path in plots.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
