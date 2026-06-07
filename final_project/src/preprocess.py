"""Препроцессинг VK-LSVD: маппинги, sparse-матрицы, позитивы, эмбеддинги.

Артефакты (по умолчанию в data/processed/):
  - mappings.json            — маппинги user_id->idx, item_id->idx + размеры
  - train_csr.npz            — sparse weighted CSR (users x items)
  - train_binary_csr.npz     — sparse 0/1 матрица позитивов train
  - positives_train.npz      — для каждого user: список item_idx (для cold-разрезов)
  - positives_val.npz        — для каждого user: список item_idx
  - positives_test.npz       — для каждого user: список item_idx
  - item_embeddings.npz      — float32[n_items, 64], L2-нормированы (если включено)
  - item_train_counts.npz    — сколько позитивных train-взаимодействий у каждого item
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.datasets import (
    INTERACTION_COLUMNS,
    read_interactions,
    read_item_embeddings,
)
from src.utils.io import (
    ProcessedPaths,
    ensure_dir,
    load_yaml,
    save_json,
    save_npz,
    save_sparse,
)


# --------------------------------------------------------------------------- #
#                                   helpers                                    #
# --------------------------------------------------------------------------- #


def _build_id_mapping(ids: np.ndarray) -> dict[int, int]:
    """Уникальные id -> непрерывный idx 0..n-1.

    Делает int(...) явно, чтобы json мог сериализовать ключи.
    """
    unique = np.unique(ids)
    return {int(v): int(i) for i, v in enumerate(unique)}


def _map_to_idx(
    df: pl.DataFrame, user_to_idx: dict[int, int], item_to_idx: dict[int, int]
) -> pl.DataFrame:
    """Добавляет столбцы user_idx, item_idx, фильтрует строки с неизвестными id."""
    user_keys = np.array(sorted(user_to_idx.keys()), dtype=np.int64)
    item_keys = np.array(sorted(item_to_idx.keys()), dtype=np.int64)

    users = df.get_column("user_id").to_numpy().astype(np.int64, copy=False)
    items = df.get_column("item_id").to_numpy().astype(np.int64, copy=False)

    u_pos = np.searchsorted(user_keys, users)
    i_pos = np.searchsorted(item_keys, items)
    u_valid = (u_pos < len(user_keys)) & (user_keys[np.clip(u_pos, 0, len(user_keys) - 1)] == users)
    i_valid = (i_pos < len(item_keys)) & (item_keys[np.clip(i_pos, 0, len(item_keys) - 1)] == items)
    valid = u_valid & i_valid

    out = df.with_columns(
        [
            pl.Series("user_idx", np.where(valid, u_pos, -1)),
            pl.Series("item_idx", np.where(valid, i_pos, -1)),
        ]
    )
    return out.filter(pl.col("user_idx") >= 0)


# --------------------------------------------------------------------------- #
#                                weights/positives                             #
# --------------------------------------------------------------------------- #


def compute_weights(df: pl.DataFrame, weighting_cfg: dict) -> np.ndarray:
    """Считает scalar weight для каждой строки взаимодействий."""
    coefs = weighting_cfg.get("coefs", {}) or {}

    timespent = df.get_column("timespent").to_numpy().astype(np.float32)
    weight = np.log1p(timespent) if weighting_cfg.get("use_log_timespent", True) else timespent.astype(np.float32)

    for col, coef in coefs.items():
        if col not in df.columns:
            continue
        vals = df.get_column(col).to_numpy().astype(np.float32)
        weight = weight + np.float32(coef) * vals

    return weight


def compute_positive_mask(df: pl.DataFrame, positives_cfg: dict) -> np.ndarray:
    """Маска позитивов по правилу из конфига.

    По умолчанию: like == True OR timespent >= min_timespent_seconds.
    """
    if not positives_cfg.get("like_only_or_timespent", True):
        # На случай, если понадобится альтернативное правило.
        like = df.get_column("like").to_numpy().astype(bool)
        return like

    threshold = int(positives_cfg.get("min_timespent_seconds", 30))
    like = df.get_column("like").to_numpy().astype(bool)
    timespent = df.get_column("timespent").to_numpy().astype(np.int32)
    return like | (timespent >= threshold)


# --------------------------------------------------------------------------- #
#                               sparse matrix                                  #
# --------------------------------------------------------------------------- #


def build_train_matrix(
    df: pl.DataFrame, n_users: int, n_items: int, min_weight: float
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """Строим weighted CSR для CF-обучения и binary CSR для positives train."""
    user_idx = df.get_column("user_idx").to_numpy().astype(np.int32)
    item_idx = df.get_column("item_idx").to_numpy().astype(np.int32)
    weights = df.get_column("weight").to_numpy().astype(np.float32)

    keep = weights >= min_weight
    user_idx = user_idx[keep]
    item_idx = item_idx[keep]
    weights = weights[keep]

    weighted = sp.coo_matrix(
        (weights, (user_idx, item_idx)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    weighted.sum_duplicates()
    weighted_csr: sp.csr_matrix = weighted.tocsr()
    weighted_csr.eliminate_zeros()

    is_positive = df.get_column("is_positive").to_numpy().astype(bool)
    pos_user = df.get_column("user_idx").to_numpy().astype(np.int32)[is_positive]
    pos_item = df.get_column("item_idx").to_numpy().astype(np.int32)[is_positive]
    binary = sp.coo_matrix(
        (np.ones_like(pos_user, dtype=np.float32), (pos_user, pos_item)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    binary.sum_duplicates()
    binary.data = np.ones_like(binary.data, dtype=np.float32)
    binary_csr: sp.csr_matrix = binary.tocsr()

    item_counts = np.asarray(binary_csr.sum(axis=0)).ravel().astype(np.int32)
    return weighted_csr, binary_csr, item_counts


# --------------------------------------------------------------------------- #
#                               positives val/test                             #
# --------------------------------------------------------------------------- #


def build_positives_dict(df: pl.DataFrame) -> dict[int, np.ndarray]:
    """user_idx -> отсортированный массив уникальных item_idx (только positives)."""
    pos = df.filter(pl.col("is_positive"))
    if pos.is_empty():
        return {}

    # Без pandas/pyarrow: to_pandas() в сборках без pyarrow падает с ModuleNotFoundError.
    grouped = (
        pos.select(["user_idx", "item_idx"])
        .unique()
        .sort(["user_idx", "item_idx"])
        .group_by("user_idx", maintain_order=True)
        .agg(pl.col("item_idx"))
    )
    return {
        int(row["user_idx"]): np.asarray(row["item_idx"], dtype=np.int32)
        for row in grouped.iter_rows(named=True)
    }


def save_positives(positives: dict[int, np.ndarray], path: Path) -> None:
    """Кладём как два массива: users[i] и items[offsets[i]:offsets[i+1]]."""
    if not positives:
        save_npz(
            path,
            users=np.array([], dtype=np.int32),
            offsets=np.array([0], dtype=np.int64),
            items=np.array([], dtype=np.int32),
        )
        return

    users = np.array(sorted(positives.keys()), dtype=np.int32)
    items_list = [positives[int(u)] for u in users]
    lengths = np.array([len(x) for x in items_list], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    items = np.concatenate(items_list).astype(np.int32) if len(items_list) else np.array([], dtype=np.int32)
    save_npz(path, users=users, offsets=offsets, items=items)


def load_positives(path: Path) -> dict[int, np.ndarray]:
    data = np.load(str(path))
    users = data["users"]
    offsets = data["offsets"]
    items = data["items"]
    return {
        int(users[i]): items[offsets[i] : offsets[i + 1]].astype(np.int32, copy=False)
        for i in range(len(users))
    }


# --------------------------------------------------------------------------- #
#                                 embeddings                                   #
# --------------------------------------------------------------------------- #


def build_item_embeddings(
    raw_item_ids: np.ndarray,
    raw_embeddings: np.ndarray,
    item_to_idx: dict[int, int],
    l2_normalize: bool,
    chunk_size: int = 400_000,
) -> np.ndarray:
    """Возвращает массив shape (n_items, 64) в порядке item_idx.

    Items, для которых нет эмбеддинга в metadata, остаются нулями (редкий случай).

    Обработка идёт чанками по строкам метаданных: float32-буфер на все ~20M items
    в памяти не создаётся, что критично на машинах с 4–8 GB RAM / Docker.
    """
    n_items = len(item_to_idx)
    dim = raw_embeddings.shape[1]
    out = np.zeros((n_items, dim), dtype=np.float32)

    item_keys = np.array(sorted(item_to_idx.keys()), dtype=np.int64)
    n_raw = raw_item_ids.shape[0]
    for start in range(0, n_raw, chunk_size):
        end = min(start + chunk_size, n_raw)
        ids_chunk = raw_item_ids[start:end]
        emb_chunk = raw_embeddings[start:end]
        # один небольшой float32-блок на чанк
        emb_f32 = np.asarray(emb_chunk, dtype=np.float32)

        pos = np.searchsorted(item_keys, ids_chunk)
        valid = (pos < len(item_keys)) & (
            item_keys[np.clip(pos, 0, len(item_keys) - 1)] == ids_chunk
        )
        target_idx = pos[valid]
        out[target_idx] = emb_f32[valid]
        del ids_chunk, emb_chunk, emb_f32, pos, valid, target_idx

    if l2_normalize:
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        out = out / norms

    return out.astype(np.float32, copy=False)


# --------------------------------------------------------------------------- #
#                                  pipeline                                    #
# --------------------------------------------------------------------------- #


def _attach_signals(df: pl.DataFrame, weighting_cfg: dict, positives_cfg: dict) -> pl.DataFrame:
    """Добавляет столбцы weight и is_positive."""
    weights = compute_weights(df, weighting_cfg)
    positives = compute_positive_mask(df, positives_cfg)
    return df.with_columns(
        [
            pl.Series("weight", weights),
            pl.Series("is_positive", positives),
        ]
    )


def run_preprocess(config: dict) -> None:
    ds_cfg = config["dataset"]
    pos_cfg = config["positives"]
    w_cfg = config["weighting"]
    emb_cfg = config["embeddings"]

    raw_dir = Path(ds_cfg["raw_dir"])
    proc_root = ensure_dir(ds_cfg["processed_dir"])
    proc = ProcessedPaths(proc_root)

    print("[preprocess] reading interactions ...")
    train_raw = read_interactions(raw_dir, ds_cfg["subset"], "train", ds_cfg["train_weeks"])
    val_raw = read_interactions(raw_dir, ds_cfg["subset"], "validation", ds_cfg["val_weeks"])
    try:
        test_raw = read_interactions(raw_dir, ds_cfg["subset"], "test", ds_cfg["test_weeks"])
    except FileNotFoundError:
        print("[preprocess] WARNING: test split not found, using empty test.")
        test_raw = pl.DataFrame(schema={c: pl.Int64 for c in INTERACTION_COLUMNS})

    print(
        f"[preprocess] sizes — train={train_raw.height}, val={val_raw.height}, test={test_raw.height}"
    )

    print("[preprocess] building id mappings (train-only universe) ...")
    train_users = train_raw.get_column("user_id").to_numpy().astype(np.int64)
    train_items = train_raw.get_column("item_id").to_numpy().astype(np.int64)
    user_to_idx = _build_id_mapping(train_users)
    item_to_idx = _build_id_mapping(train_items)
    print(f"[preprocess] n_users={len(user_to_idx)}, n_items={len(item_to_idx)}")

    print("[preprocess] mapping ids ...")
    train_mapped = _map_to_idx(train_raw, user_to_idx, item_to_idx)
    val_mapped = _map_to_idx(val_raw, user_to_idx, item_to_idx)
    test_mapped = _map_to_idx(test_raw, user_to_idx, item_to_idx)
    print(
        f"[preprocess] after mapping — train={train_mapped.height}, "
        f"val={val_mapped.height}, test={test_mapped.height}"
    )

    print("[preprocess] computing signals ...")
    train_mapped = _attach_signals(train_mapped, w_cfg, pos_cfg)
    val_mapped = _attach_signals(val_mapped, w_cfg, pos_cfg)
    test_mapped = _attach_signals(test_mapped, w_cfg, pos_cfg)

    print("[preprocess] building train matrices ...")
    weighted, binary, item_counts = build_train_matrix(
        train_mapped, len(user_to_idx), len(item_to_idx), float(w_cfg.get("min_weight", 0.0))
    )
    print(f"[preprocess] train weighted nnz={weighted.nnz}, binary nnz={binary.nnz}")

    print("[preprocess] building positives dicts ...")
    pos_train = build_positives_dict(train_mapped)
    pos_val = build_positives_dict(val_mapped)
    pos_test = build_positives_dict(test_mapped)
    print(
        f"[preprocess] users with positives — train={len(pos_train)}, "
        f"val={len(pos_val)}, test={len(pos_test)}"
    )

    print("[preprocess] saving sparse + positives ...")
    save_sparse(weighted, proc.train_csr)
    save_sparse(binary, proc.train_binary_csr)
    save_positives(pos_train, proc.positives_train)
    save_positives(pos_val, proc.positives_val)
    save_positives(pos_test, proc.positives_test)
    save_npz(proc.item_train_counts, counts=item_counts)

    # Освобождаем RAM перед ~2.3 GB npz (плюс Polars/CSR): иначе Docker часто даёт SIGKILL (137).
    del (
        train_raw,
        val_raw,
        test_raw,
        train_mapped,
        val_mapped,
        test_mapped,
        weighted,
        binary,
        pos_train,
        pos_val,
        pos_test,
        item_counts,
    )
    gc.collect()

    print("[preprocess] processing item embeddings ...")
    raw_item_ids, raw_embeddings = read_item_embeddings(raw_dir)
    embeddings = build_item_embeddings(
        raw_item_ids, raw_embeddings, item_to_idx, l2_normalize=bool(emb_cfg.get("l2_normalize", True))
    )
    save_npz(proc.embeddings, embeddings=embeddings)
    print(f"[preprocess] embeddings shape: {embeddings.shape}")
    del raw_item_ids, raw_embeddings, embeddings
    gc.collect()

    print("[preprocess] saving mappings ...")
    save_json(
        {
            "n_users": len(user_to_idx),
            "n_items": len(item_to_idx),
            "user_to_idx": user_to_idx,
            "item_to_idx": item_to_idx,
            "subset": ds_cfg["subset"],
        },
        proc.mappings_json,
    )

    print("[preprocess] done.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Препроцессинг VK-LSVD сабсэмпла.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_preprocess(cfg)


if __name__ == "__main__":
    main()
