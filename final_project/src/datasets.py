"""Чтение исходных файлов VK-LSVD (parquet + npz) через polars/numpy."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl


# Поля, которые нам нужны для построения весов и позитивов.
INTERACTION_COLUMNS = [
    "user_id",
    "item_id",
    "timespent",
    "like",
    "dislike",
    "share",
    "bookmark",
    "click_on_author",
    "open_comments",
]


def _interaction_paths(
    raw_dir: Path, subset: str, split: str, weeks: Iterable[int]
) -> list[Path]:
    paths = []
    base = raw_dir / "subsamples" / subset / split
    for w in weeks:
        p = base / f"week_{w:02d}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"Не нашёл {p}. Скачайте данные через `python -m src.download_data`."
            )
        paths.append(p)
    return paths


def read_interactions(
    raw_dir: str | Path,
    subset: str,
    split: str,
    weeks: Iterable[int],
    columns: Iterable[str] = INTERACTION_COLUMNS,
) -> pl.DataFrame:
    """Читает несколько week_XX.parquet и склеивает в один DataFrame.

    Используем lazy + streaming, чтобы не упереться в RAM на больших сабсэмплах.
    """
    raw_dir = Path(raw_dir)
    paths = _interaction_paths(raw_dir, subset, split, weeks)
    columns = list(columns)

    lazy = pl.concat([pl.scan_parquet(str(p)).select(columns) for p in paths])
    return lazy.collect(engine="streaming")


def read_item_embeddings(raw_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (item_ids: int64[n], embeddings: [n, 64]).

    В файле VK-LSVD эмбеддинги обычно float16 (~2.3 GB на весь каталог items).
    **Не** приводим их сразу к float32 — это удваивало бы пик RAM и убивало
    контейнеры с лимитом 4–8 GB (SIGKILL → exit 137).
    """
    raw_dir = Path(raw_dir)
    npz_path = raw_dir / "metadata" / "item_embeddings.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Не нашёл {npz_path}. Скачайте данные через `python -m src.download_data`."
        )
    data = np.load(npz_path, allow_pickle=False)
    item_ids = np.asarray(data["item_id"], dtype=np.int64)
    # оставляем исходный dtype (float16); float32 получаем только по чанкам в preprocess
    embeddings = np.asarray(data["embedding"])
    return item_ids, embeddings


def read_users_metadata(raw_dir: str | Path) -> pl.DataFrame:
    raw_dir = Path(raw_dir)
    path = raw_dir / "metadata" / "users_metadata.parquet"
    return pl.read_parquet(str(path))


def read_items_metadata(raw_dir: str | Path) -> pl.DataFrame:
    raw_dir = Path(raw_dir)
    path = raw_dir / "metadata" / "items_metadata.parquet"
    return pl.read_parquet(str(path))
