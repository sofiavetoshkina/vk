"""Скачивание сабсэмпла VK-LSVD с HuggingFace.

Структура файлов в репозитории `deepvk/VK-LSVD`:

  subsamples/<subset>/train/week_XX.parquet         (XX = 00..24)
  subsamples/<subset>/validation/week_25.parquet
  subsamples/<subset>/test/week_26.parquet

  metadata/users_metadata.parquet
  metadata/items_metadata.parquet
  metadata/item_embeddings.npz

Скрипт идемпотентный: hf_hub_download кэширует файлы и не качает их повторно.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO_ID = "deepvk/VK-LSVD"
REPO_TYPE = "dataset"

DEFAULT_TRAIN_WEEKS = list(range(0, 25))
DEFAULT_VAL_WEEKS = [25]
DEFAULT_TEST_WEEKS = [26]


def _interaction_files(subset: str, split: str, weeks: list[int]) -> list[str]:
    return [f"subsamples/{subset}/{split}/week_{w:02d}.parquet" for w in weeks]


def _metadata_files() -> list[str]:
    return [
        "metadata/users_metadata.parquet",
        "metadata/items_metadata.parquet",
        "metadata/item_embeddings.npz",
    ]


def download_files(files: list[str], local_dir: str | Path) -> list[Path]:
    """Скачивает список файлов в local_dir, возвращает локальные пути."""
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for filename in tqdm(files, desc="Downloading", unit="file"):
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=filename,
            local_dir=str(local_dir),
        )
        paths.append(Path(local_path))
    return paths


def download_subset(
    subset: str,
    raw_dir: str | Path,
    train_weeks: list[int] | None = None,
    val_weeks: list[int] | None = None,
    test_weeks: list[int] | None = None,
    skip_test: bool = False,
) -> dict[str, list[Path]]:
    """Скачивает train/val/test и метаданные. Возвращает словарь по сплитам."""
    train_weeks = train_weeks or DEFAULT_TRAIN_WEEKS
    val_weeks = val_weeks or DEFAULT_VAL_WEEKS
    test_weeks = test_weeks or DEFAULT_TEST_WEEKS

    train = _interaction_files(subset, "train", train_weeks)
    val = _interaction_files(subset, "validation", val_weeks)
    test = _interaction_files(subset, "test", test_weeks) if not skip_test else []
    meta = _metadata_files()

    print(f"[download_data] subset={subset}")
    print(f"  train weeks: {train_weeks} -> {len(train)} files")
    print(f"  val weeks:   {val_weeks} -> {len(val)} files")
    print(f"  test weeks:  {test_weeks if not skip_test else '[]'} -> {len(test)} files")
    print(f"  metadata:    {len(meta)} files")

    paths = download_files(train + val + test + meta, raw_dir)
    n_train = len(train)
    n_val = len(val)
    n_test = len(test)
    return {
        "train": paths[:n_train],
        "val": paths[n_train : n_train + n_val],
        "test": paths[n_train + n_val : n_train + n_val + n_test],
        "metadata": paths[n_train + n_val + n_test :],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Скачивание сабсэмпла VK-LSVD.")
    parser.add_argument(
        "--subset",
        type=str,
        default="ur0.01_ir0.01",
        help="Имя сабсэмпла, например ur0.01_ir0.01.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/VK-LSVD",
        help="Куда складывать скачанные файлы.",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Не скачивать test (полезно, если test ещё недоступен).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = download_subset(
        subset=args.subset,
        raw_dir=args.raw_dir,
        skip_test=args.skip_test,
    )
    total = sum(len(v) for v in paths.values())
    print(f"[download_data] done, total files: {total}")


if __name__ == "__main__":
    main()
