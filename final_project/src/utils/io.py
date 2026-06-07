"""Утилиты ввода-вывода: yaml-конфиг, json/npz артефакты препроцессинга."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import yaml


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | os.PathLike) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_sparse(matrix: sp.csr_matrix, path: str | os.PathLike) -> None:
    ensure_dir(Path(path).parent)
    sp.save_npz(str(path), matrix)


def load_sparse(path: str | os.PathLike) -> sp.csr_matrix:
    return sp.load_npz(str(path)).tocsr()


def save_npz(path: str | os.PathLike, **arrays: np.ndarray) -> None:
    ensure_dir(Path(path).parent)
    np.savez_compressed(str(path), **arrays)


def load_npz(path: str | os.PathLike) -> dict[str, np.ndarray]:
    data = np.load(str(path), allow_pickle=False)
    return {k: data[k] for k in data.files}


@dataclass
class ProcessedPaths:
    """Все артефакты препроцессинга в одном месте."""

    root: Path

    @property
    def mappings_json(self) -> Path:
        return self.root / "mappings.json"

    @property
    def train_csr(self) -> Path:
        return self.root / "train_csr.npz"

    @property
    def train_binary_csr(self) -> Path:
        return self.root / "train_binary_csr.npz"

    @property
    def positives_train(self) -> Path:
        return self.root / "positives_train.npz"

    @property
    def positives_val(self) -> Path:
        return self.root / "positives_val.npz"

    @property
    def positives_test(self) -> Path:
        return self.root / "positives_test.npz"

    @property
    def embeddings(self) -> Path:
        return self.root / "item_embeddings.npz"

    @property
    def item_train_counts(self) -> Path:
        return self.root / "item_train_counts.npz"
