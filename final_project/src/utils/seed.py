"""Простые помощники для воспроизводимости."""
from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Фиксируем все известные источники случайности.

    Сюда же кладём PYTHONHASHSEED — на случай, если где-то понадобится
    стабильный хеш строк/туплов.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_rng(seed: int) -> np.random.Generator:
    """Возвращает изолированный np.random.Generator — удобно для семплирования."""
    return np.random.default_rng(seed)
