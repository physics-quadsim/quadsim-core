"""Численные методы (задача 4). f(x) -> dx/dt, шаг dt.

ЗАГЛУШКИ: возвращают x без изменений.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Deriv = Callable[[np.ndarray], np.ndarray]


def euler_step(f: Deriv, x: np.ndarray, dt: float) -> np.ndarray:
    """Явный метод Эйлера, 1-й порядок — для сравнения точности с RK4."""
    # TODO(модель): реализовать
    return x.copy()


def rk4_step(f: Deriv, x: np.ndarray, dt: float) -> np.ndarray:
    """Классический Рунге–Кутта 4-го порядка."""
    # TODO(модель): реализовать
    return x.copy()


METHODS = {"euler": euler_step, "rk4": rk4_step}
