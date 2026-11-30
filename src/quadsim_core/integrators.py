"""Численные методы (задача 4). f(x) -> dx/dt, шаг dt."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Deriv = Callable[[np.ndarray], np.ndarray]


def euler_step(f: Deriv, x: np.ndarray, dt: float) -> np.ndarray:
    """Явный метод Эйлера, 1-й порядок — для сравнения точности с RK4."""
    return x + dt * f(x)


def rk4_step(f: Deriv, x: np.ndarray, dt: float) -> np.ndarray:
    """Классический Рунге–Кутта 4-го порядка."""
    k1 = f(x)
    k2 = f(x + dt / 2 * k1)
    k3 = f(x + dt / 2 * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


METHODS = {"euler": euler_step, "rk4": rk4_step}
