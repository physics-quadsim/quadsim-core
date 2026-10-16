"""Уравнения движения dx/dt = f(x) (задача 3).

    ṙ = v
    v̇ = F / m                          (второй закон Ньютона, мировая СК)
    q̇ = ½ q ⊗ (0, ω)                   (кинематика кватерниона)
    ω̇ = I⁻¹ (τ − ω × I ω)              (уравнения Эйлера, СК тела)

x — вектор из 13 чисел: State.to_vector() = [pos, vel, quat, omega].

ЗАГЛУШКА: возвращает нули (дрон стоит на месте).
"""

from __future__ import annotations

import numpy as np

from .types import DroneParams


def derivative(
    x: np.ndarray, params: DroneParams, thrust: np.ndarray, wind: np.ndarray
) -> np.ndarray:
    # TODO(модель): реализовать через forces.total_wrench и quaternion.derivative
    return np.zeros(13)
