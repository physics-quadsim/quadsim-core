"""Главная точка входа для остальных репо. Сигнатуру не менять без согласования."""

from __future__ import annotations

import numpy as np

from . import quaternion
from .dynamics import derivative
from .integrators import METHODS
from .types import DroneParams, State

ZERO3 = np.zeros(3)


def step(
    state: State,
    params: DroneParams,
    thrust: np.ndarray,
    wind: np.ndarray = ZERO3,
    dt: float = 0.002,
    method: str = "rk4",
) -> State:
    """Состояние через dt при заданных тягах моторов (Н) и скорости ветра (м/с, мир).

    Тяги и ветер считаются постоянными в течение шага.
    Земля моделируется упрощённым неупругим контактом.
    """
    thrust = np.asarray(thrust, dtype=float)
    wind = np.asarray(wind, dtype=float)

    def f(x: np.ndarray) -> np.ndarray:
        return derivative(x, params, thrust, wind)

    x_next = METHODS[method](f, state.to_vector(), dt)
    result = State.from_vector(x_next)
    result.quat = quaternion.normalize(result.quat)
    if params.ground and result.pos[2] <= 0.0:
        result.pos[2] = 0.0
        result.vel[2] = max(0.0, result.vel[2])
    return result
