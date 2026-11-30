"""Уравнения движения dx/dt = f(x) (задача 3).

    ṙ = v
    v̇ = F / m                          (второй закон Ньютона, мировая СК)
    q̇ = ½ q ⊗ (0, ω)                   (кинематика кватерниона)
    ω̇ = I⁻¹ (τ − ω × I ω)              (уравнения Эйлера, СК тела)

x — вектор из 13 чисел: State.to_vector() = [pos, vel, quat, omega].
"""

from __future__ import annotations

import numpy as np

from . import quaternion
from .forces import total_wrench
from .types import DroneParams, State


def derivative(
    x: np.ndarray, params: DroneParams, thrust: np.ndarray, wind: np.ndarray
) -> np.ndarray:
    state = State.from_vector(x)
    force, torque = total_wrench(state, params, thrust, wind)
    acceleration = force / params.mass
    quat_dot = quaternion.derivative(state.quat, state.omega)
    angular_momentum = params.inertia @ state.omega
    omega_dot = np.linalg.solve(params.inertia, torque - np.cross(state.omega, angular_momentum))
    return np.concatenate((state.vel, acceleration, quat_dot, omega_dot))
