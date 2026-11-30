"""Силы и моменты, действующие на дрон (задачи 1–2)."""

from __future__ import annotations

import numpy as np

from . import quaternion
from .types import MOTOR_LAYOUT, DroneParams, State


def motor_positions(params: DroneParams) -> np.ndarray:
    """(4, 3) — положения моторов относительно центра рамы, оси тела.

    MOTOR_LAYOUT[:, :2] * arm / √2, z = 0.
    """
    positions = np.zeros((len(MOTOR_LAYOUT), 3))
    positions[:, :2] = MOTOR_LAYOUT[:, :2] * params.arm / np.sqrt(2)
    return positions


def effective_thrust(params: DroneParams, thrust_cmd: np.ndarray) -> np.ndarray:
    """Что моторы реально выдают: ограничение [0, max_thrust] и отказ (motor_health)."""
    return np.clip(thrust_cmd, 0.0, params.max_thrust) * params.motor_health


def allocation_matrix(params: DroneParams) -> np.ndarray:
    """(4, 4): [T_сумм, τx, τy, τz] = A @ [T1, T2, T3, T4], относительно центра рамы.

    Микшер в quadsim-control берёт обратную к ней матрицу, поэтому геометрия моторов
    задаётся только здесь.
    """
    positions = motor_positions(params)
    return np.vstack(
        (
            np.ones(len(MOTOR_LAYOUT)),
            positions[:, 1],
            -positions[:, 0],
            -MOTOR_LAYOUT[:, 2] * params.k_torque,
        )
    )


def body_wrench(params: DroneParams, thrust: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сила тяги (оси тела) и момент относительно ЦМ (оси тела) от моторов.

    Учитываются плечи относительно ЦМ (com_offset), реактивные моменты винтов (k_torque, spin).
    """
    wrench = allocation_matrix(params) @ thrust
    force = np.array([0.0, 0.0, wrench[0]])
    # Перенос момента из центра рамы в центр масс.
    torque = wrench[1:] - np.cross(params.com_offset, force)
    return force, torque


def total_wrench(
    state: State, params: DroneParams, thrust_cmd: np.ndarray, wind: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Полная сила (МИР, Н) и полный момент относительно ЦМ (ТЕЛО, Н·м).

    Учитываются тяжесть, тягу (повёрнутую в мир), сопротивление воздуха по скорости
    относительно ветра, моменты моторов, демпфирование вращения.
    """
    thrust = effective_thrust(params, thrust_cmd)
    force_body, torque_body = body_wrench(params, thrust)
    gravity = np.array([0.0, 0.0, -params.mass * params.g])
    drag = -params.drag_lin * (state.vel - wind)
    force_world = quaternion.rotate(state.quat, force_body) + gravity + drag
    torque_body = torque_body - params.drag_rot * state.omega
    return force_world, torque_body
