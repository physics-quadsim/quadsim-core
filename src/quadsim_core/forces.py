"""Силы и моменты, действующие на дрон (задачи 1–2).

ЗАГЛУШКИ: возвращают нули / тождественные значения.
"""

from __future__ import annotations

import numpy as np

from .types import MOTOR_LAYOUT, DroneParams, State


def motor_positions(params: DroneParams) -> np.ndarray:
    """(4, 3) — положения моторов относительно центра рамы, оси тела.

    Подсказка: MOTOR_LAYOUT[:, :2] * arm / √2, z = 0.
    """
    # TODO(модель): реализовать
    return np.zeros((len(MOTOR_LAYOUT), 3))


def effective_thrust(params: DroneParams, thrust_cmd: np.ndarray) -> np.ndarray:
    """Что моторы реально выдают: ограничение [0, max_thrust] и отказ (motor_health)."""
    # TODO(модель): реализовать
    return np.asarray(thrust_cmd, dtype=float).copy()


def allocation_matrix(params: DroneParams) -> np.ndarray:
    """(4, 4): [T_сумм, τx, τy, τz] = A @ [T1, T2, T3, T4], относительно центра рамы.

    Микшер в quadsim-control берёт обратную к ней матрицу, поэтому геометрия моторов
    задаётся только здесь.
    """
    # TODO(модель): реализовать
    return np.eye(4)


def body_wrench(params: DroneParams, thrust: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сила тяги (оси тела) и момент относительно ЦМ (оси тела) от моторов.

    Учесть: плечи относительно ЦМ (com_offset), реактивные моменты винтов (k_torque, spin).
    """
    # TODO(модель): реализовать
    return np.zeros(3), np.zeros(3)


def total_wrench(
    state: State, params: DroneParams, thrust_cmd: np.ndarray, wind: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Полная сила (МИР, Н) и полный момент относительно ЦМ (ТЕЛО, Н·м).

    Учесть: тяжесть, тягу (повёрнутую в мир), сопротивление воздуха по скорости
    относительно ветра, моменты моторов, демпфирование вращения.
    """
    # TODO(модель): реализовать
    return np.zeros(3), np.zeros(3)
