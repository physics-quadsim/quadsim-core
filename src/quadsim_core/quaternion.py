"""Кватернионы (w, x, y, z).

ЗАГЛУШКИ: все функции возвращают «единичные» значения, чтобы остальной проект работал.
Реализовать (задача 3) и сверить с scipy.spatial.transform.Rotation
(там порядок x, y, z, w!) — тесты уже лежат в tests/test_quaternion.py.
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Произведение Гамильтона p ⊗ q."""
    # TODO(модель): реализовать
    return IDENTITY.copy()


def conj(q: np.ndarray) -> np.ndarray:
    """Сопряжённый кватернион (для единичного = обратный)."""
    # TODO(модель): реализовать
    return np.asarray(q, dtype=float).copy()


def normalize(q: np.ndarray) -> np.ndarray:
    """Привести к единичной норме."""
    # TODO(модель): реализовать
    return np.asarray(q, dtype=float).copy()


def to_matrix(q: np.ndarray) -> np.ndarray:
    """Матрица поворота R (тело -> мир): v_мир = R @ v_тело."""
    # TODO(модель): реализовать
    return np.eye(3)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Повернуть вектор из СК тела в мировую."""
    # TODO(модель): реализовать
    return np.asarray(v, dtype=float).copy()


def derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Кинематика ориентации: q̇ = ½ q ⊗ (0, ω)."""
    # TODO(модель): реализовать
    return np.zeros(4)


def from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Углы Эйлера ZYX (рыскание -> тангаж -> крен), рад -> кватернион."""
    # TODO(модель): реализовать
    return IDENTITY.copy()


def to_euler(q: np.ndarray) -> np.ndarray:
    """Кватернион -> (крен, тангаж, рыскание), рад, ZYX."""
    # TODO(модель): реализовать
    return np.zeros(3)
