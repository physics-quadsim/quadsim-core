"""Кватернионы (w, x, y, z).

Поворот из системы координат тела в мировую (задача 3).
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Произведение Гамильтона p ⊗ q."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ]
    )


def conj(q: np.ndarray) -> np.ndarray:
    """Сопряжённый кватернион (для единичного = обратный)."""
    return np.asarray(q, dtype=float) * np.array([1.0, -1.0, -1.0, -1.0])


def normalize(q: np.ndarray) -> np.ndarray:
    """Привести к единичной норме."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("Нулевой кватернион не задаёт ориентацию")
    return q / norm


def to_matrix(q: np.ndarray) -> np.ndarray:
    """Матрица поворота R (тело -> мир): v_мир = R @ v_тело."""
    w, x, y, z = normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Повернуть вектор из СК тела в мировую."""
    return to_matrix(q) @ v


def derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Кинематика ориентации: q̇ = ½ q ⊗ (0, ω)."""
    return 0.5 * mul(q, np.concatenate(([0.0], omega_body)))


def from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Углы Эйлера ZYX (рыскание -> тангаж -> крен), рад -> кватернион."""
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def to_euler(q: np.ndarray) -> np.ndarray:
    """Кватернион -> (крен, тангаж, рыскание), рад, ZYX."""
    r = to_matrix(q)
    pitch = np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0]))
    if np.hypot(r[0, 0], r[1, 0]) < 1e-12:
        # При вертикальном тангаже крен и рыскание не независимы.
        roll = np.arctan2(-r[1, 2], r[1, 1])
        yaw = 0.0
    else:
        roll = np.arctan2(r[2, 1], r[2, 2])
        yaw = np.arctan2(r[1, 0], r[0, 0])
    return np.array([roll, pitch, yaw])
