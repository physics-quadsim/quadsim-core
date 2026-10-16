"""Типы данных, которыми обмениваются все части проекта.

СОГЛАШЕНИЯ (менять только всей командой):
- Мировая СК: x — восток, y — север, z — ВВЕРХ (ENU). Ускорение свободного падения (0, 0, -g).
- СК тела (FLU): x — вперёд, y — влево, z — вверх (вдоль тяги винтов).
- Кватернион: (w, x, y, z), поворот тело -> мир. (В SciPy порядок (x, y, z, w) — не путать!)
- Угловая скорость omega — в осях ТЕЛА.
- Все величины в СИ: м, кг, с, Н, Н·м, рад.
- Моторы — схема X, нумерация как в PX4 (см. README и MOTOR_LAYOUT ниже).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81  # м/с²


# Нумерация моторов (вид сверху, нос дрона смотрит вверх по картинке):
#
#        3 (CW)     1 (CCW)
#             \   /
#              [ ]        -> x (вперёд) — вверх по картинке, y — влево
#             /   \
#        2 (CCW)    4 (CW)
#
# Направление вращения винта, вид сверху: +1 = против часовой (CCW), -1 = по часовой (CW).
# Колонки: (x, y) в единицах плеча / sqrt(2), направление вращения.
MOTOR_LAYOUT = np.array(
    [
        # x,    y,   spin
        [+1.0, -1.0, +1.0],  # 1: перед-право, CCW
        [-1.0, +1.0, +1.0],  # 2: зад-лево,    CCW
        [+1.0, +1.0, -1.0],  # 3: перед-лево,  CW
        [-1.0, -1.0, -1.0],  # 4: зад-право,   CW
    ]
)


@dataclass
class State:
    """Состояние дрона — 13 чисел."""

    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))  # м, мир
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # м/с, мир
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))  # w,x,y,z
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))  # рад/с, оси тела

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.pos, self.vel, self.quat, self.omega])

    @staticmethod
    def from_vector(x: np.ndarray) -> State:
        return State(
            pos=x[0:3].copy(), vel=x[3:6].copy(), quat=x[6:10].copy(), omega=x[10:13].copy()
        )

    def copy(self) -> State:
        return State.from_vector(self.to_vector())


@dataclass
class DroneParams:
    """Параметры дрона. Значения по умолчанию ≈ дрон 1 кг с рамой 450 мм."""

    mass: float = 1.0  # кг
    inertia: np.ndarray = field(
        default_factory=lambda: np.diag([0.0110, 0.0110, 0.0210])
    )  # кг·м², относительно ЦМ
    arm: float = 0.225  # м, расстояние от центра рамы до оси мотора
    k_torque: float = 0.016  # м, реактивный момент винта = k_torque * тяга
    max_thrust: float = 6.0  # Н, максимум одного мотора
    drag_lin: float = 0.25  # Н·с/м, линейное аэродинамическое сопротивление корпуса
    drag_rot: float = 0.002  # Н·м·с, демпфирование вращения
    com_offset: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )  # м, ЦМ относительно центра рамы (оси тела)
    motor_health: np.ndarray = field(default_factory=lambda: np.ones(4))  # 1 = исправен, 0 = отказ
    g: float = G
    ground: bool = True  # есть ли земля на z = 0 (упрощённый неупругий контакт, см. simulate.step)

    @property
    def hover_thrust(self) -> float:
        """Тяга одного мотора для зависания (все исправны)."""
        return self.mass * self.g / 4.0
