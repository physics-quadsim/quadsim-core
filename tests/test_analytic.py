"""Задача 8: проверка модели на случаях с известным аналитическим ответом."""

import numpy as np
import pytest

from quadsim_core import DroneParams, State, step
from quadsim_core import quaternion as Q

# Спецификация: пока модель — заглушки, тесты помечены как «ожидаемо падают».
# Когда реализуете — уберите эту строку, все тесты должны стать зелёными.
pytestmark = pytest.mark.xfail(reason="TODO(модель): ещё не реализовано", strict=False)


def run(state, params, thrust, t_end, dt=0.002, wind=None, method="rk4"):
    wind = np.zeros(3) if wind is None else wind
    for _ in range(round(t_end / dt)):
        state = step(state, params, thrust, wind, dt, method)
    return state


def test_hover_stays_in_place():
    """Суммарная тяга = mg -> дрон висит."""
    p = DroneParams()
    s0 = State(pos=np.array([0.0, 0.0, 2.0]))
    s = run(s0, p, np.full(4, p.hover_thrust), t_end=5.0)
    np.testing.assert_allclose(s.pos, s0.pos, atol=1e-9)
    np.testing.assert_allclose(s.omega, 0.0, atol=1e-9)


def test_free_fall():
    """Тяга 0, без сопротивления -> z = z0 + v0 t - g t²/2."""
    p = DroneParams(drag_lin=0.0)
    z0, v0, t = 100.0, 3.0, 2.0
    s = run(State(pos=np.array([0, 0, z0]), vel=np.array([0, 0, v0])), p, np.zeros(4), t)
    assert s.pos[2] == pytest.approx(z0 + v0 * t - p.g * t**2 / 2, abs=1e-9)


def test_free_fall_with_drag_terminal_velocity():
    """С линейным сопротивлением: v(t) = -v_term (1 - e^{-t/τ}), v_term = mg/k, τ = m/k."""
    p = DroneParams()
    t = 3.0
    s = run(State(pos=np.array([0, 0, 100.0])), p, np.zeros(4), t)
    v_term, tau = p.mass * p.g / p.drag_lin, p.mass / p.drag_lin
    assert s.vel[2] == pytest.approx(-v_term * (1 - np.exp(-t / tau)), rel=1e-8)


def test_yaw_spin_from_asymmetric_thrust():
    """Пара CCW-моторов сильнее пары CW -> чистый момент рыскания τz = const,
    ω_z = τz / Izz · t (без демпфирования), крена/тангажа нет."""
    p = DroneParams(drag_rot=0.0)
    d = 0.3
    thrust = p.hover_thrust + np.array([+d, +d, -d, -d])  # 1,2 — CCW; 3,4 — CW
    t = 1.0
    s = run(State(pos=np.array([0, 0, 2.0])), p, thrust, t)
    tau_z = -4 * d * p.k_torque  # CCW-винты крутят корпус по часовой
    assert s.omega[2] == pytest.approx(tau_z / p.inertia[2, 2] * t, rel=1e-9)
    assert abs(s.omega[0]) < 1e-12 and abs(s.omega[1]) < 1e-12
    assert s.pos[2] == pytest.approx(2.0, abs=1e-9)  # суммарная тяга не изменилась


def test_roll_from_asymmetric_thrust():
    """Левые моторы (2, 3) сильнее правых (1, 4) -> левый борт поднимается (крен > 0):
    τx = Σ y_i T_i > 0, φ(t) ≈ ½ τx/Ixx t² (пока угол мал)."""
    p = DroneParams(drag_rot=0.0)
    d = 0.05
    thrust = p.hover_thrust + np.array([-d, +d, +d, -d])
    t = 0.3
    s = run(State(pos=np.array([0, 0, 2.0])), p, thrust, t)
    y = p.arm / np.sqrt(2)
    tau_x = 4 * d * y
    roll = Q.to_euler(s.quat)[0]
    assert roll == pytest.approx(0.5 * tau_x / p.inertia[0, 0] * t**2, rel=1e-6)


def test_rk4_converges_4th_order():
    """Задача 4: при уменьшении dt вдвое ошибка RK4 падает ~в 16 раз, Эйлера — ~в 2."""
    p = DroneParams()
    s0 = State(
        pos=np.array([0, 0, 2.0]), omega=np.array([1.0, -0.5, 0.3]), vel=np.array([1.0, 0, 0])
    )
    thrust = p.hover_thrust + np.array([0.2, -0.1, 0.05, 0.0])
    ref = run(s0, p, thrust, 1.0, dt=1e-4).to_vector()

    def err(dt, method):
        return np.linalg.norm(run(s0, p, thrust, 1.0, dt=dt, method=method).to_vector() - ref)

    assert 12 < err(0.02, "rk4") / err(0.01, "rk4") < 20
    assert 1.6 < err(0.02, "euler") / err(0.01, "euler") < 2.5


def test_ground_stops_fall():
    p = DroneParams()
    s = run(State(pos=np.array([0, 0, 1.0])), p, np.zeros(4), t_end=2.0)
    assert s.pos[2] == 0.0 and s.vel[2] == 0.0
