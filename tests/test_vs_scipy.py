"""Сверка своего RK4 с scipy.integrate.solve_ivp (адаптивный RK45 с жёстким допуском)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from quadsim_core import DroneParams, State, step
from quadsim_core.dynamics import derivative

# Спецификация: пока модель — заглушки, тесты помечены как «ожидаемо падают».
# Когда реализуете — уберите эту строку, все тесты должны стать зелёными.
pytestmark = pytest.mark.xfail(reason="TODO(модель): ещё не реализовано", strict=False)


def test_rk4_matches_solve_ivp():
    p = DroneParams()
    thrust = p.hover_thrust + np.array([0.3, -0.2, 0.1, 0.0])
    wind = np.array([2.0, -1.0, 0.0])
    s = State(
        pos=np.array([0, 0, 50.0]), omega=np.array([0.5, 0.2, -0.1])
    )  # высоко, чтобы не задеть землю
    x0 = s.to_vector()

    dt, t_end = 0.002, 2.0
    for _ in range(round(t_end / dt)):
        s = step(s, p, thrust, wind, dt)

    ref = solve_ivp(
        lambda t, x: derivative(x, p, thrust, wind), (0, t_end), x0, rtol=1e-11, atol=1e-12
    )
    x_ref = ref.y[:, -1]
    x_ref[6:10] /= np.linalg.norm(x_ref[6:10])
    np.testing.assert_allclose(s.to_vector(), x_ref, atol=1e-7)
