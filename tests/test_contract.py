"""Контракт: форма входов и выходов. Должен проходить ВСЕГДА, в том числе на заглушках."""

import numpy as np

from quadsim_core import DroneParams, State, allocation_matrix, step, total_wrench
from quadsim_core import quaternion as Q


def test_state_roundtrip():
    s = State(pos=np.array([1.0, 2, 3]))
    assert s.to_vector().shape == (13,)
    np.testing.assert_array_equal(State.from_vector(s.to_vector()).pos, s.pos)


def test_step_returns_state():
    p = DroneParams()
    s = step(State(), p, np.full(4, p.hover_thrust), np.zeros(3), 0.002)
    assert isinstance(s, State)
    assert s.pos.shape == (3,) and s.vel.shape == (3,)
    assert s.quat.shape == (4,) and s.omega.shape == (3,)


def test_shapes():
    p = DroneParams()
    force, torque = total_wrench(State(), p, np.zeros(4), np.zeros(3))
    assert force.shape == (3,) and torque.shape == (3,)
    assert allocation_matrix(p).shape == (4, 4)
    assert Q.to_euler(Q.from_euler(0.1, 0.2, 0.3)).shape == (3,)
