"""Дополнительная проверка геометрии, ограничений и возмущений."""

import numpy as np
import pytest

from quadsim_core import (
    DroneParams,
    State,
    allocation_matrix,
    body_wrench,
    effective_thrust,
    motor_positions,
    quaternion,
    step,
    total_wrench,
)


def test_motor_positions_and_mixer():
    p = DroneParams()
    positions = motor_positions(p)
    np.testing.assert_allclose(np.linalg.norm(positions, axis=1), p.arm)
    thrust = np.array([1.0, 2.0, 3.0, 4.0])
    force, torque = body_wrench(p, thrust)
    expected_torque = np.cross(positions, thrust[:, None] * [0, 0, 1]).sum(axis=0)
    expected_torque[2] = p.k_torque * (-1 - 2 + 3 + 4)
    np.testing.assert_allclose(force, [0, 0, 10])
    np.testing.assert_allclose(torque, expected_torque, atol=1e-14)
    np.testing.assert_allclose(np.linalg.solve(allocation_matrix(p), np.r_[10, torque]), thrust)


def test_thrust_limits_and_motor_failure():
    p = DroneParams(motor_health=np.array([1.0, 0.5, 0.0, 1.0]))
    np.testing.assert_allclose(effective_thrust(p, [-1.0, 10.0, 4.0, 2.0]), [0.0, 3.0, 0.0, 2.0])


def test_com_offset_changes_torque():
    p = DroneParams(com_offset=np.array([0.02, -0.01, 0.03]))
    force, torque = body_wrench(p, np.full(4, p.hover_thrust))
    np.testing.assert_allclose(torque, -np.cross(p.com_offset, force), atol=1e-14)


def test_wind_and_tilt():
    p = DroneParams()
    s = State(quat=quaternion.from_euler(0, np.pi / 2, 0), omega=np.array([1.0, 0.0, 0.0]))
    force, torque = total_wrench(s, p, np.full(4, p.hover_thrust), np.array([2.0, 0.0, 0.0]))
    np.testing.assert_allclose(force, [p.mass * p.g + 2 * p.drag_lin, 0, -p.mass * p.g])
    np.testing.assert_allclose(torque, [-p.drag_rot, 0, 0], atol=1e-14)


def test_ground_allows_liftoff_and_can_be_disabled():
    p = DroneParams()
    s = step(State(), p, np.full(4, p.max_thrust))
    assert s.pos[2] > 0 and s.vel[2] > 0
    p.ground = False
    assert step(State(), p, np.zeros(4)).pos[2] < 0
    assert np.linalg.norm(s.quat) == pytest.approx(1.0)


@pytest.mark.parametrize("pitch", [-np.pi / 2, np.pi / 2])
def test_euler_singularity_preserves_rotation(pitch):
    q = quaternion.from_euler(0.7, pitch, -0.4)
    recovered = quaternion.from_euler(*quaternion.to_euler(q))
    np.testing.assert_allclose(quaternion.to_matrix(recovered), quaternion.to_matrix(q), atol=1e-12)
