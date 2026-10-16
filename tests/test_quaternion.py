"""Сверка своих кватернионов со SciPy (там порядок x, y, z, w!)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from quadsim_core import quaternion as Q

# Спецификация: пока модель — заглушки, тесты помечены как «ожидаемо падают».
# Когда реализуете — уберите эту строку, все тесты должны стать зелёными.
pytestmark = pytest.mark.xfail(reason="TODO(модель): ещё не реализовано", strict=False)


rng = np.random.default_rng(0)


def to_scipy(q):
    return R.from_quat([q[1], q[2], q[3], q[0]])


def test_matrix_and_rotate_match_scipy():
    for _ in range(50):
        q = Q.normalize(rng.normal(size=4))
        v = rng.normal(size=3)
        np.testing.assert_allclose(Q.to_matrix(q), to_scipy(q).as_matrix(), atol=1e-12)
        np.testing.assert_allclose(Q.rotate(q, v), to_scipy(q).apply(v), atol=1e-12)


def test_mul_is_composition():
    for _ in range(50):
        p, q = Q.normalize(rng.normal(size=4)), Q.normalize(rng.normal(size=4))
        np.testing.assert_allclose(
            Q.to_matrix(Q.mul(p, q)), Q.to_matrix(p) @ Q.to_matrix(q), atol=1e-12
        )


def test_euler_roundtrip_and_scipy():
    for _ in range(50):
        rpy = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
        q = Q.from_euler(*rpy)
        np.testing.assert_allclose(Q.to_euler(q), rpy, atol=1e-10)
        # SciPy: внешние xyz == внутренние ZYX
        np.testing.assert_allclose(to_scipy(q).as_euler("xyz"), rpy, atol=1e-10)
