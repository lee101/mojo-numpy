import numpy as np
import numpymojo as mn
import pytest
from numpymojo.linalg import solve


def test_submodule_alias():
    assert solve is mn.linalg.solve
    np.testing.assert_allclose(solve([[2.0]], [6.0]), [3.0])


@pytest.mark.parametrize("name", ["cumsum", "cumprod"])
@pytest.mark.parametrize("shape", [(3, 7, 19), (1, 5, 1), (2, 0, 17)])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_scans(name, shape, axis):
    x = np.random.default_rng(246).uniform(0.97, 1.03, shape)[:, ::-1]
    expected = getattr(np, name)(x, axis=axis)
    result = getattr(mn, name)(x, axis=axis)
    np.testing.assert_array_equal(result, expected)
    target = np.empty_like(expected)
    assert getattr(mn, name)(x, axis, out=target) is target
    np.testing.assert_array_equal(target, expected)


def test_scan_alias_and_invalid_axis():
    a = mn.arange(9, dtype=mn.float64)
    mn.cumsum(a, out=a)
    np.testing.assert_array_equal(a, np.cumsum(np.arange(9)))
    with pytest.raises(ValueError):
        mn.cumprod(a, out=np.zeros((1, 9)))
    with pytest.raises(IndexError):
        mn.cumsum(a, axis=1)


def test_strict_dispatch_requires_admission(monkeypatch):
    monkeypatch.delenv("MOJO_GPU_ADMITTED", raising=False)
    with pytest.raises(RuntimeError, match="admission"):
        mn.matmul([[1]], [[2]], device="gpu_strict")
