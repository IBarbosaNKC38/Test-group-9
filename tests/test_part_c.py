"""Instructor-provided checks for the selected part (adapted for pytest collection)."""
import numpy as np
import pytest

def assert_close(actual, expected, tol=1e-6, msg=""):
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"

def assert_raises(exc_type, fn, *args, **kwargs):
    with pytest.raises(exc_type):
        fn(*args, **kwargs)

from cellcheck.numerics import *

def test_c1():
    out = rolling_median([1, 9, 2, 8, 3], 3)
    assert_close(out, [2, 8, 3])
    assert len(rolling_median(np.arange(50), 11)) == 40
    assert_raises(ValueError, rolling_median, [1, 2], 3)
def test_c2():
    x = np.r_[np.full(50, 5.0), 9.0]
    mask = zscore_outliers(x)
    assert mask.dtype == bool and mask.sum() == 1 and mask[-1]
def test_c3():
    assert not zscore_outliers(np.full(10, 2.0)).any()
def test_c4():
    n = np.arange(0, 500, 10)
    coeffs = fit_degradation(n, 5 - 0.001 * n - 2e-6 * n ** 2)
    assert_close(coeffs, [-2e-6, -0.001, 5.0], tol=1e-9)
    assert len(fit_degradation(n, 5 - 0.001 * n, degree=1)) == 2
def test_c5():
    assert_close(predict_eol_cycle([-0.001, 5.0], 5.0), 1000.0)              # linear: 5 - 0.001 n = 4
    assert_close(predict_eol_cycle([-2e-6, -0.001, 5.0], 5.0), 500.0)        # 2e-6 n^2 + 0.001 n = 1
    assert_close(predict_eol_cycle([-0.001, 5.0], 5.0, threshold_pct=70), 1500.0)
def test_c6():
    assert np.isnan(predict_eol_cycle([0.001, 5.0], 5.0)), "a growing capacity never reaches EOL"
def test_c7():
    n = np.arange(0, 301)
    cap = 5 - 0.001 * n
    assert_close(remaining_useful_life(n, cap, 5.0, degree=1), 700.0, tol=1e-6)
    assert remaining_useful_life(n, 5 - 0.01 * n, 5.0, degree=1) == 0.0
