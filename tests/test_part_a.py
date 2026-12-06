"""Instructor-provided checks for the selected part (adapted for pytest collection)."""
import numpy as np
import pytest

def assert_close(actual, expected, tol=1e-6, msg=""):
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"

def assert_raises(exc_type, fn, *args, **kwargs):
    with pytest.raises(exc_type):
        fn(*args, **kwargs)

from cellcheck.basics import *

def test_a1():
    assert_close(soh_percent(4.5, 5.0), 90.0); assert_close(soh_percent(3.0, 3.0), 100.0)
def test_a2():
    assert_raises(ValueError, soh_percent, 4.0, 0)
    assert_raises(ValueError, soh_percent, 4.0, -5)
def test_a3():
    assert_close(c_rate(10, 5), 2.0); assert_close(c_rate(1.5, 3.0), 0.5)
def test_a4():
    assert_close(energy_wh(5.0, 3.7), 18.5)
def test_a5():
    assert_close(charge_time_hours(5.0, 2.5, efficiency=1.0), 2.0)
    assert_close(charge_time_hours(4.75, 2.5), 2.0)
    assert_raises(ValueError, charge_time_hours, 5.0, 0)
    assert_raises(ValueError, charge_time_hours, 5.0, 1.0, efficiency=1.2)
