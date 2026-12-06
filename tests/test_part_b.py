"""Instructor-provided checks for the selected part (adapted for pytest collection)."""
import numpy as np
import pytest

def assert_close(actual, expected, tol=1e-6, msg=""):
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"

def assert_raises(exc_type, fn, *args, **kwargs):
    with pytest.raises(exc_type):
        fn(*args, **kwargs)

from cellcheck.basics import *

def test_b1():
    for soh, label in [(100, "Healthy"), (90, "Healthy"), (89.99, "Degraded"), (80, "Degraded"), (79.9, "End-of-Life"), (0, "End-of-Life")]:
        assert health_status(soh) == label, f"SOH {soh}"
def test_b2():
    assert_raises(ValueError, health_status, -1)
    assert_raises(ValueError, health_status, 130)
def test_b3():
    caps = [5.0, 4.6, 4.2, 4.05, 3.95, 3.8]
    assert first_cycle_below(caps, 5.0) == 4
    assert first_cycle_below(caps, 5.0, threshold_pct=90) == 2
def test_b4():
    assert first_cycle_below([5.0, 4.9], 5.0) is None
    assert first_cycle_below([], 5.0) is None
def test_b5():
    assert count_temperature_violations([25, 46, -2, 45, 0, 30]) == 2
    assert count_temperature_violations([25, 46, 50], high=55) == 0
    assert count_temperature_violations([]) == 0
def test_b6():
    assert status_counts([95, 85, 75, 91]) == {"Healthy": 2, "Degraded": 1, "End-of-Life": 1}
    assert status_counts([]) == {"Healthy": 0, "Degraded": 0, "End-of-Life": 0}
