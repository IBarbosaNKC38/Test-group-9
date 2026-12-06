"""Instructor-provided checks for the selected part (adapted for pytest collection)."""
import numpy as np
import pytest

def assert_close(actual, expected, tol=1e-6, msg=""):
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"

def assert_raises(exc_type, fn, *args, **kwargs):
    with pytest.raises(exc_type):
        fn(*args, **kwargs)

from cellcheck.basics import *
from cellcheck.data_pipeline import *
import pandas as pd
from generate_data import generate_dataset
CYCLE_CSV, CELLS_CSV, TRUTH_CSV = generate_dataset()
CELLS_DF, TRUTH_DF = pd.read_csv(CELLS_CSV), pd.read_csv(TRUTH_CSV)

_SMALL_CYC = pd.DataFrame({
    "cell_id": ["X"] * 12 + ["Y"] * 3,
    "cycle": list(range(11, -1, -1)) + [0, 1, 2],
    "capacity_ah": [5.0, 5.0, 5.0, 0.0, 5.0, 5.0, 6.0, 5.0, np.nan, 5.0, 5.0, 5.0, 3.0, 2.9, 2.8],
    "internal_resistance_mohm": ["20"] * 11 + ["n/a"] + ["18", "18.5", "19"],
    "avg_temp_c": [25.0] * 15,
})
def test_d1():
    raw = load_cycle_data(CYCLE_CSV)
    assert len(raw) == 5134 and "capacity_ah" in raw.columns
def test_d2():
    before = _SMALL_CYC.copy()
    c = clean_cycle_data(_SMALL_CYC)
    pd.testing.assert_frame_equal(_SMALL_CYC, before)
    x = c[c["cell_id"] == "X"]
    assert x["cycle"].tolist() == list(range(12))
    assert_close(x["capacity_ah"].to_numpy(), np.full(12, 5.0), msg="0, NaN and the 6.0 spike must be repaired:")
    assert_close(c[c["cell_id"] == "Y"]["capacity_ah"].tolist(), [3.0, 2.9, 2.8])
    assert_close(x["internal_resistance_mohm"].iloc[0], 20.0)
def test_d3():
    c = clean_cycle_data(load_cycle_data(CYCLE_CSV))
    assert len(c) == 5109
    assert c[["capacity_ah", "internal_resistance_mohm"]].isna().sum().sum() == 0
    assert (c["capacity_ah"] > 0).all()
    jumps = c.groupby("cell_id")["capacity_ah"].diff().abs()
    assert jumps.max() < 0.1, "spikes should be removed"
def test_d4():
    st = latest_status(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF).set_index("cell_id")
    assert len(st) == 9 and st.loc["C06", "cycle"] == 300 and st.loc["C01", "cycle"] == 600
    assert st.loc["C03", "status"] == "End-of-Life"
    assert set(st.loc[["C04", "C05", "C06"], "status"]) == {"Healthy"}
    assert_close(st.loc["C01", "soh_pct"], 100 * st.loc["C01", "capacity_ah"] / 5.0)
def test_d5():
    st = latest_status(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    s = chemistry_summary(st)
    assert list(s.columns) == ["n_cells", "mean_soh", "min_soh", "mean_resistance_mohm"]
    assert (s["n_cells"] == 3).all()
    assert s["mean_soh"].idxmax() == "LFP" and s["min_soh"].idxmin() == "NMC"
def test_d6():
    g = resistance_growth(clean_cycle_data(load_cycle_data(CYCLE_CSV)))
    assert len(g) == 9 and (g > 0).all()
    assert g["C06"] < g["C01"], "a younger cell has less resistance growth"
    small = resistance_growth(clean_cycle_data(_SMALL_CYC))
    assert_close(small["Y"], 100 * (19 - 18) / 18)
def test_d7():
    p = soh_pivot(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    assert list(p.index) == [0, 100, 200, 300, 400, 500, 600] and p.shape[1] == 9
    assert np.isnan(p.loc[600, "C06"]) and p.loc[0].min() > 98
