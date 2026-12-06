"""Instructor-provided checks for the selected part (adapted for pytest collection)."""
import numpy as np
import pytest

def assert_close(actual, expected, tol=1e-6, msg=""):
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"

def assert_raises(exc_type, fn, *args, **kwargs):
    with pytest.raises(exc_type):
        fn(*args, **kwargs)

from cellcheck.basics import *
from cellcheck.numerics import *
from cellcheck.data_pipeline import *
from cellcheck.models import *
from cellcheck.cli import *
import pandas as pd
from generate_data import generate_dataset
CYCLE_CSV, CELLS_CSV, TRUTH_CSV = generate_dataset()
CELLS_DF, TRUTH_DF = pd.read_csv(CELLS_CSV), pd.read_csv(TRUTH_CSV)

def _scripted(answers):
    it = iter(answers)
    return lambda prompt="": next(it)
def _fleet():
    return FleetAnalyzer.from_dataframes(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
def test_f1():
    rep = fleet_report(_fleet())
    assert list(rep.columns) == ["cell_id", "chemistry", "cycles", "soh_pct", "status", "resistance_mohm", "rul_cycles"]
    assert rep["soh_pct"].is_monotonic_increasing and rep.iloc[0]["cell_id"] == "C03"
    truth = TRUTH_DF.set_index("cell_id")["true_eol_cycle"]
    for cid in ["C01", "C02", "C07", "C08", "C09"]:        # cells whose EOL is near the test window
        row = rep[rep["cell_id"] == cid].iloc[0]
        predicted_eol = row["rul_cycles"] + row["cycles"]
        assert abs(predicted_eol - truth[cid]) / truth[cid] < 0.05, f"{cid}: {predicted_eol:.0f} vs {truth[cid]:.0f}"
def test_f2():
    rep = pd.DataFrame({"cell_id": list("ABCDE"), "status": ["End-of-Life", "Degraded", "Degraded", "Healthy", "Healthy"],
                        "rul_cycles": [0.0, 90.0, 300.0, 3000.0, np.nan]})
    plan = replacement_plan(rep)
    assert plan["action"].tolist() == ["replace now", "within 6 months", "within 12 months", "monitor", "monitor"]
    assert_close(plan["months_left"].iloc[1], 3.0)
    assert "action" not in rep.columns, "do not modify the input"
def test_f3():
    hist = run_cli(_fleet(), input_func=_scripted(["1", "2", "c03", "2", "C42", "3", "4", "?", "q"]))
    assert hist == ["1", "2", "2", "3", "4", "?", "q"], hist
