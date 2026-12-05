"""Run the instructor's unchanged core autograder against the package."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent / "src"))
# ===================== SETUP: imports + mini test framework =====================
import math
import random
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


pd.set_option("display.width", 120)
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

_SCORES = {}   # part -> (earned, possible)


def run_tests(part, tests):
    """Run a list of (name, test_function, points) tuples and record the score for `part`."""
    earned = possible = 0
    print(f"========== Part {part} tests ==========")
    for name, fn, pts in tests:
        possible += pts
        try:
            fn()
        except NotImplementedError:
            print(f"⬜ TODO   {name}  (not implemented yet)")
        except AssertionError as e:
            print(f"❌ FAIL   {name}  -> {e}")
        except Exception as e:  # noqa: BLE001 - we want to report every error
            print(f"💥 ERROR  {name}  -> {type(e).__name__}: {e}")
        else:
            earned += pts
            print(f"✅ PASS   {name}  (+{pts})")
    _SCORES[part] = (earned, possible)
    print(f"---------- Part {part}: {earned}/{possible} points ----------")


def assert_close(actual, expected, tol=1e-6, msg=""):
    """Assert two numbers (or arrays) are equal within a tolerance."""
    assert np.allclose(actual, expected, atol=tol, rtol=1e-6), f"{msg} expected {expected}, got {actual}"


def assert_raises(exc_type, fn, *args, **kwargs):
    """Assert that calling fn(*args, **kwargs) raises exc_type."""
    try:
        fn(*args, **kwargs)
    except NotImplementedError:
        raise
    except exc_type:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc_type.__name__}, got {type(e).__name__}") from e
    raise AssertionError(f"expected {exc_type.__name__} to be raised")


def try_demo(fn):
    """Run a demo function; print a friendly message if a part is not finished yet."""
    try:
        return fn()
    except NotImplementedError:
        print("⬜ Demo skipped — finish the functions/classes this demo uses first.")



from cellcheck.basics import *
from cellcheck.numerics import *
from cellcheck.data_pipeline import *
from cellcheck.models import *
from cellcheck.cli import *
from generate_data import generate_dataset
CYCLE_CSV, CELLS_CSV, TRUTH_CSV = generate_dataset()
CELLS_DF, TRUTH_DF = pd.read_csv(CELLS_CSV), pd.read_csv(TRUTH_CSV)
def _test_a1():
    assert_close(soh_percent(4.5, 5.0), 90.0); assert_close(soh_percent(3.0, 3.0), 100.0)

def _test_a2():
    assert_raises(ValueError, soh_percent, 4.0, 0)
    assert_raises(ValueError, soh_percent, 4.0, -5)

def _test_a3():
    assert_close(c_rate(10, 5), 2.0); assert_close(c_rate(1.5, 3.0), 0.5)

def _test_a4():
    assert_close(energy_wh(5.0, 3.7), 18.5)

def _test_a5():
    assert_close(charge_time_hours(5.0, 2.5, efficiency=1.0), 2.0)
    assert_close(charge_time_hours(4.75, 2.5), 2.0)
    assert_raises(ValueError, charge_time_hours, 5.0, 0)
    assert_raises(ValueError, charge_time_hours, 5.0, 1.0, efficiency=1.2)

run_tests("A", [
    ("soh_percent", _test_a1, 1),
    ("soh_percent invalid nominal", _test_a2, 1),
    ("c_rate", _test_a3, 1),
    ("energy_wh", _test_a4, 1),
    ("charge_time_hours (default argument + errors)", _test_a5, 1),
])

def _test_b1():
    for soh, label in [(100, "Healthy"), (90, "Healthy"), (89.99, "Degraded"), (80, "Degraded"), (79.9, "End-of-Life"), (0, "End-of-Life")]:
        assert health_status(soh) == label, f"SOH {soh}"

def _test_b2():
    assert_raises(ValueError, health_status, -1)
    assert_raises(ValueError, health_status, 130)

def _test_b3():
    caps = [5.0, 4.6, 4.2, 4.05, 3.95, 3.8]
    assert first_cycle_below(caps, 5.0) == 4
    assert first_cycle_below(caps, 5.0, threshold_pct=90) == 2

def _test_b4():
    assert first_cycle_below([5.0, 4.9], 5.0) is None
    assert first_cycle_below([], 5.0) is None

def _test_b5():
    assert count_temperature_violations([25, 46, -2, 45, 0, 30]) == 2
    assert count_temperature_violations([25, 46, 50], high=55) == 0
    assert count_temperature_violations([]) == 0

def _test_b6():
    assert status_counts([95, 85, 75, 91]) == {"Healthy": 2, "Degraded": 1, "End-of-Life": 1}
    assert status_counts([]) == {"Healthy": 0, "Degraded": 0, "End-of-Life": 0}

run_tests("B", [
    ("health_status boundaries", _test_b1, 1),
    ("health_status invalid SOH", _test_b2, 1),
    ("first_cycle_below", _test_b3, 1),
    ("first_cycle_below never / empty", _test_b4, 1),
    ("count_temperature_violations", _test_b5, 1),
    ("status_counts", _test_b6, 1),
])

def _test_c1():
    out = rolling_median([1, 9, 2, 8, 3], 3)
    assert_close(out, [2, 8, 3])
    assert len(rolling_median(np.arange(50), 11)) == 40
    assert_raises(ValueError, rolling_median, [1, 2], 3)

def _test_c2():
    x = np.r_[np.full(50, 5.0), 9.0]
    mask = zscore_outliers(x)
    assert mask.dtype == bool and mask.sum() == 1 and mask[-1]

def _test_c3():
    assert not zscore_outliers(np.full(10, 2.0)).any()

def _test_c4():
    n = np.arange(0, 500, 10)
    coeffs = fit_degradation(n, 5 - 0.001 * n - 2e-6 * n ** 2)
    assert_close(coeffs, [-2e-6, -0.001, 5.0], tol=1e-9)
    assert len(fit_degradation(n, 5 - 0.001 * n, degree=1)) == 2

def _test_c5():
    assert_close(predict_eol_cycle([-0.001, 5.0], 5.0), 1000.0)              # linear: 5 - 0.001 n = 4
    assert_close(predict_eol_cycle([-2e-6, -0.001, 5.0], 5.0), 500.0)        # 2e-6 n^2 + 0.001 n = 1
    assert_close(predict_eol_cycle([-0.001, 5.0], 5.0, threshold_pct=70), 1500.0)

def _test_c6():
    assert np.isnan(predict_eol_cycle([0.001, 5.0], 5.0)), "a growing capacity never reaches EOL"

def _test_c7():
    n = np.arange(0, 301)
    cap = 5 - 0.001 * n
    assert_close(remaining_useful_life(n, cap, 5.0, degree=1), 700.0, tol=1e-6)
    assert remaining_useful_life(n, 5 - 0.01 * n, 5.0, degree=1) == 0.0

run_tests("C", [
    ("rolling_median", _test_c1, 1),
    ("zscore_outliers", _test_c2, 1),
    ("zscore_outliers constant signal", _test_c3, 1),
    ("fit_degradation", _test_c4, 1),
    ("predict_eol_cycle linear & quadratic", _test_c5, 1),
    ("predict_eol_cycle no solution", _test_c6, 1),
    ("remaining_useful_life", _test_c7, 1),
])

_SMALL_CYC = pd.DataFrame({
    "cell_id": ["X"] * 12 + ["Y"] * 3,
    "cycle": list(range(11, -1, -1)) + [0, 1, 2],
    "capacity_ah": [5.0, 5.0, 5.0, 0.0, 5.0, 5.0, 6.0, 5.0, np.nan, 5.0, 5.0, 5.0, 3.0, 2.9, 2.8],
    "internal_resistance_mohm": ["20"] * 11 + ["n/a"] + ["18", "18.5", "19"],
    "avg_temp_c": [25.0] * 15,
})

def _test_d1():
    raw = load_cycle_data(CYCLE_CSV)
    assert len(raw) == 5134 and "capacity_ah" in raw.columns

def _test_d2():
    before = _SMALL_CYC.copy()
    c = clean_cycle_data(_SMALL_CYC)
    pd.testing.assert_frame_equal(_SMALL_CYC, before)
    x = c[c["cell_id"] == "X"]
    assert x["cycle"].tolist() == list(range(12))
    assert_close(x["capacity_ah"].to_numpy(), np.full(12, 5.0), msg="0, NaN and the 6.0 spike must be repaired:")
    assert_close(c[c["cell_id"] == "Y"]["capacity_ah"].tolist(), [3.0, 2.9, 2.8])
    assert_close(x["internal_resistance_mohm"].iloc[0], 20.0)

def _test_d3():
    c = clean_cycle_data(load_cycle_data(CYCLE_CSV))
    assert len(c) == 5109
    assert c[["capacity_ah", "internal_resistance_mohm"]].isna().sum().sum() == 0
    assert (c["capacity_ah"] > 0).all()
    jumps = c.groupby("cell_id")["capacity_ah"].diff().abs()
    assert jumps.max() < 0.1, "spikes should be removed"

def _test_d4():
    st = latest_status(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF).set_index("cell_id")
    assert len(st) == 9 and st.loc["C06", "cycle"] == 300 and st.loc["C01", "cycle"] == 600
    assert st.loc["C03", "status"] == "End-of-Life"
    assert set(st.loc[["C04", "C05", "C06"], "status"]) == {"Healthy"}
    assert_close(st.loc["C01", "soh_pct"], 100 * st.loc["C01", "capacity_ah"] / 5.0)

def _test_d5():
    st = latest_status(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    s = chemistry_summary(st)
    assert list(s.columns) == ["n_cells", "mean_soh", "min_soh", "mean_resistance_mohm"]
    assert (s["n_cells"] == 3).all()
    assert s["mean_soh"].idxmax() == "LFP" and s["min_soh"].idxmin() == "NMC"

def _test_d6():
    g = resistance_growth(clean_cycle_data(load_cycle_data(CYCLE_CSV)))
    assert len(g) == 9 and (g > 0).all()
    assert g["C06"] < g["C01"], "a younger cell has less resistance growth"
    small = resistance_growth(clean_cycle_data(_SMALL_CYC))
    assert_close(small["Y"], 100 * (19 - 18) / 18)

def _test_d7():
    p = soh_pivot(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    assert list(p.index) == [0, 100, 200, 300, 400, 500, 600] and p.shape[1] == 9
    assert np.isnan(p.loc[600, "C06"]) and p.loc[0].min() > 98

run_tests("D", [
    ("load_cycle_data", _test_d1, 1),
    ("clean_cycle_data on a small hand-made DataFrame", _test_d2, 1),
    ("clean_cycle_data on the full dataset", _test_d3, 1),
    ("latest_status", _test_d4, 1),
    ("chemistry_summary", _test_d5, 1),
    ("resistance_growth", _test_d6, 1),
    ("soh_pivot", _test_d7, 1),
])

_HIST = pd.DataFrame({"cycle": [2, 0, 1], "capacity_ah": [4.6, 5.0, 4.8],
                      "internal_resistance_mohm": [21.0, 20.0, 20.5], "avg_temp_c": [26.0, 25.0, 25.5]})

def _cell(klass, cid, nominal, caps):
    c = klass(cid, nominal)
    c.attach_history(CycleHistory(pd.DataFrame({"cycle": range(len(caps)), "capacity_ah": caps,
                                                "internal_resistance_mohm": 20.0, "avg_temp_c": 25.0})))
    return c

def _test_e1():
    assert_raises(TypeError, BatteryCell, "X", 5.0)
    cells = [NMCCell("A", 5.0), LFPCell("B", 3.0), NCACell("C", 4.8)]
    assert [c.chemistry for c in cells] == ["NMC", "LFP", "NCA"]
    assert [c.nominal_voltage_v for c in cells] == [3.7, 3.2, 3.6]
    assert [c.max_temp_c for c in cells] == [45, 55, 45]

def _test_e2():
    assert_raises(ValueError, NMCCell, "A", 0)
    c = NMCCell("A", 5.0)
    assert_raises(RuntimeError, c.current_capacity)
    assert_raises(TypeError, c.attach_history, _HIST)

def _test_e3():
    h = CycleHistory(_HIST)
    assert len(h) == 3 and h.cycles().tolist() == [0, 1, 2]
    assert_close(h.capacity(), [5.0, 4.8, 4.6]); assert h.latest()["capacity_ah"] == 4.6
    assert_raises(ValueError, CycleHistory, _HIST.drop(columns="avg_temp_c"))

def _test_e4():
    c = NMCCell("A", 5.0); c.attach_history(CycleHistory(_HIST))
    assert_close(c.soh(), 92.0); assert c.status() == "Healthy"; assert_close(c.energy_wh(), 4.6 * 3.7)
    assert not c.is_temperature_safe(50) and LFPCell("B", 3.0).is_temperature_safe(50)
    assert not c.is_temperature_safe(-5)

def _test_e5():
    a, b, d = _cell(NMCCell, "A", 5.0, [5.0, 4.5]), _cell(NMCCell, "B", 5.0, [5.0, 3.9]), _cell(NMCCell, "D", 5.0, [5.0, 4.8])
    assert [c.cell_id for c in sorted([a, b, d])] == ["B", "A", "D"] and min([a, b, d]) is b
    assert repr(a) == "NMCCell('A', 5.0 Ah)"

def _test_e6():
    cells = [_cell(NMCCell, f"N{i}", 5.0, [5.0, cap]) for i, cap in enumerate([4.8, 4.7, 4.9, 4.5])]
    pack = BatteryPack("demo", cells, series=2, parallel=2)
    assert_close(pack.voltage_v, 7.4); assert_close(pack.capacity_ah, 9.0)
    assert_close(pack.energy_kwh, 7.4 * 9.0 / 1000); assert pack.weakest_cell().cell_id == "N3"
    assert len(pack) == 4 and [c.cell_id for c in pack] == ["N0", "N1", "N2", "N3"]
    assert_raises(ValueError, BatteryPack, "bad", cells, 3, 2)
    assert_raises(ValueError, BatteryPack, "mix", cells[:3] + [_cell(LFPCell, "L", 3.0, [3.0])], 2, 2)

def _test_e7():
    fleet = FleetAnalyzer.from_dataframes(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    assert len(fleet) == 9 and isinstance(fleet["C05"], LFPCell) and isinstance(fleet["C08"], NCACell)
    assert fleet.rank_by_health()[0].cell_id == "C03"
    assert "C03" in fleet.cells_needing_attention() and "C04" not in fleet.cells_needing_attention()
    assert_raises(TypeError, fleet.add_cell, "C10")

run_tests("E", [
    ("abstract properties & polymorphism", _test_e1, 1),
    ("BatteryCell validation and errors", _test_e2, 1),
    ("CycleHistory", _test_e3, 1),
    ("cell SOH, status, energy, temperature limits", _test_e4, 1),
    ("__lt__ / sorted / min / __repr__", _test_e5, 1),
    ("BatteryPack (weakest cell limits capacity)", _test_e6, 1),
    ("FleetAnalyzer factory and ranking", _test_e7, 1),
])

def _scripted(answers):
    it = iter(answers)
    return lambda prompt="": next(it)

def _fleet():
    return FleetAnalyzer.from_dataframes(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)

def _test_f1():
    rep = fleet_report(_fleet())
    assert list(rep.columns) == ["cell_id", "chemistry", "cycles", "soh_pct", "status", "resistance_mohm", "rul_cycles"]
    assert rep["soh_pct"].is_monotonic_increasing and rep.iloc[0]["cell_id"] == "C03"
    truth = TRUTH_DF.set_index("cell_id")["true_eol_cycle"]
    for cid in ["C01", "C02", "C07", "C08", "C09"]:        # cells whose EOL is near the test window
        row = rep[rep["cell_id"] == cid].iloc[0]
        predicted_eol = row["rul_cycles"] + row["cycles"]
        assert abs(predicted_eol - truth[cid]) / truth[cid] < 0.05, f"{cid}: {predicted_eol:.0f} vs {truth[cid]:.0f}"

def _test_f2():
    rep = pd.DataFrame({"cell_id": list("ABCDE"), "status": ["End-of-Life", "Degraded", "Degraded", "Healthy", "Healthy"],
                        "rul_cycles": [0.0, 90.0, 300.0, 3000.0, np.nan]})
    plan = replacement_plan(rep)
    assert plan["action"].tolist() == ["replace now", "within 6 months", "within 12 months", "monitor", "monitor"]
    assert_close(plan["months_left"].iloc[1], 3.0)
    assert "action" not in rep.columns, "do not modify the input"

def _test_f3():
    hist = run_cli(_fleet(), input_func=_scripted(["1", "2", "c03", "2", "C42", "3", "4", "?", "q"]))
    assert hist == ["1", "2", "2", "3", "4", "?", "q"], hist

run_tests("F", [
    ("fleet_report and RUL vs ground truth", _test_f1, 1),
    ("replacement_plan decisions", _test_f2, 1),
    ("run_cli with scripted input", _test_f3, 1),
])

# ===================== AUTOGRADER SUMMARY =====================
def autograder_summary():
    """Print the score of every Part that has been tested so far."""
    total_e = total_p = 0
    print(f"{'Part':<6}{'Earned':>8}{'Possible':>10}")
    for part in ["A", "B", "C", "D", "E", "F"]:
        if part in _SCORES:
            e, p = _SCORES[part]
            total_e += e
            total_p += p
            print(f"{part:<6}{e:>8}{p:>10}")
    print(f"{'Total':<6}{total_e:>8}{total_p:>10}   (autograded part of Milestone 3, out of 35)")
    if "EC" in _SCORES:
        e, p = _SCORES["EC"]
        print(f"{'EC':<6}{e:>8}{p:>10}   (autograded extra credit EC1 + EC2, out of 10)")
    return total_e, total_p


_ = autograder_summary()
if autograder_summary() != (35,35):
    raise SystemExit("Core autograder not passing")
