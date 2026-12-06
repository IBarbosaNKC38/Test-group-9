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
import pandas as pd
from generate_data import generate_dataset
CYCLE_CSV, CELLS_CSV, TRUTH_CSV = generate_dataset()
CELLS_DF, TRUTH_DF = pd.read_csv(CELLS_CSV), pd.read_csv(TRUTH_CSV)

_HIST = pd.DataFrame({"cycle": [2, 0, 1], "capacity_ah": [4.6, 5.0, 4.8],
                      "internal_resistance_mohm": [21.0, 20.0, 20.5], "avg_temp_c": [26.0, 25.0, 25.5]})
def _cell(klass, cid, nominal, caps):
    c = klass(cid, nominal)
    c.attach_history(CycleHistory(pd.DataFrame({"cycle": range(len(caps)), "capacity_ah": caps,
                                                "internal_resistance_mohm": 20.0, "avg_temp_c": 25.0})))
    return c
def test_e1():
    assert_raises(TypeError, BatteryCell, "X", 5.0)
    cells = [NMCCell("A", 5.0), LFPCell("B", 3.0), NCACell("C", 4.8)]
    assert [c.chemistry for c in cells] == ["NMC", "LFP", "NCA"]
    assert [c.nominal_voltage_v for c in cells] == [3.7, 3.2, 3.6]
    assert [c.max_temp_c for c in cells] == [45, 55, 45]
def test_e2():
    assert_raises(ValueError, NMCCell, "A", 0)
    c = NMCCell("A", 5.0)
    assert_raises(RuntimeError, c.current_capacity)
    assert_raises(TypeError, c.attach_history, _HIST)
def test_e3():
    h = CycleHistory(_HIST)
    assert len(h) == 3 and h.cycles().tolist() == [0, 1, 2]
    assert_close(h.capacity(), [5.0, 4.8, 4.6]); assert h.latest()["capacity_ah"] == 4.6
    assert_raises(ValueError, CycleHistory, _HIST.drop(columns="avg_temp_c"))
def test_e4():
    c = NMCCell("A", 5.0); c.attach_history(CycleHistory(_HIST))
    assert_close(c.soh(), 92.0); assert c.status() == "Healthy"; assert_close(c.energy_wh(), 4.6 * 3.7)
    assert not c.is_temperature_safe(50) and LFPCell("B", 3.0).is_temperature_safe(50)
    assert not c.is_temperature_safe(-5)
def test_e5():
    a, b, d = _cell(NMCCell, "A", 5.0, [5.0, 4.5]), _cell(NMCCell, "B", 5.0, [5.0, 3.9]), _cell(NMCCell, "D", 5.0, [5.0, 4.8])
    assert [c.cell_id for c in sorted([a, b, d])] == ["B", "A", "D"] and min([a, b, d]) is b
    assert repr(a) == "NMCCell('A', 5.0 Ah)"
def test_e6():
    cells = [_cell(NMCCell, f"N{i}", 5.0, [5.0, cap]) for i, cap in enumerate([4.8, 4.7, 4.9, 4.5])]
    pack = BatteryPack("demo", cells, series=2, parallel=2)
    assert_close(pack.voltage_v, 7.4); assert_close(pack.capacity_ah, 9.0)
    assert_close(pack.energy_kwh, 7.4 * 9.0 / 1000); assert pack.weakest_cell().cell_id == "N3"
    assert len(pack) == 4 and [c.cell_id for c in pack] == ["N0", "N1", "N2", "N3"]
    assert_raises(ValueError, BatteryPack, "bad", cells, 3, 2)
    assert_raises(ValueError, BatteryPack, "mix", cells[:3] + [_cell(LFPCell, "L", 3.0, [3.0])], 2, 2)
def test_e7():
    fleet = FleetAnalyzer.from_dataframes(clean_cycle_data(load_cycle_data(CYCLE_CSV)), CELLS_DF)
    assert len(fleet) == 9 and isinstance(fleet["C05"], LFPCell) and isinstance(fleet["C08"], NCACell)
    assert fleet.rank_by_health()[0].cell_id == "C03"
    assert "C03" in fleet.cells_needing_attention() and "C04" not in fleet.cells_needing_attention()
    assert_raises(TypeError, fleet.add_cell, "C10")
