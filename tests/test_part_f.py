"""Focused tests for Part F."""
import numpy as np
import pandas as pd
import pytest
from cellcheck.cli import fleet_report, replacement_plan, run_cli


class FakeHistory:
    def cycles(self): return np.asarray([0, 100])
    def resistance(self): return np.asarray([20.0, 22.5])


class FakeCell:
    def __init__(self, cell_id, chemistry, soh, status, rul):
        self.cell_id, self.chemistry = cell_id, chemistry
        self.history = FakeHistory()
        self._soh, self._status, self._rul = soh, status, rul
    def soh(self): return self._soh
    def status(self): return self._status
    def predict_rul(self): return self._rul
    def energy_wh(self): return 18.5


class FakeFleet:
    def __init__(self, cells): self.cells = {cell.cell_id: cell for cell in cells}


def make_fleet():
    return FakeFleet([
        FakeCell("C01", "NMC", 95.0, "Healthy", 900.0),
        FakeCell("C03", "LFP", 75.0, "End-of-Life", 0.0),
        FakeCell("C02", "NCA", 85.0, "Degraded", 120.0),
    ])


def test_fleet_report_columns_sorting_and_values():
    report = fleet_report(make_fleet())
    assert list(report.columns) == ["cell_id", "chemistry", "cycles", "soh_pct", "status", "resistance_mohm", "rul_cycles"]
    assert report.cell_id.tolist() == ["C03", "C02", "C01"]
    assert report.cycles.tolist() == [100, 100, 100]
    assert report.loc[0, "resistance_mohm"] == pytest.approx(22.5)


def test_fleet_report_empty_fleet_keeps_required_columns():
    report = fleet_report(FakeFleet([]))
    assert report.empty
    assert list(report.columns) == ["cell_id", "chemistry", "cycles", "soh_pct", "status", "resistance_mohm", "rul_cycles"]


def test_replacement_plan_actions_and_input_immutability():
    report = pd.DataFrame({"status": ["End-of-Life", "Degraded", "Degraded", "Healthy", "Healthy"],
                           "rul_cycles": [0.0, 90.0, 300.0, 3000.0, np.nan]})
    original_columns = report.columns.tolist()
    plan = replacement_plan(report)
    assert plan.action.tolist() == ["replace now", "within 6 months", "within 12 months", "monitor", "monitor"]
    assert plan.months_left.iloc[1] == pytest.approx(3.0)
    assert report.columns.tolist() == original_columns and "action" not in report.columns


def test_replacement_plan_custom_cycle_rate():
    report = pd.DataFrame({"status": ["Degraded"], "rul_cycles": [60.0]})
    plan = replacement_plan(report, cycles_per_month=20)
    assert plan.loc[0, "months_left"] == pytest.approx(3.0)
    assert plan.loc[0, "action"] == "within 6 months"


@pytest.mark.parametrize("rate", [0, -1, float("nan"), "30"])
def test_replacement_plan_rejects_invalid_cycle_rate(rate):
    report = pd.DataFrame({"status": ["Healthy"], "rul_cycles": [100.0]})
    with pytest.raises(ValueError): replacement_plan(report, cycles_per_month=rate)


def test_run_cli_scripted_menu_case_insensitive_id_and_errors(capsys):
    answers = iter(["1", "2", "c03", "2", "C42", "3", "4", "?", "q"])
    history = run_cli(make_fleet(), input_func=lambda prompt="": next(answers))
    output = capsys.readouterr().out
    assert history == ["1", "2", "2", "3", "4", "?", "q"]
    assert "Cell: C03" in output and "Unknown cell ID: C42" in output
    assert "Invalid choice" in output and "action" in output


def test_run_cli_empty_fleet(capsys):
    answers = iter(["1", "q"])
    history = run_cli(FakeFleet([]), input_func=lambda prompt="": next(answers))
    assert history == ["1", "q"]
    assert "No cells are loaded." in capsys.readouterr().out
