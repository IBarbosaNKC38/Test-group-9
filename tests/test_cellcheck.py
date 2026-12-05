import numpy as np
import pandas as pd
import pytest

from cellcheck.basics import charge_time_hours, c_rate, energy_wh, soh_percent
from cellcheck.cli import fleet_report, replacement_plan
from cellcheck.data_pipeline import clean_cycle_data, latest_status
from cellcheck.loops import (
    count_temperature_violations,
    first_cycle_below,
    health_status,
    status_counts,
)
from cellcheck.models import (
    CycleHistory,
    FleetAnalyzer,
    LFPCell,
    NCACell,
    NMCCell,
)
from cellcheck.numerics import (
    fit_degradation,
    predict_eol_cycle,
    remaining_useful_life,
    rolling_median,
    zscore_outliers,
)


# Author: <Ali Ahmed Khan>
def test_soh_percent_normal_edge_and_error():
    assert soh_percent(4.5, 5.0) == pytest.approx(90.0)
    assert soh_percent(0.0, 5.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        soh_percent(4.5, 0)


# Author: <Ali Ahmed Khan>
def test_c_rate_energy_and_charge_time_errors():
    assert c_rate(10.0, 5.0) == pytest.approx(2.0)
    assert energy_wh(5.0, 3.7) == pytest.approx(18.5)
    assert charge_time_hours(4.75, 2.5) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        c_rate(5.0, 0.0)
    with pytest.raises(ValueError):
        charge_time_hours(5.0, 0.0)
    with pytest.raises(ValueError):
        charge_time_hours(5.0, 2.0, efficiency=1.5)


# Author: <Ali Ahmed Khan>
def test_loops_boundaries_empty_and_errors():
    assert health_status(90.0) == "Healthy"
    assert health_status(80.0) == "Degraded"
    assert health_status(79.9) == "End-of-Life"
    assert first_cycle_below([5.0, 4.5, 3.9], 5.0, threshold_pct=80) == 2
    assert first_cycle_below([], 5.0, threshold_pct=80) is None
    assert count_temperature_violations([]) == 0
    assert count_temperature_violations([0.0, 45.0, -1.0, 46.0]) == 2
    assert status_counts([95.0, 85.0, 70.0]) == {
        "Healthy": 1,
        "Degraded": 1,
        "End-of-Life": 1,
    }
    with pytest.raises(ValueError):
        health_status(-1.0)


# Author: <Ali Ahmed Khan>
def test_numerics_normal_edge_and_error():
    cycles = np.arange(0, 201)
    cap = 5.0 - 0.001 * cycles
    coeffs = fit_degradation(cycles, cap, degree=1)
    assert predict_eol_cycle(coeffs, 5.0, threshold_pct=80) == pytest.approx(1000.0)
    assert remaining_useful_life(cycles, cap, 5.0, threshold_pct=80, degree=1) == pytest.approx(800.0)
    assert np.isnan(predict_eol_cycle([0.002, 5.0], 5.0))
    assert not zscore_outliers(np.full(5, 3.0)).any()
    with pytest.raises(ValueError):
        rolling_median([1.0, 2.0], 4)


# Author: <Ali Ahmed Khan>
def test_polymorphism_temperature_safety_across_chemistries():
    lfp = LFPCell("L1", 3.0)
    nmc = NMCCell("N1", 5.0)
    assert lfp.is_temperature_safe(50.0) is True
    assert nmc.is_temperature_safe(50.0) is False


# Author: <Ali Ahmed Khan>
def test_polymorphism_energy_wh_across_subclasses():
    lfp = LFPCell("L2", 3.0)
    nca = NCACell("A1", 3.0)
    hist = CycleHistory(
        pd.DataFrame(
            {
                "cycle": [0, 1],
                "capacity_ah": [3.0, 3.0],
                "internal_resistance_mohm": [18.0, 18.2],
                "avg_temp_c": [25.0, 25.0],
            }
        )
    )
    lfp.attach_history(hist)
    nca.attach_history(hist)
    assert lfp.energy_wh() == pytest.approx(9.6)
    assert nca.energy_wh() == pytest.approx(10.8)


# Author: <Ali Ahmed Khan>
def test_small_dataframe_cleaning_status_and_report():
    small_raw = pd.DataFrame(
        {
            "cell_id": ["C01", "C01", "C01", "C01"],
            "cycle": [1, 0, 2, 2],
            "capacity_ah": [0.0, 5.0, 4.9, 4.9],
            "internal_resistance_mohm": ["20.5", "20.0", "n/a", "n/a"],
            "avg_temp_c": [25.0, 25.0, 26.0, 26.0],
        }
    )
    cells_small = pd.DataFrame(
        {
            "cell_id": ["C01"],
            "chemistry": ["NMC"],
            "nominal_capacity_ah": [5.0],
        }
    )
    cleaned = clean_cycle_data(small_raw)
    assert len(cleaned) == 3
    assert cleaned["cycle"].tolist() == [0, 1, 2]
    assert cleaned["capacity_ah"].iloc[1] == pytest.approx(4.95)
    assert cleaned["internal_resistance_mohm"].iloc[2] == pytest.approx(20.5)

    status_df = latest_status(cleaned, cells_small)
    assert status_df.loc[0, "status"] == "Healthy"

    fleet = FleetAnalyzer.from_dataframes(cleaned, cells_small)
    report = fleet_report(fleet)
    plan = replacement_plan(report)
    assert "action" in plan.columns
    assert plan.loc[0, "action"] == "within 6 months"  # linear fade reaches EOL after 18 remaining cycles
