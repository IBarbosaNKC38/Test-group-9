"""Data engineer tests. Replace author placeholder with your own name after review."""
import unittest
import numpy as np
import pandas as pd
from cellcheck.basics import soh_percent
from cellcheck.data_pipeline import (
    clean_cycle_data, latest_status, chemistry_summary, soh_pivot, resistance_growth,
)


# Author: Data Engineer (confirm name before submission)
class TestDataPipeline(unittest.TestCase):
    def test_soh_normal_boundary_invalid(self):
        self.assertEqual(soh_percent(4.5, 5), 90)
        self.assertEqual(soh_percent(0, 5), 0)
        with self.assertRaises(ValueError):
            soh_percent(4.5, 0)

    def test_clean_isolated_cells_and_no_mutation(self):
        raw = pd.DataFrame({
            "cell_id": ["A", "A", "B", "A", "B", "A"],
            "cycle": [2, 1, 1, 0, 0, 0],
            "capacity_ah": [4.9, 0, 2.9, 5, np.nan, 5],
            "internal_resistance_mohm": ["21", "n/a", "30", "20", "n/a", "20"],
        })
        before = raw.copy(deep=True)
        out = clean_cycle_data(raw)
        pd.testing.assert_frame_equal(raw, before)
        self.assertEqual(len(out), 5)
        np.testing.assert_allclose(out.capacity_ah, [5, 4.95, 4.9, 2.9, 2.9])
        np.testing.assert_allclose(out.internal_resistance_mohm, [20,20.5,21,30,30])

    def test_status_thresholds_and_aggregates(self):
        meta = pd.DataFrame({"cell_id": ["A","B","C"], "chemistry": ["NMC","NMC","LFP"],
                             "nominal_capacity_ah": [5,5,5]})
        data = pd.DataFrame({"cell_id": ["A","B","C","A"], "cycle": [1,0,0,0],
                             "capacity_ah": [4.5,4,3.99,5],
                             "internal_resistance_mohm": [22,20,18,20]})
        status = latest_status(data, meta)
        self.assertEqual(status.status.tolist(), ["Healthy","Degraded","End-of-Life"])
        self.assertEqual(chemistry_summary(status).loc["NMC","n_cells"],2)
        self.assertAlmostEqual(resistance_growth(data).loc["A"],10)
        self.assertTrue(np.isnan(soh_pivot(data,meta,every=1).loc[1,"B"]))
        with self.assertRaises(ValueError):
            soh_pivot(data,meta,every=0)

    def test_spike_removal(self):
        raw = pd.DataFrame({"cell_id": ["A"]*11, "cycle": range(11),
            "capacity_ah": [5]*5+[6]+[5]*5, "internal_resistance_mohm": [20]*11})
        np.testing.assert_allclose(clean_cycle_data(raw).capacity_ah, [5]*11)
