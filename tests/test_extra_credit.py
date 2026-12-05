"""Optional dashboard and bootstrap checks adapted from the instructor section."""
import numpy as np
import pytest
from cellcheck.extra_credit import bootstrap_rul, plot_dashboard
from cellcheck.models import FleetAnalyzer
from cellcheck.data_pipeline import clean_cycle_data
from generate_data import generate_dataset
import pandas as pd

def test_bootstrap_synthetic_curve():
    rng = np.random.default_rng(7)
    n = np.arange(401)
    cap = 5-.001*n-1e-6*n**2+rng.normal(0,.005,len(n))
    interval = bootstrap_rul(n,cap,5,n_boot=150,seed=1)
    assert interval["low"] <= interval["median"] <= interval["high"]
    truth = (-.001 + np.sqrt(1e-6+4e-6))/2e-6-400
    assert interval["median"] == pytest.approx(truth, rel=.1)

def test_dashboard(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cycle, cells, _ = generate_dataset(data_dir=tmp_path)
    fleet = FleetAnalyzer.from_dataframes(clean_cycle_data(pd.read_csv(cycle)),pd.read_csv(cells))
    fig = plot_dashboard(fleet)
    assert len(fig.axes) == 4 and all(ax.get_title() for ax in fig.axes)
    plt.close(fig)
