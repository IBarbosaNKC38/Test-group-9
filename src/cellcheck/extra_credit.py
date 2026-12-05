"""Optional engineering plots and bootstrap uncertainty."""
import numpy as np
from .numerics import fit_degradation, predict_eol_cycle
from .cli import fleet_report

def plot_dashboard(fleet):
    """Return a four-panel figure of measured health, degradation, RUL and resistance."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    colors = {"NMC": "tab:blue", "LFP": "tab:green", "NCA": "tab:orange"}
    for cell in fleet.cells.values():
        x = cell.history.cycles()
        color = colors[cell.chemistry]
        axes[0,0].plot(x, 100*cell.history.capacity()/cell.nominal_capacity_ah, color=color, label=cell.cell_id)
        axes[1,1].plot(x, cell.history.resistance(), color=color, label=cell.cell_id)
    axes[0,0].axhline(80, color="red", linestyle="--")
    axes[0,0].set(title="Measured state of health", xlabel="Cycle", ylabel="SOH (%)")
    axes[0,0].legend(ncol=3, fontsize=8)
    if len(fleet):
        weak = fleet.rank_by_health()[0]
        x, cap = weak.history.cycles(), weak.history.capacity()
        coeffs = fit_degradation(x, cap)
        eol = predict_eol_cycle(coeffs, weak.nominal_capacity_ah)
        end = max(x.max(), eol) if np.isfinite(eol) else x.max()
        grid = np.linspace(x.min(), end, 200)
        axes[0,1].plot(x, cap, ".", markersize=2, label="Measurements")
        axes[0,1].plot(grid, np.polyval(coeffs, grid), label="Fitted curve")
        axes[0,1].axhline(.8*weak.nominal_capacity_ah, color="red", linestyle="--")
        if np.isfinite(eol):
            axes[0,1].axvline(eol, color="gray", linestyle=":", label="Predicted EOL")
        axes[0,1].legend(fontsize=8)
    axes[0,1].set(title="Weakest-cell degradation", xlabel="Cycle", ylabel="Capacity (Ah)")
    report = fleet_report(fleet)
    axes[1,0].bar(report.cell_id, report.rul_cycles)
    axes[1,0].set(title="Remaining useful life", ylabel="Cycles", xlabel="Cell")
    axes[1,1].set(title="Internal resistance", xlabel="Cycle", ylabel="Resistance (mΩ)")
    fig.tight_layout()
    return fig

def bootstrap_rul(cycles, capacity, nominal_ah, n_boot=200, seed=0, threshold_pct=80):
    """Return 5th, 50th and 95th percentiles of resampled RUL predictions."""
    x,y = np.asarray(cycles,float), np.asarray(capacity,float)
    if x.shape != y.shape or len(x) < 3 or n_boot <= 0:
        raise ValueError("insufficient measurements or invalid bootstrap count")
    rng = np.random.default_rng(seed)
    estimates = np.full(n_boot,np.nan)
    for i in range(n_boot):
        idx = rng.integers(0,len(x),len(x))
        if len(np.unique(x[idx])) < 3:
            continue
        eol = predict_eol_cycle(fit_degradation(x[idx],y[idx]),nominal_ah,threshold_pct)
        if np.isfinite(eol):
            estimates[i] = max(0,eol-x.max())
    vals = np.nanpercentile(estimates,[5,50,95]) if np.isfinite(estimates).any() else np.full(3,np.nan)
    return dict(zip(("low","median","high"),map(float,vals)))
