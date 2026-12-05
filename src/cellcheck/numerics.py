"""Part C: polynomial degradation and remaining-useful-life estimation."""
import numpy as np

def rolling_median(x, window):
    """Return medians of complete sliding windows."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not isinstance(window, (int, np.integer)) or not 1 <= window <= len(x):
        raise ValueError("invalid sliding window")
    return np.median(np.lib.stride_tricks.sliding_window_view(x, window), axis=1)

def zscore_outliers(x, z=3.0):
    """Return a Boolean mask for absolute z-scores above z."""
    x = np.asarray(x, dtype=float)
    if z < 0:
        raise ValueError("z must be nonnegative")
    if x.size == 0 or x.std() == 0:
        return np.zeros(x.shape, dtype=bool)
    return np.abs(x - x.mean()) / x.std() > z

def fit_degradation(cycles, capacity, degree=2):
    """Fit a polynomial to finite paired cycle and capacity observations."""
    x, y = np.asarray(cycles, float), np.asarray(capacity, float)
    if x.ndim != 1 or x.shape != y.shape or not isinstance(degree, (int, np.integer)) or degree < 0 or len(np.unique(x)) <= degree:
        raise ValueError("not enough distinct observations for requested degree")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("observations must be finite")
    return np.polyfit(x, y, degree)

def predict_eol_cycle(coeffs, nominal_ah, threshold_pct=80):
    """Return the smallest positive real root of capacity minus the threshold."""
    p = np.array(coeffs, dtype=float, copy=True)
    if nominal_ah <= 0 or not 0 < threshold_pct <= 100 or p.ndim != 1 or not p.size or not np.isfinite(p).all():
        raise ValueError("invalid polynomial or threshold")
    p[-1] -= nominal_ah * threshold_pct / 100
    roots = np.roots(p)
    good = roots[np.isclose(roots.imag, 0) & (roots.real > 0)].real
    return float(good.min()) if good.size else np.nan

def remaining_useful_life(cycles, capacity, nominal_ah, threshold_pct=80, degree=2):
    """Return nonnegative cycles remaining, or NaN when no prediction exists."""
    cycles = np.asarray(cycles, dtype=float)
    eol = predict_eol_cycle(fit_degradation(cycles, capacity, degree), nominal_ah, threshold_pct)
    return np.nan if np.isnan(eol) else max(0.0, eol - float(cycles.max()))
