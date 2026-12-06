"""Minimal Part D dependencies for fleet initialization."""
import numpy as np
import pandas as pd

def load_cycle_data(path):
    """Read cycling measurements from a CSV file."""
    return pd.read_csv(path)

def clean_cycle_data(df):
    """Deduplicate, sort, remove capacity spikes and fill gaps per cell."""
    out = df.drop_duplicates().copy()
    columns = ["capacity_ah", "internal_resistance_mohm"]
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out.loc[out["capacity_ah"] <= 0, "capacity_ah"] = np.nan
    out = out.sort_values(["cell_id", "cycle"]).reset_index(drop=True)
    median = out.groupby("cell_id")["capacity_ah"].transform(
        lambda s: s.rolling(11, center=True, min_periods=1).median()
    )
    out.loc[(out["capacity_ah"] - median).abs() > 0.05 * median, "capacity_ah"] = np.nan
    for col in columns:
        out[col] = out.groupby("cell_id")[col].transform(
            lambda s: s.interpolate().bfill().ffill()
        )
    return out
