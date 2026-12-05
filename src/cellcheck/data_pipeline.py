"""Part D: cleaning and analytics."""
import numpy as np
import pandas as pd
from .basics import soh_percent, health_status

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


def latest_status(df, cells_df):
    """Return each cell's latest measurement, SOH percentage and classification."""
    last = df.sort_values("cycle").drop_duplicates("cell_id", keep="last")
    out = last.merge(cells_df, on="cell_id", how="left", validate="one_to_one")
    out["soh_pct"] = [
        soh_percent(c, n) for c, n in zip(out["capacity_ah"], out["nominal_capacity_ah"])
    ]
    out["status"] = out["soh_pct"].map(health_status)
    columns = ["cell_id", "chemistry", "cycle", "capacity_ah",
               "internal_resistance_mohm", "soh_pct", "status"]
    return out[columns].sort_values("cell_id").reset_index(drop=True)


def chemistry_summary(status_df):
    """Aggregate cell count, SOH and resistance by chemistry."""
    return status_df.groupby("chemistry").agg(
        n_cells=("cell_id", "count"),
        mean_soh=("soh_pct", "mean"),
        min_soh=("soh_pct", "min"),
        mean_resistance_mohm=("internal_resistance_mohm", "mean"),
    )


def resistance_growth(df):
    """Compute the percent resistance change from first to last cycle per cell."""
    grouped = df.sort_values("cycle").groupby("cell_id")["internal_resistance_mohm"]
    first, last = grouped.first(), grouped.last()
    return 100 * (last - first) / first


def soh_pivot(df, cells_df, every=100):
    """Return SOH by cell at cycles divisible by a positive sampling interval."""
    if every <= 0:
        raise ValueError("every must be positive")
    tmp = df.merge(cells_df[["cell_id", "nominal_capacity_ah"]], on="cell_id")
    tmp = tmp.loc[tmp["cycle"] % every == 0].copy()
    tmp["soh"] = 100 * tmp["capacity_ah"] / tmp["nominal_capacity_ah"]
    return tmp.pivot_table(index="cycle", columns="cell_id", values="soh")
