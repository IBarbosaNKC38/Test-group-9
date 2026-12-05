"""Create slide-ready cleaning statistics, CSV summaries, and two SVG plots."""
from pathlib import Path
import sys
from html import escape
import pandas as pd
import numpy as np
from generate_data import generate_dataset
from cellcheck.data_pipeline import *
ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports"
REPORT.mkdir(exist_ok=True)
cycle, meta, _ = generate_dataset()
raw, cells = load_cycle_data(cycle), pd.read_csv(meta)
clean = clean_cycle_data(raw)
dedup = raw.drop_duplicates().sort_values(["cell_id","cycle"]).copy()
capacity = pd.to_numeric(dedup.capacity_ah, errors="coerce")
resistance = pd.to_numeric(dedup.internal_resistance_mohm, errors="coerce")
valid = capacity.mask(capacity <= 0)
med = valid.groupby(dedup.cell_id).transform(lambda s: s.rolling(11,center=True,min_periods=1).median())
spikes = (valid-med).abs() > .05*med
stats = {
    "Raw observations": len(raw), "Clean observations": len(clean),
    "Exact duplicate rows removed": len(raw)-len(dedup),
    "Missing capacity (unique rows)": int(capacity.isna().sum()),
    "Nonpositive capacity (unique rows)": int((capacity<=0).sum()),
    "Detected capacity spikes (unique rows)": int(spikes.sum()),
    "Missing/invalid resistance (unique rows)": int(resistance.isna().sum()),
    "Remaining missing capacity": int(clean.capacity_ah.isna().sum()),
    "Remaining missing resistance": int(clean.internal_resistance_mohm.isna().sum()),
    "Cells": clean.cell_id.nunique(),
}
status = latest_status(clean,cells)
summary = chemistry_summary(status)
growth = resistance_growth(clean)
pivot = soh_pivot(clean,cells)
for name, data in [("cleaning_statistics",pd.Series(stats,name="value")),("latest_status",status),
                   ("chemistry_summary",summary),("resistance_growth",growth),("soh_pivot",pivot)]:
    data.to_csv(REPORT/(name+".csv"), index=name!="latest_status")
colors = {"NMC":"#2563eb","LFP":"#16803d","NCA":"#bf521b"}
def chart(name,title,ylabel,lines,ymin,ymax,threshold=None):
    W,H=1000,570; L,T,R,B=95,75,780,490
    ux=lambda x:L+x/600*(R-L)
    uy=lambda y:B-(y-ymin)/(ymax-ymin)*(B-T)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="{L}" y="38" font-size="25" font-family="Arial" font-weight="bold">{escape(title)}</text>',
           '<g font-family="Arial" font-size="14" fill="#334155">']
    for x in range(0,601,100):
        X=ux(x); parts.append(f'<path d="M {X} {T} V {B}" stroke="#e2e8f0"/><text x="{X}" y="{B+23}" text-anchor="middle">{x}</text>')
    for y in np.linspace(ymin,ymax,6):
        Y=uy(y);parts.append(f'<path d="M {L} {Y} H {R}" stroke="#e2e8f0"/><text x="{L-15}" y="{Y+5}" text-anchor="end">{y:.0f}</text>')
    parts.append(f'<path d="M {L} {T} V {B} H {R}" fill="none" stroke="#334155"/><text x="{(L+R)/2}" y="{B+53}" text-anchor="middle">Cycle</text><text x="24" y="{(T+B)/2}" transform="rotate(-90 24 {(T+B)/2})" text-anchor="middle">{escape(ylabel)}</text>')
    if threshold is not None:
        Y=uy(threshold);parts.append(f'<path d="M {L} {Y} H {R}" stroke="#dc2626" stroke-width="2" stroke-dasharray="8 5"/><text x="{R+8}" y="{Y+5}" fill="#dc2626">80% EOL</text>')
    for i,(cid,chem,x,y) in enumerate(lines):
        col=colors[chem];dash=["","8 4","2 4"][i%3]
        points=" ".join(f"{ux(a):.2f},{uy(b):.2f}" for a,b in zip(x,y) if np.isfinite(b))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash}"/><path d="M 810 {90+i*23} H 845" stroke="{col}" stroke-width="2" stroke-dasharray="{dash}"/><text x="855" y="{95+i*23}">{cid} ({chem})</text>')
    parts.append("</g></svg>")
    (REPORT/name).write_text("".join(parts),encoding="utf-8")

soh_lines=[];res_lines=[]
for cid,g in clean.groupby("cell_id"):
    m=cells.loc[cells.cell_id==cid].iloc[0]
    soh_lines.append((cid,m.chemistry,g.cycle,100*g.capacity_ah/m.nominal_capacity_ah))
    res_lines.append((cid,m.chemistry,g.cycle,g.internal_resistance_mohm))
chart("soh_trends.svg","State of health after cleaning","SOH (%)",soh_lines,50,105,80)
chart("resistance_trends.svg","Internal resistance after cleaning","Resistance (mΩ)",res_lines,15,50)
print(pd.Series(stats).to_string())
print(status.round(2).to_string(index=False))
print(summary.round(2).to_string())
