"""Compute features for every 5th trading day (non-overlapping weekly samples) + the latest day for live scoring."""
import sys, os
import pandas as pd
from features import build, to_long

ROOT = os.path.dirname(os.path.abspath(__file__))
as_of = sys.argv[1] if len(sys.argv) > 1 else None

panel = pd.read_parquet(os.path.join(ROOT, "data/panel.parquet"))
if as_of:
    panel = panel[panel.date <= as_of]
meta = pd.read_csv(os.path.join(ROOT, "data/meta.csv"))
F, fwd, fwd_ex, valid, sec, C = build(panel, meta)
dates = C.index[C.index >= "2008-06-01"]
train_dates = dates[::-1][::5][::-1]  # every 5th day counting back from the latest day
X = to_long(F, fwd, fwd_ex, valid, sec, train_dates)
X.to_parquet(os.path.join(ROOT, "data/dataset.parquet"))
# daily (all days) for the last 2 years -> used for event study / daily checks
print(X.shape, X.date.min().date(), X.date.max().date())
