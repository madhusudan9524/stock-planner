"""Daily-horizon dataset: every trading day since 2010, all stock-level features cross-sectionally ranked.

Extra daily features on top of features.py:
  close_loc   where yesterday closed within its high-low range (0 = low, 1 = high)
  intraday1   yesterday's open->close move;  r2, r3 lagged daily returns
  range1      yesterday's high-low range / volatility
  ind_r1/ind_r5  industry average 1d/5d return, rel_ind_r1/r5 stock minus industry
  vol_rank_x_r1  interaction: reversal is stronger in volatile names
Targets (excess vs universe mean, entry at next open):
  y_oc  = close[t+1]/open[t+1]-1        (day trade: buy at open, sell at close)
  y_oo  = open[t+2]/open[t+1]-1         (buy at open, sell next morning)
  y_5d  = close[t+5]/open[t+1]-1        (one-week hold, the original model)
"""
import os, sys
import numpy as np
import pandas as pd
from features import build, wide

ROOT = os.path.dirname(os.path.abspath(__file__))
START = sys.argv[1] if len(sys.argv) > 1 else "2010-01-01"

panel = pd.read_parquet(os.path.join(ROOT, "data/panel.parquet"))
panel = panel[panel.date <= "2026-11-27"]
meta = pd.read_csv(os.path.join(ROOT, "data/meta.csv"))
F, fwd5, fwd5_ex, valid, sec, C = build(panel, meta)
O, Hh, L, V = (wide(panel, c) for c in ["open", "high", "low", "volume"])
O, Hh, L = O.reindex_like(C), Hh.reindex_like(C), L.reindex_like(C)
ret = C.pct_change(fill_method=None)
F["close_loc"] = (C - L) / (Hh - L)
F["intraday1"] = C / O - 1
F["r2"] = ret.shift(1)
F["r3"] = ret.shift(2)
F["range1"] = (Hh - L) / C / ret.rolling(21).std()
ind = meta.set_index("ticker").industry.reindex(C.columns).fillna(sec)
i1, i5 = {}, {}
for g, cols in ind.groupby(ind).groups.items():
    cols = list(cols)
    i1[g] = F["r1"][cols].mean(axis=1)
    i5[g] = F["r5"][cols].mean(axis=1)
F["ind_r1"] = pd.DataFrame({t: i1[ind[t]] for t in C.columns})
F["ind_r5"] = pd.DataFrame({t: i5[ind[t]] for t in C.columns})
F["rel_ind_r1"] = F["r1"] - F["ind_r1"]
F["rel_ind_r5"] = F["r5"] - F["ind_r5"]
F["vol_x_r1"] = F["r1"] * F["vol63"].rank(axis=1, pct=True)

def ex(df):
    df = df.where(valid).clip(-0.5, 1.0)
    return df.sub(df.mean(axis=1), axis=0)
T = {"y_oc": ex(C.shift(-1) / O.shift(-1) - 1), "y_oo": ex(O.shift(-2) / O.shift(-1) - 1), "y_5d": fwd5_ex,
     "raw_oc": (C.shift(-1) / O.shift(-1) - 1).where(valid), "raw_oo": (O.shift(-2) / O.shift(-1) - 1).where(valid),
     "raw_5d": (C.shift(-5) / O.shift(-1) - 1).where(valid)}

dates = C.index[C.index >= START]
MARKET = {"mkt_r5", "mkt_r21", "mkt_vol21", "mkt_breadth200", "mkt_dd", "month", "dow", "is_dec_late"}
mask = valid.loc[dates].values.ravel()
idx = pd.MultiIndex.from_product([dates, C.columns], names=["date", "ticker"])[mask]
cols = {}
for name, df in F.items():
    v = df.loc[dates].astype("float32")
    if name not in MARKET:  # cross-sectional percentile rank, centred
        v = v.rank(axis=1, pct=True) - 0.5
    cols[name] = v.values.ravel()[mask]
for name, df in T.items():
    cols[name] = df.loc[dates].astype("float32").values.ravel()[mask]
X = pd.DataFrame(cols, index=idx).reset_index()
X["sector"] = X.ticker.map(sec)
for c in [c for c in F if c not in MARKET]:
    X[c] = X[c].fillna(0).astype("float32")
X["vol_bucket"] = (F["vol63"].loc[dates].rank(axis=1, pct=True).values.ravel()[mask]).astype("float32")
X.to_parquet(os.path.join(ROOT, "data/daily_dataset.parquet"))
print(X.shape, X.date.min().date(), X.date.max().date(), "features:", len(F))
