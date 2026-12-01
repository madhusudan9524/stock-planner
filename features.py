"""Feature engine: ~45 factors per stock per day, all computed only from data known at that day's close.

Factor families
  momentum      r1 r5 r10 r21 r63 r126 mom_12_1 ytd
  reversal      z5 (5d return / vol), dist_ma20/50/200, rsi14, bb_pctb
  risk          vol21 vol63 vol_ratio atr_pct beta63 idio_vol63 max_ret21 min_ret21 skew63 downside_vol
  flow/volume   vol_surge5 vol_surge1 log_dollar_vol dvol_trend obv_slope21 up_vol_ratio21
  event proxies gap_last (latest big overnight gap*sign, earnings-like), gap_vol_event, days_since_event,
                event_drift (return since the event), big_move_count63
  range         hi52_prox lo52_prox new_high20
  sector        sec_r5 sec_r21 rel_sec_r5 rel_sec_r21 sec_breadth
  market regime mkt_r5 mkt_r21 mkt_vol21 mkt_breadth200 mkt_dd
  calendar      month dow is_dec_late
  sector type   one-hot sector (lets the model learn sector-specific behaviour)
Target
  fwd = close[t+5] / open[t+1] - 1  (buy at next open, hold ~1 week), minus the universe average (excess)
"""
import numpy as np
import pandas as pd

H = 5  # holding days


def wide(panel, col):
    return panel.pivot(index="date", columns="ticker", values=col).sort_index()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build(panel, meta, min_price=5.0):
    O, Hh, L, C, V = (wide(panel, c) for c in ["open", "high", "low", "close", "volume"])
    C = C.ffill(limit=3)
    ret = C.pct_change(fill_method=None)
    logC = np.log(C)
    F = {}

    # --- momentum
    for n in [1, 5, 10, 21, 63, 126]:
        F[f"r{n}"] = C / C.shift(n) - 1
    F["mom_12_1"] = C.shift(21) / C.shift(252) - 1
    year = C.index.year
    first = C.groupby(year).transform("first")
    F["ytd"] = C / first - 1

    # --- risk
    vol21 = ret.rolling(21).std()
    F["vol21"] = vol21
    F["vol63"] = ret.rolling(63).std()
    F["vol_ratio"] = vol21 / F["vol63"]
    tr = pd.concat([(Hh - L), (Hh - C.shift()).abs(), (L - C.shift()).abs()]).groupby(level=0).max()
    F["atr_pct"] = tr.rolling(14).mean() / C
    F["max_ret21"] = ret.rolling(21).max()
    F["min_ret21"] = ret.rolling(21).min()
    F["skew63"] = ret.rolling(63).skew()
    F["downside_vol"] = ret.where(ret < 0).rolling(63, min_periods=20).std()

    # --- market (equal-weight universe) & beta
    valid = (C > min_price)
    mret = ret.where(valid).mean(axis=1)
    mlevel = (1 + mret.fillna(0)).cumprod()
    cov = ret.rolling(63).cov(mret)
    beta = cov.div(mret.rolling(63).var(), axis=0)
    F["beta63"] = beta
    resid = ret - beta.mul(mret, axis=0)
    F["idio_vol63"] = resid.rolling(63).std()

    # --- reversal / oscillators
    F["z5"] = F["r5"] / (vol21 * np.sqrt(5))
    for n in [20, 50, 200]:
        F[f"dist_ma{n}"] = C / C.rolling(n).mean() - 1
    F["rsi14"] = C.apply(rsi)
    ma20, sd20 = C.rolling(20).mean(), C.rolling(20).std()
    F["bb_pctb"] = (C - (ma20 - 2 * sd20)) / (4 * sd20)

    # --- volume / flow
    dv = C * V
    F["vol_surge5"] = V.rolling(5).mean() / V.rolling(63).mean()
    F["vol_surge1"] = V / V.rolling(63).mean()
    F["log_dollar_vol"] = np.log(dv.rolling(21).mean())
    F["dvol_trend"] = dv.rolling(21).mean() / dv.rolling(126).mean()
    obv = (np.sign(ret) * V).cumsum()
    F["obv_slope21"] = (obv - obv.shift(21)) / V.rolling(21).sum()
    F["up_vol_ratio21"] = V.where(ret > 0).rolling(21, min_periods=5).sum() / V.rolling(21).sum()

    # --- event proxies (earnings / news shocks): big overnight gap on heavy volume
    gap = O / C.shift() - 1
    gz = gap / vol21.shift()
    vs = V / V.rolling(63).mean().shift()
    event = (gz.abs() > 2.5) & (vs > 2.0)
    ev_sign = np.sign(gap).where(event)
    ev_size = gap.where(event)
    F["gap_last"] = ev_size.ffill(limit=21)              # size & direction of last shock within 21d
    F["gap_vol_event"] = (ev_sign * vs).ffill(limit=21)   # signed volume intensity
    idx = pd.DataFrame(np.arange(len(C))[:, None].repeat(C.shape[1], 1), index=C.index, columns=C.columns)
    last_ev = idx.where(event).ffill()
    F["days_since_event"] = (idx - last_ev).clip(upper=63)
    ev_close = C.where(event).ffill()
    F["event_drift"] = (C / ev_close - 1).where(F["days_since_event"] <= 21)
    F["big_move_count63"] = (ret.abs() > 3 * vol21.shift()).rolling(63).sum()
    F["gap1"] = gap  # today's overnight gap

    # --- range
    F["hi52_prox"] = C / C.rolling(252).max() - 1
    F["lo52_prox"] = C / C.rolling(252).min() - 1
    F["new_high20"] = (C >= C.rolling(20).max()).astype(float)

    # --- sector
    sec = meta.set_index("ticker")["sector"].reindex(C.columns).fillna("Unknown")
    s5, s21, sb = {}, {}, {}
    above200 = (C > C.rolling(200).mean()).astype(float)
    for s, cols in sec.groupby(sec).groups.items():
        cols = list(cols)
        s5[s] = F["r5"][cols].mean(axis=1)
        s21[s] = F["r21"][cols].mean(axis=1)
        sb[s] = above200[cols].mean(axis=1)
    F["sec_r5"] = pd.DataFrame({t: s5[sec[t]] for t in C.columns})
    F["sec_r21"] = pd.DataFrame({t: s21[sec[t]] for t in C.columns})
    F["sec_breadth"] = pd.DataFrame({t: sb[sec[t]] for t in C.columns})
    F["rel_sec_r5"] = F["r5"] - F["sec_r5"]
    F["rel_sec_r21"] = F["r21"] - F["sec_r21"]

    # --- market regime (same value for every stock on a date)
    def bcast(s):
        return pd.DataFrame(np.repeat(s.values[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    F["mkt_r5"] = bcast(mlevel / mlevel.shift(5) - 1)
    F["mkt_r21"] = bcast(mlevel / mlevel.shift(21) - 1)
    F["mkt_vol21"] = bcast(mret.rolling(21).std())
    F["mkt_breadth200"] = bcast(above200.where(valid).mean(axis=1))
    F["mkt_dd"] = bcast(mlevel / mlevel.rolling(252).max() - 1)

    # --- calendar
    F["month"] = bcast(pd.Series(C.index.month, index=C.index).astype(float))
    F["dow"] = bcast(pd.Series(C.index.dayofweek, index=C.index).astype(float))
    F["is_dec_late"] = bcast(pd.Series(((C.index.month == 12) & (C.index.day >= 10)).astype(float), index=C.index))

    # --- target: buy next open, sell close t+H, excess vs universe mean
    fwd = C.shift(-H) / O.shift(-1) - 1
    fwd = fwd.where(valid)
    fwd = fwd.clip(-0.5, 1.0)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)

    return F, fwd, fwd_ex, valid, sec, C


def to_long(F, fwd, fwd_ex, valid, sec, dates):
    rows = []
    for name, df in F.items():
        rows.append(df.loc[dates].stack(future_stack=True).rename(name).astype("float32"))
    X = pd.concat(rows, axis=1)
    X["fwd"] = fwd.loc[dates].stack(future_stack=True)
    X["fwd_ex"] = fwd_ex.loc[dates].stack(future_stack=True)
    X["valid"] = valid.loc[dates].stack(future_stack=True)
    X = X[X["valid"] == True].drop(columns="valid")
    X.index.names = ["date", "ticker"]
    X = X.reset_index()
    X["sector"] = X["ticker"].map(sec)
    return X
