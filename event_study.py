"""General news-shock reaction model.

Any market-moving news (earnings, regulation, FDA, lawsuits, M&A, guidance, macro) shows up as an abnormal
overnight gap on heavy volume. For every such shock in every stock since 2008 we measure
  day0  : the open->close move on the news day (does the market keep pushing intraday?)
  drift : next-week excess return, entry at the next open (what the planner could actually capture)
and learn when investors UNDER-react (drift continues) vs OVER-react (reversal), conditioned on
direction, shock size, volume, sector, pre-news trend, market regime and the day-0 follow-through.
Walk-forward tested like the main model.
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from features import wide

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")


def detect(panel, meta, as_of=None):
    if as_of:
        panel = panel[panel.date <= as_of]
    O, C, V, Hh, L = (wide(panel, c) for c in ["open", "close", "volume", "high", "low"])
    ret = C.pct_change(fill_method=None)
    vol = ret.rolling(63).std().shift()
    valid = C.shift() > 5
    mret = ret.where(valid).mean(axis=1)
    mO = (O / C.shift() - 1).where(valid).mean(axis=1)
    gap = O / C.shift() - 1
    gap_ex = gap.sub(mO, axis=0)                       # strip market-wide gap
    gz = gap_ex / vol
    vs = V / V.rolling(63).mean().shift()
    ev = (gz.abs() > 3) & (vs > 2.5) & valid
    day0 = C / O - 1
    day0_ex = day0.sub((C / O - 1).where(valid).mean(axis=1), axis=0)
    fwd = C.shift(-5) / O.shift(-1) - 1                 # buy next open, hold 1 week
    fwd_ex = fwd.sub(fwd.where(valid).mean(axis=1), axis=0)
    fwd20 = C.shift(-20) / O.shift(-1) - 1
    fwd20_ex = fwd20.sub(fwd20.where(valid).mean(axis=1), axis=0)
    pre21 = C.shift(1) / C.shift(22) - 1
    hi52 = C.shift(1) / C.shift(1).rolling(252).max() - 1
    mlevel = (1 + mret.fillna(0)).cumprod()
    m21 = mlevel / mlevel.shift(21) - 1
    mvol = mret.rolling(21).std()
    close_loc = (C - L) / (Hh - L)                      # where it closed in the day's range
    prior_events = ev.astype(float).rolling(252).sum().shift()

    def s(df, name):
        return df.where(ev).stack().rename(name)
    E = pd.concat([s(gap_ex, "gap"), s(gz, "gap_z"), s(vs, "vol_surge"), s(day0_ex, "day0"), s(fwd_ex, "drift5"),
                   s(fwd20_ex, "drift20"), s(pre21, "pre21"), s(hi52, "hi52"), s(vol, "vol63"),
                   s(close_loc, "close_loc"), s(prior_events, "prior_events"),
                   s(np.log(C * V), "log_dv")], axis=1)
    E = E.dropna(subset=["gap"])
    E.index.names = ["date", "ticker"]
    E = E.reset_index()
    E["mkt_r21"] = E.date.map(m21)
    E["mkt_vol21"] = E.date.map(mvol)
    E["sector"] = E.ticker.map(meta.set_index("ticker").sector).fillna("Unknown")
    E["dir"] = np.sign(E.gap)
    E["follow"] = np.sign(E.day0) == E.dir          # intraday follow-through after the gap
    E["month"] = E.date.dt.month
    return E


def tstat(x):
    x = x.dropna()
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan


def tables(E):
    D = E.dropna(subset=["drift5"]).copy()
    D["size"] = pd.cut(D.gap.abs(), [0, .05, .10, .20, 5], labels=["<5%", "5-10%", "10-20%", ">20%"])
    out = {}
    g = lambda by: D.groupby(by, observed=True).agg(n=("drift5", "size"), drift5_mean=("drift5", "mean"),
                                                   drift5_t=("drift5", tstat), drift5_hit=("drift5", lambda x: (x > 0).mean()),
                                                   drift20_mean=("drift20", "mean"))
    out["by_direction"] = g(["dir"])
    out["by_dir_size"] = g(["dir", "size"])
    out["by_dir_follow"] = g(["dir", "follow"])
    out["by_dir_sector"] = g(["dir", "sector"])
    D["regime"] = np.where(D.mkt_r21 < -0.05, "selloff", np.where(D.mkt_r21 > 0.03, "rally", "normal"))
    out["by_dir_regime"] = g(["dir", "regime"])
    D["pre"] = np.where(D.pre21 * D.dir > 0.05, "news_confirms_trend", np.where(D.pre21 * D.dir < -0.05, "news_against_trend", "flat"))
    out["by_dir_pretrend"] = g(["dir", "pre"])
    return out


FEATS = ["gap", "gap_z", "vol_surge", "day0", "pre21", "hi52", "vol63", "close_loc", "prior_events", "log_dv",
         "mkt_r21", "mkt_vol21", "dir", "month"]


def walk_forward(E):
    E = E.copy()
    for s in sorted(E.sector.unique()):
        E["sec_" + s.replace(" ", "_")] = (E.sector == s).astype(float)
    feats = FEATS + [c for c in E.columns if c.startswith("sec_")]
    E["follow"] = E.follow.astype(float)
    feats.append("follow")
    params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2)
    preds = []
    for y in range(2013, 2027):
        tr = E[(E.date < f"{y-1}-12-15") & E.drift5.notna()]
        te = E[E.date.dt.year == y].copy()
        m = lgb.train(params, lgb.Dataset(tr[feats], tr.drift5.clip(-.3, .3)), 300)
        te["pred"] = m.predict(te[feats])
        preds.append(te)
    P = pd.concat(preds)
    final = lgb.train(params, lgb.Dataset(E.dropna(subset=["drift5"])[feats], E.dropna(subset=["drift5"]).drift5.clip(-.3, .3)), 300)
    return P, final, feats


if __name__ == "__main__":
    import sys
    as_of = sys.argv[1] if len(sys.argv) > 1 else None
    panel = pd.read_parquet(os.path.join(ROOT, "data/panel.parquet"))
    meta = pd.read_csv(os.path.join(ROOT, "data/meta.csv"))
    E = detect(panel, meta, as_of)
    E.to_parquet(os.path.join(OUT, "events.parquet"))
    print("events:", len(E), "positive", (E.dir > 0).sum(), "negative", (E.dir < 0).sum())
    T = tables(E)
    with open(os.path.join(OUT, "event_tables.txt"), "w") as f:
        for k, v in T.items():
            txt = f"\n== {k}\n" + v.round(4).to_string()
            print(txt); f.write(txt)
    P, final, feats = walk_forward(E)
    P = P.dropna(subset=["drift5"])
    from scipy.stats import spearmanr
    print("\nOOS rank corr(pred, drift5):", spearmanr(P.pred, P.drift5).statistic)
    P["q"] = P.groupby(P.date.dt.year).pred.transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    q = P.groupby("q").agg(n=("drift5", "size"), drift5=("drift5", "mean"), hit=("drift5", lambda x: (x > 0).mean()), t=("drift5", tstat))
    print(q.to_string())
    q.to_csv(os.path.join(OUT, "event_model_quintiles.csv"))
    top = P[P.q == 4]
    print("top quintile by year:\n", top.groupby(top.date.dt.year).drift5.agg(["mean", "size"]).round(4).to_string())
    final.save_model(os.path.join(OUT, "event_model.txt"))
    pd.Series(final.feature_importance("gain"), index=feats).sort_values(ascending=False).to_csv(os.path.join(OUT, "event_model_importance.csv"))
