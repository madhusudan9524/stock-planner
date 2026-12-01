"""Walk-forward training + honest out-of-sample evaluation.

* Stock-level features are converted to cross-sectional percentile ranks each week (robust to regime shifts);
  market-regime/calendar features stay raw so the model can learn *when* a factor works.
* Each test year is predicted by a model trained only on data that ended >= 2 weeks before that year began.
* Models: LightGBM (non-linear, learns sector/regime interactions) and Ridge (linear, gives readable factor weights).
"""
import os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)

MARKET = ["mkt_r5", "mkt_r21", "mkt_vol21", "mkt_breadth200", "mkt_dd", "month", "dow", "is_dec_late"]
DROP = ["date", "ticker", "fwd", "fwd_ex", "sector"]
SECTORS = None
COST = 0.0010  # 10 bp round trip per weekly rebalance
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=800,
                  feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 350


def prep(X):
    global SECTORS
    X = X.copy()
    stock_feats = [c for c in X.columns if c not in DROP + MARKET]
    X[stock_feats] = X.groupby("date")[stock_feats].rank(pct=True) - 0.5
    X[stock_feats] = X[stock_feats].fillna(0.0)
    X["y"] = X.groupby("date")["fwd_ex"].rank(pct=True) - 0.5
    SECTORS = sorted(X["sector"].dropna().unique())
    for s in SECTORS:
        X["sec_" + s.replace(" ", "_")] = (X["sector"] == s).astype("float32")
    feats = [c for c in X.columns if c not in DROP + ["y"]]
    return X, feats, stock_feats


def factor_ics(X, stock_feats):
    """Univariate test: does each factor (by itself) predict next-week excess return?"""
    res = []
    g = X.dropna(subset=["fwd_ex"]).groupby("date")
    for f in stock_feats:
        ics = g.apply(lambda d: spearmanr(d[f], d["fwd_ex"]).statistic if d[f].std() > 0 else np.nan).dropna()
        res.append(dict(factor=f, mean_ic=ics.mean(), t_stat=ics.mean() / ics.std() * np.sqrt(len(ics)),
                        hit=(ics > 0).mean(), ic_2020plus=ics[ics.index >= "2020-01-01"].mean()))
    return pd.DataFrame(res).sort_values("t_stat", key=abs, ascending=False)


def evaluate(P, score_col, label):
    """Weekly portfolio stats from out-of-sample predictions."""
    rows = []
    for d, g in P.dropna(subset=["fwd_ex"]).groupby("date"):
        g = g.sort_values(score_col, ascending=False)
        n = len(g)
        top10, dec = g.head(10), g.head(max(n // 10, 1))
        bot = g.tail(max(n // 10, 1))
        rows.append(dict(date=d, ic=spearmanr(g[score_col], g["fwd_ex"]).statistic,
                         top10_ex=top10.fwd_ex.mean(), top10_abs=top10.fwd.mean(), top10_hit=(top10.fwd_ex > 0).mean(),
                         top10_up=(top10.fwd > 0).mean(), dec_ex=dec.fwd_ex.mean(), bot_ex=bot.fwd_ex.mean(),
                         mkt=g.fwd.mean(), univ_up=(g.fwd > 0).mean()))
    W = pd.DataFrame(rows).set_index("date")
    W["ls"] = W.dec_ex - W.bot_ex
    W["top10_net"] = W.top10_abs - COST
    return W


def summarize(W, label):
    ann = 52
    s = dict(model=label, weeks=len(W), mean_ic=W.ic.mean(), ic_t=W.ic.mean() / W.ic.std() * np.sqrt(len(W)),
             ic_pos_weeks=(W.ic > 0).mean(),
             top10_excess_wk=W.top10_ex.mean(), top10_pick_beats_mkt=W.top10_hit.mean(),
             top10_pick_up=W.top10_up.mean(), universe_pick_up=W.univ_up.mean(),
             top10_weeks_beat_mkt=(W.top10_ex > 0).mean(),
             top_decile_excess_wk=W.dec_ex.mean(), bottom_decile_excess_wk=W.bot_ex.mean(),
             long_short_wk=W.ls.mean(),
             top10_net_ann=(1 + W.top10_net).prod() ** (ann / len(W)) - 1,
             market_ann=(1 + W.mkt).prod() ** (ann / len(W)) - 1,
             top10_sharpe=W.top10_net.mean() / W.top10_net.std() * np.sqrt(ann),
             market_sharpe=W.mkt.mean() / W.mkt.std() * np.sqrt(ann),
             top10_maxdd=((1 + W.top10_net).cumprod() / (1 + W.top10_net).cumprod().cummax() - 1).min())
    return s


def walk_forward(X, feats, first_test_year=2013):
    preds = []
    years = sorted(X.date.dt.year.unique())
    for y in [y for y in years if y >= first_test_year]:
        cutoff = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=14)
        tr = X[(X.date < cutoff) & X.y.notna()]
        te = X[X.date.dt.year == y].copy()
        m = lgb.train(LGB_PARAMS, lgb.Dataset(tr[feats], tr.y), ROUNDS)
        te["score_lgb"] = m.predict(te[feats])
        r = Ridge(alpha=50.0).fit(tr[feats], tr.y)
        te["score_ridge"] = r.predict(te[feats])
        te["score_blend"] = te.groupby("date").score_lgb.rank(pct=True) * 0.7 + te.groupby("date").score_ridge.rank(pct=True) * 0.3
        preds.append(te)
        print("test year", y, "train rows", len(tr))
    return pd.concat(preds)


def final_models(X, feats):
    tr = X[X.y.notna()]
    m = lgb.train(LGB_PARAMS, lgb.Dataset(tr[feats], tr.y), ROUNDS)
    r = Ridge(alpha=50.0).fit(tr[feats], tr.y)
    imp = pd.DataFrame(dict(factor=feats, lgb_gain=m.feature_importance("gain"), ridge_weight=r.coef_))
    imp["lgb_gain_pct"] = imp.lgb_gain / imp.lgb_gain.sum() * 100
    return m, r, imp.sort_values("lgb_gain_pct", ascending=False)


if __name__ == "__main__":
    X = pd.read_parquet(os.path.join(ROOT, "data/dataset.parquet"))
    X["date"] = pd.to_datetime(X["date"])
    X, feats, stock_feats = prep(X)
    print("features:", len(feats))

    ic = factor_ics(X, stock_feats)
    ic.to_csv(os.path.join(OUT, "factor_ic.csv"), index=False)
    print(ic.head(20).to_string())

    P = walk_forward(X, feats)
    P[["date", "ticker", "sector", "fwd", "fwd_ex", "score_lgb", "score_ridge", "score_blend"]].to_parquet(os.path.join(OUT, "oos_predictions.parquet"))
    summ, weekly = [], {}
    for col in ["score_lgb", "score_ridge", "score_blend"]:
        W = evaluate(P, col, col)
        weekly[col] = W
        summ.append(summarize(W, col))
        W.to_csv(os.path.join(OUT, f"weekly_{col}.csv"))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUT, "backtest_summary.csv"), index=False)
    print(S.T.to_string())

    # by year and by sector for the blend
    Wb = weekly["score_blend"]
    by_year = Wb.groupby(Wb.index.year).agg(mean_ic=("ic", "mean"), top10_ex=("top10_ex", "mean"),
                                            top10_hit=("top10_hit", "mean"), ls=("ls", "mean"), mkt=("mkt", "mean"))
    by_year.to_csv(os.path.join(OUT, "by_year.csv"))
    print(by_year.to_string())
    sec_ic = P.dropna(subset=["fwd_ex"]).groupby(["sector", "date"]).apply(
        lambda d: spearmanr(d.score_blend, d.fwd_ex).statistic if len(d) > 8 else np.nan).groupby("sector").agg(["mean", "count"])
    sec_ic.to_csv(os.path.join(OUT, "sector_ic.csv"))
    print(sec_ic.to_string())

    m, r, imp = final_models(X, feats)
    imp.to_csv(os.path.join(OUT, "factor_weights.csv"), index=False)
    m.save_model(os.path.join(OUT, "lgb_final.txt"))
    json.dump(dict(feats=feats, ridge_coef=list(map(float, r.coef_)), ridge_intercept=float(r.intercept_)),
              open(os.path.join(OUT, "ridge_final.json"), "w"))
    print(imp.head(25).to_string())
