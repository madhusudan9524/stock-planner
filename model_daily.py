"""Walk-forward comparison of advanced models for daily stock selection.

Models: LightGBM regression, LightGBM LambdaRank (learning-to-rank per day), MLP neural net, Ridge, and a rank ensemble.
Targets: y_oc (buy open, sell same close), y_oo (buy open, sell next open), y_5d (one-week hold).
Each block of test years is predicted by models trained only on the prior 6 years (2-week gap).
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
X = pd.read_parquet(os.path.join(ROOT, "data/daily_dataset.parquet"))
TARGETS = ["y_oc", "y_oo", "y_5d"]
RAW = {"y_oc": "raw_oc", "y_oo": "raw_oo", "y_5d": "raw_5d"}
DROP = {"date", "ticker", "sector", "vol_bucket"} | set(TARGETS) | set(RAW.values())
SECS = sorted(X.sector.dropna().unique())
for s in SECS:
    X["sec_" + s.replace(" ", "_")] = (X.sector == s).astype("float32")
FEATS = [c for c in X.columns if c not in DROP]
X["year"] = X.date.dt.year
BLOCKS = [(2014, 2015), (2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026)]
P_REG = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.7,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2)
P_RANK = dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7,
              lambdarank_truncation_level=40, label_gain=list(range(32)), verbose=-1, num_threads=2)


def fit_predict(target, models):
    preds = []
    for y0, y1 in BLOCKS:
        t0 = time.time()
        cut = pd.Timestamp(f"{y0}-01-01") - pd.Timedelta(days=14)
        tr = X[(X.date < cut) & (X.date >= cut - pd.DateOffset(years=6)) & X[target].notna()]
        tr = tr[tr.date.isin(tr.date.drop_duplicates().iloc[::2])]  # every 2nd day: less overlap, faster
        te = X[(X.year >= y0) & (X.year <= y1)][["date", "ticker", "vol_bucket", "sector", target, RAW[target]] + FEATS].copy()
        yr = tr.groupby("date")[target].rank(pct=True) - 0.5
        if "lgb" in models:
            m = lgb.train(P_REG, lgb.Dataset(tr[FEATS], yr), 300)
            te["lgb"] = m.predict(te[FEATS])
        if "rank" in models:
            trs = tr.sort_values("date")
            lab = (trs.groupby("date")[target].rank(pct=True) * 31.999).astype(int)
            grp = trs.groupby("date", sort=True).size().values
            m = lgb.train(P_RANK, lgb.Dataset(trs[FEATS], lab, group=grp), 300)
            te["rank"] = m.predict(te[FEATS])
        if "ridge" in models:
            te["ridge"] = Ridge(alpha=100).fit(tr[FEATS], yr).predict(te[FEATS])
        if "mlp" in models:
            s = tr.sample(min(200_000, len(tr)), random_state=0)
            mu, sd = s[FEATS].mean(), s[FEATS].std() + 1e-6
            nn = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=1024, learning_rate_init=1e-3,
                              max_iter=12, early_stopping=True, random_state=0)
            nn.fit(((s[FEATS] - mu) / sd).fillna(0).values, yr.loc[s.index].values)
            te["mlp"] = nn.predict(((te[FEATS] - mu) / sd).fillna(0).values)
        r = te.groupby("date")[models].rank(pct=True)
        te["ens"] = r.mean(axis=1)
        preds.append(te[["date", "ticker", "vol_bucket", "sector", target, RAW[target]] + models + ["ens"]])
        print(f"  {target} {y0}-{y1}: train {len(tr):,} rows, {time.time()-t0:.0f}s", flush=True)
    return pd.concat(preds)


def evaluate(P, target, col, cost, step=1, k=4, mode="top"):
    """Daily (or every `step` days) top-k portfolio, equal weight, round-trip cost per rebalance."""
    raw = RAW[target]
    P = P[P.date.isin(P.date.drop_duplicates().iloc[::step])].dropna(subset=[raw])
    if mode == "mix":  # 2 calmer-half + 2 most-volatile-20%
        a = P[P.vol_bucket <= 0.5].sort_values(col, ascending=False).groupby("date").head(2)
        b = P[P.vol_bucket >= 0.8].sort_values(col, ascending=False).groupby("date").head(2)
        sel = pd.concat([a, b])
    else:
        sel = P.sort_values(col, ascending=False).groupby("date").head(k)
    g = sel.groupby("date")
    port = g[raw].mean() - cost
    mkt = P.groupby("date")[raw].mean()
    ic = P.groupby("date").apply(lambda d: d[col].corr(d[target], method="spearman"))
    per_year = 252 / step
    eq = (1 + port).cumprod()
    return dict(target=target, model=col, k=k if mode == "top" else "2+2", cost_bp=cost * 1e4, days=len(port),
                ic=ic.mean(), ic_t=ic.mean() / ic.std() * np.sqrt(len(ic)),
                pick_up=(sel[raw] > 0).mean(), pick_beats_mkt=(sel[target] > 0).mean(),
                days_beat_mkt=((port + cost) > mkt).mean(), avg_net_pct=port.mean() * 100, mkt_pct=mkt.mean() * 100,
                ann_net=eq.iloc[-1] ** (per_year / len(port)) - 1, mkt_ann=(1 + mkt).prod() ** (per_year / len(mkt)) - 1,
                sharpe=port.mean() / port.std() * np.sqrt(per_year), maxdd=(eq / eq.cummax() - 1).min())


if __name__ == "__main__":
    models = ["lgb", "rank", "ridge", "mlp"]
    allres = []
    for target in TARGETS:
        ms = models if target != "y_5d" else ["lgb", "ridge"]
        P = fit_predict(target, ms)
        P.to_parquet(os.path.join(OUT, f"daily_oos_{target}.parquet"))
        step = 5 if target == "y_5d" else 1
        for col in ms + ["ens"]:
            for cost in (0.0, 0.0005, 0.001):
                allres.append(evaluate(P, target, col, cost, step))
        for cost in (0.0, 0.0005, 0.001):
            allres.append(evaluate(P, target, "ens", cost, step, mode="mix"))
            allres.append(evaluate(P, target, "ens", cost, step, k=10))
        R = pd.DataFrame(allres)
        R.to_csv(os.path.join(OUT, "daily_model_comparison.csv"), index=False)
        print(R[R.target == target].round(4).to_string(index=False), flush=True)
