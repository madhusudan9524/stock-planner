"""Score every stock on the latest date with the final (full-history) models and build the watchlist.

Selection rule validated in the walk-forward backtest: rank by blended score (70% LightGBM, 30% Ridge),
keep only the calmer half of the universe by 63-day volatility, take the top 10.
News flags (news_flags.csv: ticker,flag,note with flag in {block, caution, ok}) remove or mark names.
"""
import os, json, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from model import prep

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")

X = pd.read_parquet(os.path.join(ROOT, "data/dataset.parquet"))
X["date"] = pd.to_datetime(X["date"])
raw_last = X[X.date == X.date.max()][["ticker", "vol63", "r5", "r21", "r63", "dist_ma50", "hi52_prox", "rsi14", "gap_last", "days_since_event"]]
Xp, feats, _ = prep(X)
last = Xp[Xp.date == Xp.date.max()].copy()
m = lgb.Booster(model_file=os.path.join(OUT, "lgb_final.txt"))
rj = json.load(open(os.path.join(OUT, "ridge_final.json")))
last["score_lgb"] = m.predict(last[rj["feats"]])
last["score_ridge"] = last[rj["feats"]].values @ np.array(rj["ridge_coef"]) + rj["ridge_intercept"]
last["score_blend"] = last.score_lgb.rank(pct=True) * 0.7 + last.score_ridge.rank(pct=True) * 0.3
meta = pd.read_csv(os.path.join(ROOT, "data/meta.csv"))[["ticker", "name", "industry", "market_cap"]]
S = last[["date", "ticker", "sector", "score_lgb", "score_ridge", "score_blend"]].merge(raw_last, on="ticker").merge(meta, on="ticker", how="left")
S["vol_rank"] = S.vol63.rank(pct=True)
S["model_rank"] = S.score_blend.rank(ascending=False).astype(int)
S["ann_vol"] = S.vol63 * np.sqrt(252)

flags_path = os.path.join(ROOT, "news_flags.csv")
S["news_flag"], S["news_note"] = "ok", ""
if os.path.exists(flags_path):
    fl = pd.read_csv(flags_path).set_index("ticker")
    S["news_flag"] = S.ticker.map(fl.flag).fillna("ok")
    S["news_note"] = S.ticker.map(fl.note).fillna("")

S = S.sort_values("score_blend", ascending=False)
S.to_csv(os.path.join(OUT, "scores_all.csv"), index=False)
cand = S[(S.vol_rank <= 0.5) & (S.news_flag != "block")]
picks = cand.head(10)
picks.to_csv(os.path.join(OUT, "picks.csv"), index=False)
cols = ["model_rank", "ticker", "name", "sector", "score_blend", "ann_vol", "r5", "r21", "dist_ma50", "hi52_prox", "news_flag"]
# ---- daily ladder: 2 stable (calmer half) + 2 volatile (top 20% vol), all in different industries
ok = S[S.news_flag == "ok"].copy()
ok["grp"] = ok.industry.fillna(ok.sector)
chosen, used = [], set()
for pool, n in [(ok[ok.vol_rank <= 0.5], 2), (ok[ok.vol_rank >= 0.8], 2)]:
    k = 0
    for _, r in pool.iterrows():
        if k == n:
            break
        if r.grp in used or (r.sector in {c.sector for c in chosen} and len(chosen) < 3):
            continue
        chosen.append(r); used.add(r.grp); k += 1
ladder = pd.DataFrame(chosen)
ladder["bucket"] = ["stable", "stable", "volatile", "volatile"][:len(ladder)]
ladder.to_csv(os.path.join(OUT, "daily4.csv"), index=False)
print("DAILY 4:\n", ladder[["bucket", "ticker", "name", "sector", "industry", "ann_vol", "r21", "score_blend"]].round(3).to_string(index=False))
print("as of", S.date.max().date())
print(picks[cols].round(3).to_string(index=False))
print("\nnext 15 candidates:\n", cand.iloc[10:25][cols].round(3).to_string(index=False))
print("\nhigh-vol names the model likes (excluded by the volatility rule):\n", S[S.vol_rank > 0.5].head(10)[cols].round(3).to_string(index=False))
