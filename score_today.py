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
contrib = m.predict(last[rj["feats"]], pred_contrib=True)[:, :-1]  # per-factor push on each stock's score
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

LABEL = {"r1": "1-day move", "r5": "last week's move", "r10": "2-week move", "r21": "1-month move", "r63": "3-month trend",
         "r126": "6-month trend", "mom_12_1": "12-month momentum", "ytd": "year-to-date move", "z5": "size of last week's move vs its usual swings",
         "dist_ma20": "distance from 20-day average", "dist_ma50": "distance from 50-day average", "dist_ma200": "distance from 200-day average",
         "rsi14": "RSI (overbought/oversold)", "bb_pctb": "position in its Bollinger band", "vol21": "recent volatility", "vol63": "3-month volatility",
         "vol_ratio": "volatility trend", "atr_pct": "daily trading range", "beta63": "market sensitivity (beta)", "idio_vol63": "company-specific volatility",
         "max_ret21": "biggest up-day this month", "min_ret21": "biggest down-day this month", "skew63": "return skew", "downside_vol": "downside volatility",
         "vol_surge5": "trading volume surge", "vol_surge1": "yesterday's volume", "log_dollar_vol": "trading liquidity", "dvol_trend": "volume trend",
         "obv_slope21": "buying vs selling volume", "up_vol_ratio21": "volume on up-days", "gap_last": "recent news gap", "gap_vol_event": "recent news shock",
         "days_since_event": "time since last news shock", "event_drift": "move since last news shock", "big_move_count63": "number of big moves lately",
         "gap1": "overnight gap", "hi52_prox": "distance below 52-week high", "lo52_prox": "distance above 52-week low", "new_high20": "fresh 20-day high",
         "sec_r5": "sector's last week", "sec_r21": "sector's last month", "sec_breadth": "sector breadth", "rel_sec_r5": "last week vs its sector",
         "rel_sec_r21": "last month vs its sector", "mkt_r5": "market's last week", "mkt_r21": "market's last month", "mkt_vol21": "market volatility",
         "mkt_breadth200": "market breadth", "mkt_dd": "market drawdown", "month": "time of year", "dow": "day of week", "is_dec_late": "late-December effect"}
RAW = {"r5": "r5", "r21": "r21", "r63": "r63", "dist_ma50": "dist_ma50", "hi52_prox": "hi52_prox", "rsi14": "rsi14"}
def why(i):
    c = pd.Series(contrib[i], index=rj["feats"])
    c = c[[f for f in c.index if f in LABEL]].sort_values(ascending=False).head(3)
    return "; ".join(f"{LABEL[f]} (+)" for f in c.index)
last_pos = {t: i for i, t in enumerate(last.ticker)}
def plain(r):
    bits = [f"{r.r21*100:+.0f}% past month", f"{r.r5*100:+.0f}% past week", f"{-r.hi52_prox*100:.0f}% below 52-wk high",
            f"swings ~{r.ann_vol*100:.0f}%/yr"]
    return ", ".join(bits) + ". Top model drivers: " + why(last_pos[r.ticker])
S["reason"] = S.apply(plain, axis=1)
S = S.sort_values("score_blend", ascending=False)
S.to_csv(os.path.join(OUT, "scores_all.csv"), index=False)
cand = S[(S.vol_rank <= 0.5) & (S.news_flag != "block")]
picks = cand.head(10)
picks.to_csv(os.path.join(OUT, "picks.csv"), index=False)
cols = ["model_rank", "ticker", "name", "sector", "score_blend", "ann_vol", "r5", "r21", "dist_ma50", "hi52_prox", "news_flag"]
# ---- daily picks: top 4 by model score among the calmer half of stocks, all different industries, max 2 per sector.
# (Walk-forward 2014-2026: calmer-half picks beat a 2-stable/2-volatile mix on return, Sharpe and drawdown;
#  volatile-stock gains in the backtest are mostly survivorship bias, not model skill.)
ok = S[(S.news_flag == "ok") & (S.vol_rank <= 0.5)].copy()
ok["grp"] = ok.industry.fillna(ok.sector)
chosen, used, secs = [], set(), {}
for _, r in ok.iterrows():
    if len(chosen) == 4:
        break
    if r.grp in used or secs.get(r.sector, 0) >= 2:
        continue
    chosen.append(r); used.add(r.grp); secs[r.sector] = secs.get(r.sector, 0) + 1
ladder = pd.DataFrame(chosen)
ladder["bucket"] = "calmer"
ladder.to_csv(os.path.join(OUT, "daily4.csv"), index=False)
print("DAILY 4:\n", ladder[["bucket", "ticker", "name", "industry", "reason"]].to_string(index=False))
print("as of", S.date.max().date())
print(picks[cols].round(3).to_string(index=False))
print("\nnext 15 candidates:\n", cand.iloc[10:25][cols].round(3).to_string(index=False))
print("\nhigh-vol names the model likes (excluded by the volatility rule):\n", S[S.vol_rank > 0.5].head(10)[cols].round(3).to_string(index=False))
