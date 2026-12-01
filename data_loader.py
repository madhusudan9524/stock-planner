"""Build a clean daily OHLCV panel for the investment planner.

Sources (both public GitHub repos, read as plain CSV/JSON data):
  * eshaanmattoo/us_stocks          - split/dividend-adjusted daily OHLCV (yfinance), full history
  * YanlongLai/us-stocks-daily-report - 3y daily bars for ~36 large caps/ETFs (fills gaps: AMD, MU, INTC, TSM ...)

Output: data/panel.parquet  (long format: date, ticker, open, high, low, close, volume)
        data/meta.csv       (ticker, name, sector, industry, market_cap)
"""
import json, os, sys, glob
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
START = "2007-01-01"

# Normalise sector labels to something closer to GICS
SECTOR_FIX = {"Finance": "Financials", "Telecommunications": "Communication", "Basic Materials": "Materials",
              "Miscellaneous": "Industrials"}

# Manual metadata for supplement tickers (only used when the ticker is missing from the main set)
SUPP_META = {
    "AMD": ("Advanced Micro Devices", "Technology", "Semiconductors"),
    "MU": ("Micron Technology", "Technology", "Semiconductors"),
    "INTC": ("Intel", "Technology", "Semiconductors"),
    "TSM": ("Taiwan Semiconductor (ADR)", "Technology", "Semiconductors"),
    "AVGO": ("Broadcom", "Technology", "Semiconductors"),
    "QCOM": ("Qualcomm", "Technology", "Semiconductors"),
    "MRVL": ("Marvell Technology", "Technology", "Semiconductors"),
    "SNDK": ("SanDisk", "Technology", "Semiconductors"),
    "ORCL": ("Oracle", "Technology", "Computer Software"),
    "UNH": ("UnitedHealth Group", "Health Care", "Managed Health Care"),
    "COST": ("Costco", "Consumer Discretionary", "Retail"),
    "SBUX": ("Starbucks", "Consumer Discretionary", "Restaurants"),
    "NET": ("Cloudflare", "Technology", "Computer Software"),
    "ISRG": ("Intuitive Surgical", "Health Care", "Medical Devices"),
    "ABNB": ("Airbnb", "Consumer Discretionary", "Travel"),
    "NFLX": ("Netflix", "Communication", "Entertainment"),
    "OKLO": ("Oklo", "Utilities", "Nuclear"),
    "IREN": ("IREN", "Technology", "Data Centers"),
    "BABA": ("Alibaba (ADR)", "Consumer Discretionary", "Internet Retail"),
}
ETFS = {"VOO", "QQQ", "TLT", "SOXL", "SPYV", "EWT"}


def load_main(repo):
    lists = []
    for f in ("nasdaq_list.csv", "nyse_list.csv"):
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            lists.append(pd.read_csv(p))
    if not lists:  # cloud run: reuse the shipped meta.csv for names/sectors
        M = pd.read_csv(os.path.join(DATA, "meta.csv")).set_index("ticker")
        L = pd.DataFrame({"Name": M.name, "Sector": M.sector, "Industry": M.industry, "Market Cap": M.market_cap})
    else:
        L = pd.concat(lists).drop_duplicates("Symbol").set_index("Symbol")
    frames, meta = [], []
    for path in glob.glob(os.path.join(repo, "n*", "*", "*.csv")):
        t = os.path.basename(path)[:-4]
        try:
            df = pd.read_csv(path, usecols=["Date", "Open", "High", "Low", "Close", "Volume"])
        except Exception:
            continue
        df = df[df.Date >= START]
        if len(df) < 300:
            continue
        df.columns = ["date", "open", "high", "low", "close", "volume"]
        df["ticker"] = t
        frames.append(df)
        r = L.loc[t] if t in L.index else None
        meta.append(dict(ticker=t, name=None if r is None else r["Name"],
                         sector=SECTOR_FIX.get(r["Sector"], r["Sector"]) if r is not None and isinstance(r["Sector"], str) else "Unknown",
                         industry=None if r is None else r["Industry"],
                         market_cap=None if r is None else pd.to_numeric(r["Market Cap"], errors="coerce"),
                         source="main"))
    return pd.concat(frames), pd.DataFrame(meta)


def load_supp(repo, have):
    frames, meta = [], []
    for path in glob.glob(os.path.join(repo, "dashboard", "history", "*.json")):
        t = os.path.basename(path)[:-5]
        if t == "index":
            continue
        d = json.load(open(path))
        df = pd.DataFrame(d["bars"], columns=d["fields"])[["date", "open", "high", "low", "close", "volume"]]
        df["ticker"] = t
        if t in ETFS:
            frames.append(df); continue
        if t in have or t not in SUPP_META:
            continue
        frames.append(df)
        n, s, i = SUPP_META[t]
        meta.append(dict(ticker=t, name=n, sector=s, industry=i, market_cap=np.nan, source="supplement"))
    return pd.concat(frames), pd.DataFrame(meta)


def main(main_repo, supp_repo, as_of=None):
    px, meta = load_main(main_repo)
    sx, smeta = load_supp(supp_repo, set(meta.ticker))
    panel = pd.concat([px, sx])
    panel["date"] = pd.to_datetime(panel["date"])
    if as_of:  # drop partial intraday bars
        panel = panel[panel.date <= as_of]
    panel = panel.dropna(subset=["close"]).drop_duplicates(["date", "ticker"])
    # keep only dates where most of the universe has a price (supplement repo runs ahead of the main one)
    cnt = panel.groupby("date").ticker.count()
    panel = panel[panel.date.isin(cnt[cnt >= 0.5 * cnt.max()].index)]
    for c in ["open", "high", "low", "close", "volume"]:
        panel[c] = panel[c].astype("float32")
    panel.to_parquet(os.path.join(DATA, "panel.parquet"))
    pd.concat([meta, smeta]).to_csv(os.path.join(DATA, "meta.csv"), index=False)
    print(panel.ticker.nunique(), "tickers", panel.date.min().date(), "->", panel.date.max().date(), len(panel), "rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
