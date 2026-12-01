"""Refresh the price panel from Yahoo Finance (run on your own machine; needs internet).

    pip install yfinance pandas pyarrow
    python fetch_prices.py            # updates data/panel.parquet with history through the last close

Uses the ticker list in data/meta.csv (720 US stocks > $3B market cap). Add tickers there to widen the universe
(e.g. JPM, XOM, LLY, PLTR - missing from the free GitHub dataset used to build the model).
Prices are split/dividend adjusted (auto_adjust=True), matching the training data.
"""
import os, sys, time
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
START = "2007-01-01"


def fetch(tickers, start=START, chunk=100):
    import yfinance as yf
    out = []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        yt = [t.replace(".", "-") for t in batch]
        df = yf.download(yt, start=start, auto_adjust=True, group_by="ticker", progress=False, threads=True)
        for t, y in zip(batch, yt):
            if y not in df.columns.get_level_values(0):
                continue
            d = df[y].dropna(subset=["Close"]).reset_index()
            d.columns = [c.lower() for c in d.columns]
            d = d.rename(columns={"index": "date"})[["date", "open", "high", "low", "close", "volume"]]
            d["ticker"] = t
            out.append(d)
        print(f"  {min(i + chunk, len(tickers))}/{len(tickers)}")
        time.sleep(1)
    return pd.concat(out)


if __name__ == "__main__":
    meta = pd.read_csv(os.path.join(DATA, "meta.csv"))
    extra = sys.argv[1:]  # optional extra tickers on the command line
    if extra:
        add = pd.DataFrame(dict(ticker=extra, name=None, sector="Unknown", industry=None, market_cap=None, source="user"))
        meta = pd.concat([meta, add[~add.ticker.isin(meta.ticker)]])
        meta.to_csv(os.path.join(DATA, "meta.csv"), index=False)
    panel = fetch(meta.ticker.tolist())
    if panel.ticker.nunique() < 0.7 * len(meta):  # Yahoo throttled/failed: keep yesterday's picks rather than score a thin universe
        sys.exit(f"only {panel.ticker.nunique()} of {len(meta)} tickers downloaded - aborting")
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume"]:
        panel[c] = panel[c].astype("float32")
    panel.to_parquet(os.path.join(DATA, "panel.parquet"))
    print("panel:", panel.ticker.nunique(), "tickers through", panel.date.max().date())
