"""Live news / regulatory / scientific scanner (run on your own machine; needs internet).

Sources (all free, no API key):
  * Google News RSS per ticker               - company headlines (results, guidance, lawsuits, M&A, analyst moves)
  * SEC EDGAR "current 8-K" Atom feed         - material corporate events filed in the last day
  * Federal Register API                      - new / proposed federal rules (export controls, tariffs, drug pricing ...)
  * FDA press-release RSS                     - approvals, rejections, safety actions
  * Federal Reserve press-release RSS         - monetary policy
  * Yahoo Finance earnings calendar (yfinance)- earnings inside the 1-week holding window

Every item is classified into an event TYPE and DIRECTION with keyword rules, mapped to tickers and sectors,
and written to news_flags.csv, which score_today.py reads:
  block   -> removed from the buy list (e.g. trading halt, fraud probe, going-concern, delisting, ETF)
  caution -> kept but marked (earnings in window, new regulation hitting the sector, big news gap already traded)
Backtest note: the general news-shock study (event_study.py) found that by the next open the average news
effect is already priced in, so news is used as a RISK FILTER, not as a reason to buy.
"""
import os, re, sys, json, datetime as dt
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "investment-planner research script (contact: you@example.com)"}  # SEC requires a UA with contact

# ---- event taxonomy: (type, direction, severity, regex)
RULES = [
    ("fraud_or_probe", -1, "block", r"\b(SEC (charges|probe|investigation)|DOJ (probe|investigation)|fraud|subpoena|accounting irregular|restat(e|ement))"),
    ("delisting_halt", -1, "block", r"\b(delist|trading halt|halted|going concern|chapter 11|bankrupt)"),
    ("guidance_cut", -1, "caution", r"\b(cuts?|lowers?|slashes?|withdraws?) (its )?(guidance|outlook|forecast)|profit warning|misses? estimates"),
    ("guidance_raise", 1, "ok", r"\b(raises?|boosts?|lifts?) (its )?(guidance|outlook|forecast)|beats? estimates|record revenue"),
    ("export_control", -1, "caution", r"export (control|curb|restriction|ban|licen[cs]e)|entity list|chip (ban|curbs?)"),
    ("tariff", -1, "caution", r"\btariff|trade war|section 232|section 301|anti-?dumping"),
    ("antitrust", -1, "caution", r"antitrust|FTC (sues|lawsuit|challenge)|monopol|break ?up"),
    ("drug_pricing", -1, "caution", r"drug pric|most.favou?red.nation|medicare negotiat|price cap"),
    ("fda_negative", -1, "caution", r"complete response letter|\bCRL\b|FDA (rejects|declines|delays)|clinical hold|trial (fails|failed|halted)|missed (its )?primary endpoint"),
    ("fda_positive", 1, "ok", r"FDA (approves|approval|clears|grants)|breakthrough (therapy|designation)|met (its )?primary endpoint|positive (topline|phase)"),
    ("mna_target", 1, "caution", r"(to be acquired|agrees to be bought|takeover (bid|offer)|buyout|acquired by)"),
    ("mna_acquirer", 0, "ok", r"\b(to acquire|agrees to buy|acquisition of)"),
    ("rating_change", 0, "ok", r"\b(upgrade|downgrade|initiates coverage|price target)"),
    ("rates_macro", 0, "ok", r"rate (hike|cut)|FOMC|inflation|CPI|payrolls|jobs report"),
    ("litigation", -1, "caution", r"class action|lawsuit|verdict|settlement"),
    ("cyber_outage", -1, "caution", r"data breach|cyberattack|ransomware|outage|recall"),
]

SECTOR_KEYWORDS = {
    "Technology": r"semiconductor|chip|AI chip|software|cloud|data center",
    "Health Care": r"FDA|drug|pharma|biotech|medicare|medicaid|medical device",
    "Energy": r"oil|OPEC|natural gas|crude|refin",
    "Financials": r"bank|capital requirement|basel|insurer|insurance",
    "Utilities": r"utility|power grid|FERC|nuclear",
    "Consumer Discretionary": r"retail|consumer spending|automaker|tariff",
    "Industrials": r"defen[cs]e spending|airline|FAA|railroad",
    "Real Estate": r"REIT|mortgage rate|commercial real estate",
}


def classify(text):
    hits = []
    for typ, d, sev, rx in RULES:
        if re.search(rx, text, re.I):
            hits.append((typ, d, sev))
    return hits


def rss(url):
    import feedparser
    try:
        return feedparser.parse(url, request_headers=UA).entries
    except Exception as e:
        print("feed failed", url, e)
        return []


def company_news(tickers, names, days=3):
    rows = []
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days)
    for t in tickers:
        q = f'"{names.get(t, t)}" OR {t} stock'
        url = "https://news.google.com/rss/search?q=" + re.sub(r"\s+", "+", q) + "&hl=en-US&gl=US&ceid=US:en"
        for e in rss(url)[:30]:
            ts = dt.datetime(*e.published_parsed[:6]) if getattr(e, "published_parsed", None) else None
            if ts and ts < cutoff:
                continue
            for typ, d, sev in classify(e.title):
                rows.append(dict(ticker=t, source="news", type=typ, direction=d, severity=sev, title=e.title, time=ts))
    return rows


def sec_8k(tickers):
    rows = []
    cik_map = {}
    try:
        import urllib.request
        req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json", headers=UA)
        j = json.load(urllib.request.urlopen(req))
        cik_map = {v["ticker"]: str(v["cik_str"]) for v in j.values()}
    except Exception as e:
        print("SEC ticker map failed", e)
    feed = rss("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=100&output=atom")
    inv = {v: k for k, v in cik_map.items() if k in tickers}
    for e in feed:
        m = re.search(r"\((\d{7,10})\)", e.title)
        if m and str(int(m.group(1))) in inv:
            t = inv[str(int(m.group(1)))]
            summary = getattr(e, "summary", "")
            items = re.findall(r"Item (\d\.\d\d)", summary)
            sev = "caution" if any(i in ("2.06", "4.01", "4.02", "5.02") for i in items) else "ok"  # impairment, auditor change, non-reliance, exec departure
            if "4.02" in items:
                sev = "block"
            rows.append(dict(ticker=t, source="sec_8k", type="8k:" + ",".join(items), direction=0, severity=sev, title=e.title, time=None))
    return rows


def federal_register(sector_of):
    rows = []
    try:
        import urllib.request
        url = ("https://www.federalregister.gov/api/v1/documents.json?per_page=100&order=newest"
               "&conditions[type][]=RULE&conditions[type][]=PRORULE")
        docs = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA)))["results"]
    except Exception as e:
        print("Federal Register failed", e)
        return rows
    for d in docs:
        text = (d.get("title") or "") + " " + (d.get("abstract") or "")
        for typ, di, sev in classify(text):
            for sec, rx in SECTOR_KEYWORDS.items():
                if re.search(rx, text, re.I):
                    rows.append(dict(ticker="*" + sec, source="federal_register", type=typ, direction=di, severity="caution",
                                     title=d.get("title"), time=d.get("publication_date")))
    return rows


def fda_and_fed():
    rows = []
    for src, url in [("fda", "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml"),
                     ("fed", "https://www.federalreserve.gov/feeds/press_all.xml")]:
        for e in rss(url)[:40]:
            for typ, d, sev in classify(e.title):
                rows.append(dict(ticker="*Health Care" if src == "fda" else "*ALL", source=src, type=typ, direction=d,
                                 severity="ok", title=e.title, time=getattr(e, "published", None)))
    return rows


def earnings_in_window(tickers, days=7):
    rows = []
    try:
        import yfinance as yf
    except ImportError:
        return rows
    today = dt.date.today()
    for t in tickers:
        try:
            cal = yf.Ticker(t.replace(".", "-")).calendar
            ed = cal.get("Earnings Date") if isinstance(cal, dict) else None
            ed = ed[0] if isinstance(ed, (list, tuple)) and ed else ed
            if ed and 0 <= (pd.Timestamp(ed).date() - today).days <= days:
                rows.append(dict(ticker=t, source="calendar", type="earnings_in_window", direction=0, severity="caution",
                                 title=f"Earnings on {ed}", time=None))
        except Exception:
            pass
    return rows


def main(top_n=60):
    meta = pd.read_csv(os.path.join(ROOT, "data/meta.csv"))
    scores_path = os.path.join(ROOT, "output/scores_all.csv")
    # scan the model's best candidates (scanning all 700 names through Google News is slow)
    tickers = pd.read_csv(scores_path).ticker.head(top_n).tolist() if os.path.exists(scores_path) else meta.ticker.tolist()[:top_n]
    names = dict(zip(meta.ticker, meta.name.fillna(meta.ticker).str.replace(r" (Inc|Corp|Common Stock|Class A).*", "", regex=True)))
    rows = company_news(tickers, names) + sec_8k(set(tickers)) + earnings_in_window(tickers)
    rows += federal_register(None) + fda_and_fed()
    N = pd.DataFrame(rows)
    N.to_csv(os.path.join(ROOT, "output/news_items.csv"), index=False)
    if N.empty:
        print("no news items"); return
    # collapse to one flag per ticker (worst severity wins); sector-wide items apply to every ticker in the sector
    sev_rank = {"ok": 0, "caution": 1, "block": 2}
    sec_of = meta.set_index("ticker").sector
    expanded = []
    for _, r in N.iterrows():
        if str(r.ticker).startswith("*"):
            sec = r.ticker[1:]
            for t in tickers:
                if sec == "ALL" or sec_of.get(t) == sec:
                    expanded.append({**r, "ticker": t})
        else:
            expanded.append(dict(r))
    E = pd.DataFrame(expanded)
    E["rank"] = E.severity.map(sev_rank)
    F = E.sort_values("rank", ascending=False).groupby("ticker").agg(flag=("severity", "first"),
                                                                     note=("title", lambda s: " | ".join(s.astype(str).head(3))))
    keep = pd.read_csv(os.path.join(ROOT, "news_flags.csv")) if os.path.exists(os.path.join(ROOT, "news_flags.csv")) else pd.DataFrame(columns=["ticker", "flag", "note"])
    keep = keep[keep.note.str.contains("ETF|duplicate", na=False)]  # permanent exclusions
    out = pd.concat([keep, F.reset_index()]).drop_duplicates("ticker")
    out.to_csv(os.path.join(ROOT, "news_flags.csv"), index=False)
    print(out.flag.value_counts().to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
