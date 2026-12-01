# 1-Week US Stock Planner: model, backtest, and live runner

**Not financial advice.** This is a research tool. The backtest below shows a small, fragile edge. It is not a way to find stocks that are "highly likely to pop."

## What it does

1. **Factor model** (`features.py`, `model.py`): 64 inputs per stock per week.
   - Momentum: 1d, 5d, 10d, 21d, 63d, 126d, 12-1 month, year-to-date
   - Reversal: z-scored 5d return, distance from the 20/50/200-day moving averages, RSI, Bollinger %b
   - Risk: volatility, ATR, beta, idiosyncratic volatility, skew, largest up/down day, downside volatility
   - Flow: volume surges, dollar volume, OBV, share of volume on up days
   - Event proxies: last news gap, days since the shock, drift since the shock, overnight gap
   - 52-week high/low proximity
   - Sector: sector returns, stock vs. sector, sector breadth
   - Market regime: market trend, volatility, breadth, drawdown
   - Calendar
   - Sector one-hot encoding, so the model learns sector-specific behaviour
   - Target: return from tomorrow's open to the close 5 days later, relative to the universe average. Factor weights are learned by LightGBM (70%) plus Ridge regression (30%).
2. **General news-reaction model** (`event_study.py`): every news shock since 2008 (7,523 events: overnight gap above 3σ on more than 2.5x normal volume). It measures whether investors keep pushing the stock (under-reaction) or reverse (over-reaction) over the next week, by direction, size, sector, regime, pre-news trend and intraday follow-through.
3. **Live news scanner** (`news_scanner.py`):
   - Sources: Google News, SEC 8-K filings, Federal Register rules, FDA and Fed press releases, and the earnings calendar.
   - Each item is classified into an event type: export controls, tariffs, antitrust, drug pricing, FDA, guidance, M&A, fraud/halts, litigation and more.
   - The type and direction become *block* or *caution* flags.
4. **Scoring** (`score_today.py`): rank by model score, keep the calmer half of the universe, apply news flags, and take the top 10.

## Data

- **Source:** split/dividend-adjusted daily prices, 2007 to Nov 27 2026, for 720 US stocks above $3B market cap. They come from the public GitHub datasets `eshaanmattoo/us_stocks` and `YanlongLai/us-stocks-daily-report`.
- **Coverage gaps:** many NYSE large caps are missing, including JPM, XOM, LLY and PLTR. Add them with `python fetch_prices.py JPM XOM LLY`.
- **Survivorship bias:** the universe is *today's* listed companies. That inflates historical results somewhat.

## Walk-forward backtest (out-of-sample, 2013 to Nov 2026, 699 weeks, models re-fit each year on past data only)

| Strategy (weekly rebalance, 10bp cost) | Ann. return | Sharpe | Weeks beating market | Single pick beats market |
|---|---|---|---|---|
| Equal-weight universe (benchmark) | 16.6% | 0.92 | n/a | n/a |
| Model top 10, whole universe | 13.1% | 0.58 | 51.9% | 49.6% |
| Model top decile (~52 stocks) | 16.3% | 0.75 | 54.8% | 49.9% |
| **Model top 10 among lower-volatility half** | **22.8%** | **1.16** | **55.8%** | **51.4%** |

- The ranking signal is real but small: weekly rank correlation (IC) = 0.017, t-stat 3.2.
- The low-volatility top-10 beat its benchmark in 13 of 14 years, with an average excess of +0.20%/week (t = 3.5). This variant was chosen after comparing ~5 variants, so expect less in live trading.
- **Signal decay is the key finding.** Weekly excess return by entry day:

  | Entry | Excess per week | t-stat |
  |---|---|---|
  | Next open | +0.20% | 3.4 |
  | 2 days later | +0.14% | 2.4 |
  | 3 days later | +0.03% | 0.4 |
  | 4 days later | 0.00% | 0.0 |

  **Run it the evening before you trade.**

### What drives it

- The strongest single factor is **short-term reversal**: last week's losers vs. their sector tend to bounce (IC -0.015, t = -4.1). Close to the 20-day average, RSI, Bollinger %b and the overnight gap all point the same way.
- LightGBM leans on market-regime inputs (market 5d/21d return, breadth, volatility, drawdown) and sector momentum. The *same* factor works differently depending on the regime.
- Of all sectors, the model ranks Utilities, Consumer Staples, Real Estate and Health Care stocks best. It ranks Consumer Discretionary and Industrials worst.

### News reaction (event study, entry at the next open, 1-week hold)

- Average follow-through after good or bad news is about zero (t < 1.1). By the time you can act, the news is priced in.
- Weak pockets (n = 50–1,100, |t| ≈ 1.8–2.5; not reliable alone):
  - Very large positive gaps (>20%) keep drifting up (+1.4%/wk).
  - Health-care positive news continues (+0.7%).
  - Industrials and Real Estate positive gaps fade (−0.5%, −1.5%).
  - Consumer Staples negative gaps rebound (+1.8%).
- The full news-reaction model's best quintile earned +0.44%/wk (t = 1.6), which is **not significant**. News is therefore used to *filter out* risk, not to pick.
- So "new China chip curbs → sell NVDA": the drop shows up in the overnight gap. Afterwards, the historical next-week drift is not reliably negative.

## Run it

```
pip install yfinance lightgbm pandas pyarrow scikit-learn scipy feedparser
python run_daily.py              # after 4pm ET: fresh prices -> score -> news scan -> picks in output/picks.csv
python run_daily.py --retrain    # re-fit weights and redo the backtest (weekly is enough)
```

Edit the `User-Agent` email in `news_scanner.py` (SEC requires one). The yfinance and RSS fetchers were written against those services' documented formats, but they could not be live-tested in the build environment. Check the first run's output.

## Files

- `output/backtest_summary.csv`, `by_year.csv`, `sector_ic.csv`, `factor_ic.csv`, `factor_weights.csv`: results
- `output/event_tables.txt`, `event_model_quintiles.csv`: news-reaction study
- `output/scores_all.csv`, `picks.csv`: latest scoring (as of Nov 27 2026 data)
