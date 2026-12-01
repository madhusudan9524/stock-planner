"""Format tonight's picks as markdown for a GitHub issue comment (GitHub then emails the repo owner)."""
import os
import pandas as pd
d = pd.read_csv("output/daily4.csv")
date = open("output/data_date.txt").read().split("\n")[0]
nxt = pd.bdate_range(pd.Timestamp(date) + pd.Timedelta(days=1), periods=6)
lines = (["> **TEST (manual run during market hours): prices are mid-session, not a full close. Do not trade on this list.**", ""]
         if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" else []) + [f"## Stock picks for {nxt[0]:%A, %b %d %Y} (from closing prices of {date})", "",
         "| Type | Ticker | Company | Industry | Amount |", "|---|---|---|---|---|"]
for _, r in d.iterrows():
    lines.append(f"| {r.bucket.title()} | **{r.ticker}** | {r['name']} | {r.industry if isinstance(r.industry, str) else r.sector} | $25 |")
lines += ["", "**Why these picks**"]
for _, r in d.iterrows():
    lines.append(f"- **{r.ticker}**: {r.reason}")
lines += ["", "The model mainly bets that stocks that fell more than their sector recently rebound over the next week, adjusted for sector and market conditions.",
          f"**Plan:** buy at the {nxt[0]:%b %d} open, sell at the {nxt[4]:%b %d} close. Pause if the account falls ~30%.",
          "_Not yet checked for earnings dates or breaking news - the 8am Claude email does that check._",
          "", "_Research model output, not financial advice. Historically a single pick beats the market only about half the time._"]
open("output/picks_comment.md", "w").write("\n".join(lines))
print("\n".join(lines))
