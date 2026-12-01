"""One-command daily run (after the 4pm ET close, on your own machine):

    pip install yfinance lightgbm pandas pyarrow scikit-learn scipy feedparser
    python run_daily.py            # fresh prices -> features -> score -> news scan -> rescore -> picks
    python run_daily.py --retrain  # also re-fit the models and re-run the walk-forward backtest (~10 min)

IMPORTANT: the backtest shows the edge decays within ~2 trading days. Use picks only for the next open.
"""
import subprocess, sys

def run(*a):
    print("\n>>", " ".join(a)); subprocess.run([sys.executable, *a], check=True)

run("fetch_prices.py")
run("build_dataset.py")
if "--retrain" in sys.argv:
    run("model.py")
    run("event_study.py")
run("score_today.py")      # first pass -> candidate list
run("news_scanner.py", "60")
run("score_today.py")      # second pass with news flags applied
