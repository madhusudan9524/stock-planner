#!/usr/bin/env bash
# Cloud daily run: fetch public price data from GitHub, build features, score with the fitted models.
# Usage: bash cloud_daily.sh   (run from the planner folder; needs git, python3, ~1 GB disk)
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
W="${WORK:-$HOME/planner_data}"
mkdir -p "$W" "$P/data" "$P/output"
pip install -q --break-system-packages lightgbm pyarrow pandas scikit-learn scipy >/dev/null 2>&1 || pip install -q lightgbm pyarrow pandas scikit-learn scipy
cd "$W"
if [ ! -d us_stocks/.git ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/eshaanmattoo/us_stocks us_stocks
fi
git -C us_stocks sparse-checkout set --no-cone --stdin < "$P/universe_paths.txt"
git -C us_stocks fetch -q --depth 1 origin HEAD && git -C us_stocks checkout -q FETCH_HEAD
if [ ! -d supp/.git ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/YanlongLai/us-stocks-daily-report supp
fi
git -C supp sparse-checkout set --no-cone 'dashboard/history/*'
git -C supp fetch -q --depth 1 origin HEAD && git -C supp checkout -q FETCH_HEAD
cd "$P"
python3 data_loader.py "$W/us_stocks" "$W/supp" "$(date -u -d 'yesterday' +%F)"
python3 build_dataset.py
python3 score_today.py 2>&1 | grep -v Warning
python3 - <<'PY'
import pandas as pd
p=pd.read_parquet("data/panel.parquet"); last=p.date.max()
bd=len(pd.bdate_range(last, pd.Timestamp.today().normalize()))-1
print(f"\nPRICE DATA AS OF {last.date()} ({bd} business days old)")
PY
