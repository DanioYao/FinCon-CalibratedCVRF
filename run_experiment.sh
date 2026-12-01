#!/usr/bin/env bash
# Full pipeline on Mac/Linux/Colab. Extra arguments go to prepare_data.py, e.g.
#   bash run_experiment.sh --tickers GOOG --no-portfolio      # quick check
#   bash run_experiment.sh                                    # final run (8 stocks + Portfolio 1)
#   bash run_experiment.sh --mock                             # no API calls
set -euo pipefail
OUT=outputs
python prepare_data.py --out "$OUT" "$@"
python train.py --out "$OUT"
python evaluate.py --out "$OUT"
python summarize.py --out "$OUT"
echo "Done. See $OUT/results.md"
