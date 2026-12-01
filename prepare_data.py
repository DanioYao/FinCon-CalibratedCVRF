"""Step 1: write the experiment configuration and download prices + features.

Example:
    python prepare_data.py                       # all 8 FinCon stocks + Portfolio 1, 3 test runs (final run)
    python prepare_data.py --core                # TSLA, GOOG, NIO + Portfolio 1 only
    python prepare_data.py --tickers GOOG --no-portfolio --test-runs 1     # quick check
"""
import argparse

from calibrated_cvrf.config import ALL_RULES, ALL_TICKERS, CORE_TICKERS, DEFAULT_RULES, Config
from calibrated_cvrf.data import MarketData


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    p.add_argument("--tickers", nargs="+", default=ALL_TICKERS)
    p.add_argument("--core", action="store_true", help="only TSLA, GOOG, NIO (+ Portfolio 1)")
    p.add_argument("--no-portfolio", action="store_true", help="skip FinCon's Portfolio 1 (TSLA, MSFT, PFE)")
    p.add_argument("--model", default="gpt-4o-mini", help="OpenAI model (FinCon used gpt-4-turbo)")
    p.add_argument("--rules", nargs="+", default=DEFAULT_RULES, choices=ALL_RULES)
    p.add_argument("--test-runs", type=int, default=3, help="test runs per rule; the median run is reported")
    p.add_argument("--anonymize", action="store_true", help="hide tickers and dates from the LLM")
    p.add_argument("--mock", action="store_true", help="synthetic prices + random LLM, no API calls")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.core:
        a.tickers = list(CORE_TICKERS)

    cfg = Config(tickers=a.tickers, model=a.model, rules=a.rules, test_runs=a.test_runs,
                 anonymize=a.anonymize, mock=a.mock, max_workers=a.workers,
                 run_portfolio=not a.no_portfolio, out_dir=a.out)
    cfg.save()
    data = MarketData.download(cfg)
    summary = data.save()
    for u, s in summary.items():
        print(f"{u}: {s['train_days']} training days, {s['test_days']} test days")
    print(f"Saved config and data to {cfg.out_dir}/")


if __name__ == "__main__":
    main()
