"""Experiment configuration. Defaults follow FinCon (Yu et al., NeurIPS 2024) except the model."""
import json
import os
from dataclasses import asdict, dataclass, field

DEFAULT_RULES = ["none", "fixed1", "fixed3", "fixed6", "overlap", "naive", "calibrated"]
ALL_RULES = list(DEFAULT_RULES)
CORE_TICKERS = ["TSLA", "GOOG", "NIO"]                         # mixed, rising, falling in the test period
EXTRA_TICKERS = ["AMZN", "MSFT", "AAPL", "NFLX", "COIN"]        # the rest of FinCon's single-stock set
ALL_TICKERS = CORE_TICKERS + EXTRA_TICKERS


@dataclass
class Config:
    # Single-stock task: all eight of FinCon's stocks
    tickers: list = field(default_factory=lambda: list(ALL_TICKERS))
    # FinCon's periods (§4.1)
    train_start: str = "2022-01-03"
    train_end: str = "2022-10-04"
    test_start: str = "2022-10-05"
    test_end: str = "2023-06-10"
    # FinCon used gpt-4-turbo; gpt-4o-mini is the default here for cost
    model: str = "gpt-4o-mini"
    trade_temperature: float = 0.3     # FinCon's temperature for trading decisions
    update_temperature: float = 0.0    # FinCon generates beliefs at temperature 0
    n_episodes: int = 4                # FinCon trains for 4 episodes (3 belief updates)
    n_rules: int = 8                   # beliefs are kept as 8 numbered rules
    rules: list = field(default_factory=lambda: list(DEFAULT_RULES))
    test_runs: int = 3                 # median run reported (FinCon reports the median of several runs)
    cvar_alpha: float = 0.01           # FinCon uses the worst 1% of daily PnL
    anonymize: bool = False            # hide tickers and dates from the LLM (look-ahead check)
    mock: bool = False                 # synthetic prices + random LLM, no API calls
    max_workers: int = 12
    # Portfolio task: FinCon's Portfolio 1 (§4.2.2)
    run_portfolio: bool = True
    portfolio: list = field(default_factory=lambda: ["TSLA", "MSFT", "PFE"])
    port_name: str = "PORT1"
    mv_lookback: int = 120             # trading days used for mean/covariance estimates
    mean_shrink: float = 0.5           # shrink each mean return halfway to the cross-stock average
    out_dir: str = "outputs"
    seed: int = 42

    @property
    def units(self):
        return list(self.tickers) + ([self.port_name] if self.run_portfolio else [])

    @property
    def cache_path(self):
        return os.path.join(self.out_dir, "llm_cache.json")

    def save(self):
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "config.json"), "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, out_dir):
        path = os.path.join(out_dir, "config.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run prepare_data.py first.")
        with open(path) as f:
            return cls(**json.load(f))
