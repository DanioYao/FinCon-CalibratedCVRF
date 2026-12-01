"""Prices from Yahoo Finance (FinCon's price source) and the data analyst's features."""
import hashlib
import json
import os

import numpy as np
import pandas as pd

DOWNLOAD_START, DOWNLOAD_END = "2021-09-01", "2023-06-14"   # extra history for 20-day features


def load_prices(ticker, mock=False):
    if mock:
        idx = pd.bdate_range(DOWNLOAD_START, DOWNLOAD_END)
        rng = np.random.default_rng(int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 2**32)
        drift = {"TSLA": 0.0, "GOOG": 0.0004, "NIO": -0.002}.get(ticker, 0.0)
        r = rng.normal(drift, 0.03, len(idx))
        return pd.Series(100 * np.exp(np.cumsum(r)), index=idx, name=ticker)
    import yfinance as yf
    df = yf.Ticker(ticker).history(start=DOWNLOAD_START, end=DOWNLOAD_END, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No price data downloaded for {ticker}. Check the internet connection "
                           "and try again (Yahoo Finance sometimes rate-limits).")
    s = df["Close"].copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.rename(ticker)


def make_features(p):
    lr = np.log(p).diff()
    return pd.DataFrame({
        "close": p,
        "ret1": p.pct_change(1),
        "ret5": p.pct_change(5),
        "ret20": p.pct_change(20),
        "vol20": lr.rolling(20).std() * np.sqrt(252),
        "dist_ma20": p / p.rolling(20).mean() - 1,
        "next_logret": np.log(p.shift(-1) / p),   # used ONLY to score the action, never shown
    })


def period_dates(f, start, end):
    m = (f.index >= start) & (f.index <= end) & f["next_logret"].notna() & f["ret20"].notna()
    return list(f.index[m])


class MarketData:
    """Features per symbol plus train/test dates per unit (each stock, and the portfolio)."""

    def __init__(self, cfg, features):
        self.cfg, self.features = cfg, features
        self.train_dates = {t: period_dates(features[t], cfg.train_start, cfg.train_end) for t in cfg.tickers}
        self.test_dates = {t: period_dates(features[t], cfg.test_start, cfg.test_end) for t in cfg.tickers}
        if cfg.run_portfolio:
            for name, start, end in [("train_dates", cfg.train_start, cfg.train_end),
                                     ("test_dates", cfg.test_start, cfg.test_end)]:
                sets = [set(period_dates(features[s], start, end)) for s in cfg.portfolio]
                getattr(self, name)[cfg.port_name] = sorted(set.intersection(*sets))

    @staticmethod
    def symbols(cfg):
        return list(dict.fromkeys(cfg.tickers + (cfg.portfolio if cfg.run_portfolio else [])))

    @classmethod
    def download(cls, cfg):
        return cls(cfg, {t: make_features(load_prices(t, cfg.mock)) for t in cls.symbols(cfg)})

    def save(self):
        d = os.path.join(self.cfg.out_dir, "data")
        os.makedirs(d, exist_ok=True)
        for t, f in self.features.items():
            f.to_csv(os.path.join(d, f"{t}.csv"))
        summary = {u: {"train_days": len(self.train_dates[u]), "test_days": len(self.test_dates[u])}
                   for u in self.cfg.units}
        with open(os.path.join(d, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        return summary

    @classmethod
    def load(cls, cfg):
        d = os.path.join(cfg.out_dir, "data")
        feats = {t: pd.read_csv(os.path.join(d, f"{t}.csv"), index_col=0, parse_dates=True)
                 for t in cls.symbols(cfg)}
        return cls(cfg, feats)

    def benchmark_pnl(self, unit, dates):
        """Buy & hold for a stock; equal-weighted, daily-rebalanced portfolio for the portfolio
        (FinCon's 'Equal-Weighted ETF' baseline)."""
        if unit == self.cfg.port_name:
            return np.mean([self.features[s].loc[dates, "next_logret"].values for s in self.cfg.portfolio], axis=0)
        return self.features[unit].loc[dates, "next_logret"].values
