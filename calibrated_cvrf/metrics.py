"""Risk measure (FinCon App. A.10), FinCon's performance metrics, and block bootstrap."""
import math

import numpy as np


def cvar(pnls, alpha=0.01):
    """Average of the worst alpha share of daily PnLs (at least one day)."""
    x = np.sort(np.asarray(pnls))
    k = max(1, int(math.ceil(alpha * len(x))))
    return float(x[:k].mean())


def cumulative_return(p):
    """FinCon Eq. 5: sum of daily log returns times the action, in %."""
    return float(np.sum(p) * 100)


def sharpe(p):
    """Annualized Sharpe ratio, risk-free rate 0."""
    p = np.asarray(p)
    sd = p.std(ddof=1)
    return float(p.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


def max_drawdown(p):
    """Largest peak-to-trough drop of the value of $1, in %."""
    v = np.exp(np.cumsum(p))
    peak = np.maximum.accumulate(v)
    return float(((peak - v) / peak).max() * 100)


def block_bootstrap_idx(n, block=5, reps=2000, seed=42):
    """Moving-block bootstrap indices: daily returns are serially correlated."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    return (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
