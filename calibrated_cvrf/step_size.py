"""Step-size rules: how many of the belief rules one CVRF update may rewrite.

All rules see the same two episodes (same days, same agent). They differ only in how many rules
the risk-control LLM is allowed to change:

  none           0 (beliefs never change; FinCon "w/o belief updates")
  fixedK         always K (a hand-picked constant step size)
  overlap        N * (1 - overlap of the two episodes' decisions)   (FinCon, Algorithm 1 / Table 1)
  calibrated     N * max(0, 1 - 1/z^2)                              (ours, James-Stein shrinkage)
  naive          N * (2*Phi(|z|) - 1)                               (ablation: same z, no shrinkage)

z is the paired t-statistic of the daily PnL differences between the better and the worse episode.
"""
import numpy as np
from scipy.stats import norm


def evidence(ep_a, ep_b):
    """Pick the better episode by total PnL and measure how consistent its advantage was."""
    better, worse = (ep_a, ep_b) if ep_a["score"] >= ep_b["score"] else (ep_b, ep_a)
    overlap = float(np.mean(np.asarray(ep_a["actions"]) == np.asarray(ep_b["actions"])))
    d = np.asarray(better["pnl"]) - np.asarray(worse["pnl"])
    sd = d.std(ddof=1)
    z = float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else 0.0
    return better, worse, overlap, z


def shrinkage(z):
    """Positive-part James-Stein factor: share of the observed advantage that is expected to be real.
    With a normal prior on the true advantage and its variance estimated from the data (empirical
    Bayes), the posterior mean is the observed advantage times max(0, 1 - 1/z^2)."""
    return max(0.0, 1.0 - 1.0 / z ** 2) if z != 0 else 0.0


def step_size(rule, ep_a, ep_b, n_rules=8):
    better, _, ov, z = evidence(ep_a, ep_b)
    if rule == "none":
        m = 0
    elif rule.startswith("fixed"):
        m = int(rule[5:])
    elif rule == "overlap":
        m = int(round(n_rules * (1 - ov)))
    elif rule == "calibrated":
        m = int(round(n_rules * shrinkage(z)))
    elif rule == "naive":
        m = int(round(n_rules * (2 * norm.cdf(abs(z)) - 1)))
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return max(0, min(n_rules, m)), {"overlap": ov, "z": z, "better": better["tag"]}
