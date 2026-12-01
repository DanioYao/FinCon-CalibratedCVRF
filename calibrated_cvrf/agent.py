"""The trading agent: a price-data analyst report feeds one manager LLM call per day.

Single stock: the manager answers BUY / SELL / HOLD. Portfolio: it answers one direction per stock,
and FinCon's Eq. 1 mean-variance optimization (sign-constrained) sets the weights. Both use FinCon's
daily PnL (Eq. 5) and its within-episode CVaR alert (Algorithm 1).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import cvar

LABEL = {1: "BUY", -1: "SELL", 0: "HOLD"}

INITIAL_BELIEFS = [
    "Use short-term momentum (1- and 5-day returns) to judge the next day's direction.",
    "Use the medium-term trend (20-day return and price versus its 20-day average) to confirm direction.",
    "When volatility is high, take a position only if momentum and trend agree; otherwise HOLD.",
    "After a risk alert, be more conservative and reduce exposure.",
    "Avoid flipping between BUY and SELL day to day without a clear change in signals.",
    "SELL (short) when the downtrend is clear; profits are possible when prices fall.",
    "Learn from recent results: if recent trades lost money, question the current approach.",
    "When signals conflict, HOLD.",
]


def analyst_report(f, d):
    r = f.loc[d]
    pct = lambda x: f"{x * 100:+.2f}%"
    return (f"- 1-day return: {pct(r.ret1)}\n- 5-day return: {pct(r.ret5)}\n"
            f"- 20-day return: {pct(r.ret20)}\n- 20-day annualized volatility: {r.vol20 * 100:.1f}%\n"
            f"- Price versus 20-day average: {pct(r.dist_ma20)}")


def numbered(beliefs):
    return "\n".join(f"{i + 1}. {b}" for i, b in enumerate(beliefs))


class Trader:
    def __init__(self, cfg, data, llm):
        self.cfg, self.data, self.llm = cfg, data, llm

    # ---------- single stock ----------
    def decide(self, ticker, d, beliefs, recent_pnl, alert, tag):
        cfg = self.cfg
        name = "the stock" if cfg.anonymize else ticker
        date = "" if cfg.anonymize else f"Date: {d.date()}\n"
        recent = ", ".join(f"{x * 100:+.2f}%" for x in recent_pnl[-5:]) or "none yet"
        alert_txt = ("\nRISK ALERT: your tail risk (CVaR) worsened or you lost money yesterday. "
                     "Take a risk-averse stance today.\n") if alert else ""
        messages = [
            {"role": "system", "content":
                "You are the portfolio manager of a trading firm. Each day you decide the position in one "
                "stock for the next trading day: BUY (long), SELL (short), or HOLD (no position). "
                "Follow your investment beliefs."},
            {"role": "user", "content":
                f"Stock: {name}\n{date}\nYour investment beliefs:\n{numbered(beliefs)}\n\n"
                f"Data analyst report:\n{analyst_report(self.data.features[ticker], d)}\n\n"
                f"Your daily PnL over the last 5 days: {recent}\n{alert_txt}\n"
                'Respond in JSON: {"action": "BUY" | "SELL" | "HOLD", "reason": "<one sentence>"}'},
        ]
        out = self.llm.json(messages, cfg.trade_temperature, tag)
        a = str(out.get("action", "HOLD")).upper()
        return {"BUY": 1, "SELL": -1}.get(a, 0), str(out.get("reason", ""))

    def run_stock_episode(self, ticker, dates, beliefs, tag):
        f = self.data.features[ticker]
        actions, pnls, reasons, rhos = [], [], [], []
        alert = False
        for d in dates:
            a, why = self.decide(ticker, d, beliefs, pnls, alert, f"{tag}|{ticker}|{d.date()}")
            r = a * f.loc[d, "next_logret"]
            actions.append(a); pnls.append(r); reasons.append(why)
            rho = cvar(pnls, self.cfg.cvar_alpha); rhos.append(rho)
            alert = (len(rhos) > 1 and rho < rhos[-2]) or r < 0      # FinCon Algorithm 1
        pnls = np.array(pnls)
        return {"ticker": ticker, "tag": tag, "dates": dates, "actions": np.array(actions),
                "pnl": pnls, "reasons": reasons, "beliefs": list(beliefs), "score": float(pnls.sum())}

    # ---------- portfolio (FinCon §2.1, Eq. 1) ----------
    def mv_estimates(self, d):
        """Shrinkage estimates of daily mean returns and covariance, from past data only."""
        cfg = self.cfg
        R = pd.DataFrame({s: np.log(self.data.features[s]["close"]).diff() for s in cfg.portfolio})
        R = R.loc[:d].dropna().iloc[-cfg.mv_lookback:].values
        mu = R.mean(0)
        mu = (1 - cfg.mean_shrink) * mu + cfg.mean_shrink * mu.mean()
        try:
            from sklearn.covariance import LedoitWolf
            sigma = LedoitWolf().fit(R).covariance_
        except Exception:                                   # fallback: shrink halfway to the diagonal
            S = np.cov(R.T)
            sigma = 0.5 * S + 0.5 * np.diag(np.diag(S))
        return mu, sigma

    def mv_weights(self, actions, d):
        """max_w <w,mu> - <w,Sigma w>  s.t. w_n in [0,1] if BUY, [-1,0] if SELL, 0 if HOLD (Eq. 1).
        FinCon says the result is 'linearly scaled' into positions without details; we scale to a
        gross exposure of 100% of capital (sum of |w| = 1). A BUY/SELL whose estimated mean return
        points the other way gets weight 0: the LLM sets the allowed direction, the optimizer can
        still decline the position."""
        a = np.asarray(actions)
        if not a.any():
            return np.zeros(len(a))
        mu, sigma = self.mv_estimates(d)
        bounds = [(0, 1) if x == 1 else (-1, 0) if x == -1 else (0, 0) for x in a]
        w = minimize(lambda w: -(w @ mu - w @ sigma @ w), x0=0.1 * a,
                     jac=lambda w: -(mu - 2 * sigma @ w), bounds=bounds, method="L-BFGS-B").x
        w[np.abs(w) < 1e-6] = 0.0
        gross = np.abs(w).sum()
        return w / gross if gross > 0 else w

    def decide_portfolio(self, d, beliefs, recent_pnl, alert, tag):
        cfg = self.cfg
        names = cfg.portfolio if not cfg.anonymize else [f"Stock {chr(65 + i)}" for i in range(len(cfg.portfolio))]
        date = "" if cfg.anonymize else f"Date: {d.date()}\n"
        reports = "\n\n".join(f"{n}:\n{analyst_report(self.data.features[s], d)}"
                              for n, s in zip(names, cfg.portfolio))
        recent = ", ".join(f"{x * 100:+.2f}%" for x in recent_pnl[-5:]) or "none yet"
        alert_txt = ("\nRISK ALERT: your portfolio's tail risk (CVaR) worsened or it lost money yesterday. "
                     "Take a risk-averse stance today.\n") if alert else ""
        example = ", ".join(f'"{n}": "BUY" | "SELL" | "HOLD"' for n in names)
        messages = [
            {"role": "system", "content":
                "You are the portfolio manager of a trading firm managing a portfolio of several stocks. Each day "
                "you decide, for every stock, its position for the next trading day: BUY (long), SELL (short), or "
                "HOLD (no position). An optimizer then sizes the positions. Follow your investment beliefs."},
            {"role": "user", "content":
                f"Portfolio: {', '.join(names)}\n{date}\nYour investment beliefs:\n{numbered(beliefs)}\n\n"
                f"Data analyst reports:\n{reports}\n\n"
                f"Your portfolio's daily PnL over the last 5 days: {recent}\n{alert_txt}\n"
                f'Respond in JSON: {{"actions": {{{example}}}, "reason": "<one sentence>"}}'},
        ]
        out = self.llm.json(messages, cfg.trade_temperature, tag)
        acts = out.get("actions", {}) if isinstance(out.get("actions"), dict) else {}
        a = [{"BUY": 1, "SELL": -1}.get(str(acts.get(n, "HOLD")).upper(), 0) for n in names]
        return a, str(out.get("reason", ""))

    def run_portfolio_episode(self, dates, beliefs, tag):
        cfg = self.cfg
        actions, weights, pnls, reasons, rhos = [], [], [], [], []
        alert = False
        for d in dates:
            a, why = self.decide_portfolio(d, beliefs, pnls, alert, f"{tag}|{cfg.port_name}|{d.date()}")
            w = self.mv_weights(a, d)
            r = float(sum(wi * self.data.features[s].loc[d, "next_logret"] for wi, s in zip(w, cfg.portfolio)))
            actions.append(a); weights.append(w); pnls.append(r); reasons.append(why)
            rho = cvar(pnls, cfg.cvar_alpha); rhos.append(rho)
            alert = (len(rhos) > 1 and rho < rhos[-2]) or r < 0
        pnls = np.array(pnls)
        return {"ticker": cfg.port_name, "tag": tag, "dates": dates, "actions": np.array(actions),
                "weights": np.array(weights), "pnl": pnls, "reasons": reasons, "beliefs": list(beliefs),
                "score": float(pnls.sum())}

    def run_unit(self, unit, dates, beliefs, tag):
        """One episode (a full day-by-day pass) for a stock or for the portfolio."""
        if unit == self.cfg.port_name:
            return self.run_portfolio_episode(dates, beliefs, tag)
        return self.run_stock_episode(unit, dates, beliefs, tag)
