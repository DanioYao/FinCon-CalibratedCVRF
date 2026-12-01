"""CVRF belief update: the risk-control LLM (M_r) compares two episodes and rewrites at most m rules."""
import numpy as np

from .agent import LABEL, numbered
from .metrics import cumulative_return, sharpe
from .step_size import step_size


def episode_summary(ep):
    a = ep["actions"]
    return (f"total return {cumulative_return(ep['pnl']):+.1f}%, Sharpe {sharpe(ep['pnl']):.2f}, "
            f"BUY {int((a == 1).sum())} / SELL {int((a == -1).sum())} / HOLD {int((a == 0).sum())} decisions")


def trade_evidence(better, worse, f, anonymize=False, k=25):
    """Days where the two episodes acted differently, largest PnL gap first."""
    diff = np.where(better["actions"] != worse["actions"])[0]
    diff = sorted(diff, key=lambda i: -abs(better["pnl"][i] - worse["pnl"][i]))[:k]
    lines = []
    for i in sorted(diff):
        d = better["dates"][i]
        day = f"day {i + 1}" if anonymize else str(d.date())
        lines.append(f"{day}: 5d {f.loc[d, 'ret5'] * 100:+.1f}%, 20d {f.loc[d, 'ret20'] * 100:+.1f}%, "
                     f"vol {f.loc[d, 'vol20'] * 100:.0f}% | better: {LABEL[better['actions'][i]]} "
                     f"({better['pnl'][i] * 100:+.2f}%), worse: {LABEL[worse['actions'][i]]} "
                     f"({worse['pnl'][i] * 100:+.2f}%) | better's reason: {better['reasons'][i]}")
    return "\n".join(lines) or "The two episodes made the same decisions every day."


def portfolio_evidence(better, worse, features, portfolio, anonymize=False, k=25):
    """Portfolio version: days where the per-stock decisions differed, largest PnL gap first."""
    diff = np.where((better["actions"] != worse["actions"]).any(1))[0]
    diff = sorted(diff, key=lambda i: -abs(better["pnl"][i] - worse["pnl"][i]))[:k]
    lines = []
    for i in sorted(diff):
        d = better["dates"][i]
        day = f"day {i + 1}" if anonymize else str(d.date())
        sig = ", ".join(f"{s} 5d {features[s].loc[d, 'ret5'] * 100:+.1f}%" for s in portfolio)
        b = "/".join(LABEL[x] for x in better["actions"][i])
        w = "/".join(LABEL[x] for x in worse["actions"][i])
        lines.append(f"{day}: {sig} | better: {b} ({better['pnl'][i] * 100:+.2f}%), worse: {w} "
                     f"({worse['pnl'][i] * 100:+.2f}%) | better's reason: {better['reasons'][i]}")
    head = f"(actions are listed in the order {'/'.join(portfolio)})\n"
    return head + ("\n".join(lines) or "The two episodes made the same decisions every day.")


def update_beliefs(trader, ep_a, ep_b, rule, tag):
    """Returns the new beliefs (starting from the better episode's) and a log entry."""
    cfg = trader.cfg
    m, info = step_size(rule, ep_a, ep_b, cfg.n_rules)
    better, worse = (ep_a, ep_b) if ep_a["score"] >= ep_b["score"] else (ep_b, ep_a)
    base = list(better["beliefs"])
    info.update({"rule": rule, "allowed": m, "changed": 0, "analysis": ""})
    if m == 0:
        return base, info
    if better["ticker"] == cfg.port_name:
        evidence = portfolio_evidence(better, worse, trader.data.features, cfg.portfolio, cfg.anonymize)
    else:
        evidence = trade_evidence(better, worse, trader.data.features[better["ticker"]], cfg.anonymize)
    messages = [
        {"role": "system", "content":
            "You are the risk-control component of a trading firm. You compare two training runs of "
            "the same trading agent over the same days, explain why the better run earned more, and "
            "revise the agent's investment beliefs accordingly."},
        {"role": "user", "content":
            f"Better run: {episode_summary(better)}\nWorse run: {episode_summary(worse)}\n\n"
            f"Days where the runs acted differently:\n{evidence}\n\n"
            f"Current investment beliefs (from the better run):\n{numbered(base)}\n\n"
            f"Explain the reason for the better performance, organized by concept (momentum, trend, "
            f"volatility, risk). Then rewrite AT MOST {m} of the {cfg.n_rules} rules to capture the lesson. "
            f"Keep each rule to one sentence.\n"
            'Respond in JSON: {"analysis": "<reasoning>", '
            '"changes": [{"index": <1-8>, "new_rule": "<rule>"}]}'},
    ]
    out = trader.llm.json(messages, cfg.update_temperature, tag)
    seen = set()
    for c in out.get("changes", []):
        try:
            i = int(c["index"]) - 1
        except Exception:
            continue
        if 0 <= i < cfg.n_rules and i not in seen and len(seen) < m and str(c.get("new_rule", "")).strip():
            base[i] = str(c["new_rule"]).strip()
            seen.add(i)
    info.update({"changed": len(seen), "analysis": str(out.get("analysis", ""))})
    return base, info
