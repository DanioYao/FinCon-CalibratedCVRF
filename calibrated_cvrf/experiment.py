"""FinCon's over-episode loop (Algorithm 1) for every unit and step-size rule, then frozen testing."""
from concurrent.futures import ThreadPoolExecutor

from .agent import INITIAL_BELIEFS
from .update import update_beliefs


def train_chain(trader, unit, rule, ep1, ep2):
    """Episodes 1-2 are shared (initial beliefs). Then: update, run episode 3, update, run episode 4,
    final update -> 3 belief updates in total, as in FinCon Fig. 8."""
    cfg, dates = trader.cfg, trader.data.train_dates[unit]
    hist, log = [ep1, ep2], []
    for k in range(3, cfg.n_episodes + 1):
        beliefs, info = update_beliefs(trader, hist[-2], hist[-1], rule, f"upd|{rule}|{unit}|{k}")
        info["after_episode"] = k - 1
        log.append(info)
        hist.append(trader.run_unit(unit, dates, beliefs, f"train|{rule}|ep{k}"))
    final, info = update_beliefs(trader, hist[-2], hist[-1], rule, f"upd|{rule}|{unit}|final")
    info["after_episode"] = cfg.n_episodes
    log.append(info)
    return {"unit": unit, "rule": rule, "episodes": hist, "final_beliefs": final, "log": log}


def train_all(trader):
    cfg = trader.cfg
    with ThreadPoolExecutor(cfg.max_workers) as ex:
        futs = {(u, k): ex.submit(trader.run_unit, u, trader.data.train_dates[u], INITIAL_BELIEFS,
                                  f"train|shared|ep{k}") for u in cfg.units for k in (1, 2)}
        shared = {key: f.result() for key, f in futs.items()}
    trained = {}
    with ThreadPoolExecutor(cfg.max_workers) as ex:
        futs = {(u, r): ex.submit(train_chain, trader, u, r, shared[(u, 1)], shared[(u, 2)])
                for u in cfg.units for r in cfg.rules if r != "none"}
        for key, f in futs.items():
            trained[key] = f.result()
    for u in cfg.units:
        if "none" in cfg.rules:
            trained[(u, "none")] = {"unit": u, "rule": "none", "final_beliefs": list(INITIAL_BELIEFS),
                                    "episodes": [shared[(u, 1)], shared[(u, 2)]], "log": []}
    return trained


def test_all(trader, trained):
    """Freeze each rule's final beliefs and run the unseen test period (FinCon Algorithm 2)."""
    cfg = trader.cfg

    def one(u, r, k):
        return trader.run_unit(u, trader.data.test_dates[u], trained[(u, r)]["final_beliefs"],
                               f"test|{r}|run{k}")

    with ThreadPoolExecutor(cfg.max_workers) as ex:
        futs = {(u, r, k): ex.submit(one, u, r, k)
                for u in cfg.units for r in cfg.rules for k in range(cfg.test_runs)}
        return {key: f.result() for key, f in futs.items()}
