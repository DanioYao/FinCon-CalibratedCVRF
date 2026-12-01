"""Step 2: run FinCon's over-episode CVRF training for every unit and step-size rule.

Writes outputs/trained.pkl, outputs/updates.csv (one row per belief update) and
outputs/train_scores.csv (cumulative return of every training episode).
"""
import argparse
import os
import time

import pandas as pd

from calibrated_cvrf.experiment import train_all
from calibrated_cvrf.io import dump, setup
from calibrated_cvrf.metrics import cumulative_return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    cfg, data, llm, trader = setup(a.out)
    t0 = time.time()
    trained = train_all(trader)
    llm.save()
    dump(trained, cfg, "trained.pkl")

    upd = pd.DataFrame([{"unit": u, "rule": r, "after_episode": i["after_episode"], "overlap": i["overlap"],
                         "z": i["z"], "rules_allowed": i["allowed"], "rules_changed": i["changed"],
                         "analysis": i["analysis"]}
                        for (u, r), tr in trained.items() for i in tr["log"]])
    upd.to_csv(os.path.join(cfg.out_dir, "updates.csv"), index=False)
    scores = pd.DataFrame([{"unit": u, "rule": r, "episode": k + 1, "CR %": cumulative_return(ep["pnl"])}
                           for (u, r), tr in trained.items() for k, ep in enumerate(tr["episodes"])])
    scores.to_csv(os.path.join(cfg.out_dir, "train_scores.csv"), index=False)

    if len(upd):
        print(upd.pivot_table(index=["unit", "after_episode"], columns="rule", values="rules_changed").round(1))
    print(f"Training done in {(time.time() - t0) / 60:.1f} min · API calls {llm.calls['api']}, "
          f"cached {llm.calls['cached']}")


if __name__ == "__main__":
    main()
