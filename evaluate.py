"""Step 3: freeze each rule's learned beliefs and run the unseen test period (FinCon Algorithm 2)."""
import argparse
import time

from calibrated_cvrf.experiment import test_all
from calibrated_cvrf.io import dump, load, setup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    cfg, data, llm, trader = setup(a.out)
    trained = load(cfg, "trained.pkl")
    t0 = time.time()
    tests = test_all(trader, trained)
    llm.save()
    dump({"tests": tests, "model_versions": sorted(llm.model_versions), "calls": llm.calls}, cfg, "tests.pkl")
    print(f"Testing done in {(time.time() - t0) / 60:.1f} min · API calls {llm.calls['api']}, "
          f"cached {llm.calls['cached']}")


if __name__ == "__main__":
    main()
