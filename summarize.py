"""Step 4: tables, statistics, analyses and figures -> outputs/results.md (+ CSVs and PNGs).

Sections
  1. Test results (FinCon's metrics; median run when --test-runs > 1)
  2. Spread across test runs (only when --test-runs > 1)
  3. Per-unit block-bootstrap CIs and paired comparisons with the calibrated rule
  4. Pooled comparison over all units
  5. Replication check against the FinCon paper's numbers
  6. Placebo test: the first update compares two episodes with IDENTICAL beliefs
  7. Noise floor: rules that ended with the initial beliefs trade exactly like "none"
  8. Does each rule's step size follow the evidence? (every belief update)
  9. One-table summary per rule (averaged over units)
 10. Figures, learned beliefs, run info
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibrated_cvrf.agent import INITIAL_BELIEFS
from calibrated_cvrf.config import CORE_TICKERS
from calibrated_cvrf.io import load, setup
from calibrated_cvrf.metrics import block_bootstrap_idx, cumulative_return, max_drawdown, sharpe

# FinCon paper, test period Oct 5, 2022 - Jun 10, 2023: (CR %, SR, MDD %).
# Table 2 (single stocks), Table 3 (Portfolio 1; "buy & hold" = the paper's Equal-Weighted ETF),
# Table 5 (without belief updates).
PAPER = {
    "TSLA": {"buy & hold": (6.425, 0.145, 58.150), "FinCon": (82.871, 1.972, 29.727)},
    "AMZN": {"buy & hold": (2.030, 0.072, 34.241), "FinCon": (24.848, 0.904, 25.889)},
    "NIO": {"buy & hold": (-77.210, -1.449, 63.975), "FinCon": (17.461, 0.335, 40.647),
            "FinCon w/o belief updates": (8.197, 0.156, 55.688)},
    "MSFT": {"buy & hold": (27.856, 1.230, 15.010), "FinCon": (31.625, 1.538, 15.010)},
    "AAPL": {"buy & hold": (22.315, 1.107, 20.659), "FinCon": (27.352, 1.597, 15.266)},
    "GOOG": {"buy & hold": (22.420, 0.891, 21.191), "FinCon": (25.077, 1.052, 17.530),
             "FinCon w/o belief updates": (-11.944, -0.496, 29.309)},
    "NFLX": {"buy & hold": (57.338, 1.794, 20.926), "FinCon": (69.239, 2.370, 20.792)},
    "COIN": {"buy & hold": (-21.756, -0.311, 60.187), "FinCon": (57.045, 0.825, 42.679)},
    "PORT1": {"buy & hold": (9.344, 0.492, 21.223), "FinCon": (113.836, 3.269, 16.163),
              "FinCon w/o belief updates": (28.432, 1.181, 27.535)},
}
PAPER_GOOG_OVERLAP = [46.939, 71.429, 81.633]     # Figure 8
COLORS = {"none": "#999999", "fixed1": "#f4a582", "fixed3": "#d6604d", "fixed6": "#b2182b",
          "overlap": "#7a2e0c", "calibrated": "#2166ac", "naive": "#e3a21a"}


def md_table(df, digits=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    cfg, data, _, _ = setup(a.out, need_llm=False)
    trained = load(cfg, "trained.pkl")
    saved = load(cfg, "tests.pkl")
    tests = saved["tests"]
    out = cfg.out_dir
    units, rules = cfg.units, cfg.rules
    md = [f"# Results\n\nModel `{cfg.model}` (reported versions: {', '.join(saved['model_versions']) or 'n/a'}), "
          f"units {', '.join(units)}, {cfg.test_runs} test run(s) per rule. "
          "CR = sum of daily log returns (FinCon Eq. 5), in %.\n"]

    def median_run(u, r):
        runs = sorted((tests[(u, r, k)] for k in range(cfg.test_runs)), key=lambda e: e["score"])
        return runs[len(runs) // 2]["pnl"]

    # 1. test results
    rows = []
    for u in units:
        bh = data.benchmark_pnl(u, data.test_dates[u])
        rows.append({"unit": u, "method": "equal weight" if u == cfg.port_name else "buy & hold",
                     "CR %": cumulative_return(bh), "SR": sharpe(bh), "MDD %": max_drawdown(bh)})
        for r in rules:
            pnl = median_run(u, r)
            rows.append({"unit": u, "method": r, "CR %": cumulative_return(pnl), "SR": sharpe(pnl),
                         "MDD %": max_drawdown(pnl)})
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(out, "test_results.csv"), index=False)
    md += ["## 1. Test results\n", md_table(results), ""]

    # 2. spread across test runs
    if cfg.test_runs > 1:
        spread = pd.DataFrame([{"unit": u, "rule": r,
                                **dict(zip(["min CR", "median CR", "max CR"],
                                           np.percentile([cumulative_return(tests[(u, r, k)]["pnl"])
                                                          for k in range(cfg.test_runs)], [0, 50, 100])))}
                               for u in units for r in rules])
        spread["range"] = spread["max CR"] - spread["min CR"]
        spread.to_csv(os.path.join(out, "test_run_spread.csv"), index=False)
        md += ["## 2. Spread across test runs (LLM randomness)\n", md_table(spread), ""]

    has_cal = "calibrated" in rules
    # 3. per-unit CIs
    ci_rows, idx_by_unit = [], {u: block_bootstrap_idx(len(data.test_dates[u]), seed=cfg.seed) for u in units}
    for u in units:
        idx = idx_by_unit[u]
        fixed = [r for r in rules if r.startswith("fixed")]
        best_fixed = max(fixed, key=lambda r: trained[(u, r)]["episodes"][-1]["score"]) if fixed else None
        cal = median_run(u, "calibrated") if has_cal else None
        for r in rules:
            pnl = median_run(u, r)
            cr = pnl[idx].sum(1) * 100
            sr = pnl[idx].mean(1) / pnl[idx].std(1, ddof=1).clip(1e-12) * np.sqrt(252)
            row = {"unit": u, "method": r, "CR %": cumulative_return(pnl),
                   "CR 95% CI": f"[{np.percentile(cr, 2.5):.1f}, {np.percentile(cr, 97.5):.1f}]",
                   "SR": sharpe(pnl), "SR 95% CI": f"[{np.percentile(sr, 2.5):.2f}, {np.percentile(sr, 97.5):.2f}]"}
            if has_cal and r != "calibrated":
                dif = (cal - pnl)[idx].sum(1) * 100
                row["calibrated - this, 95% CI"] = f"[{np.percentile(dif, 2.5):+.1f}, {np.percentile(dif, 97.5):+.1f}]"
                row["P(calibrated better)"] = float((dif > 0).mean())
            row["best fixed (on train)"] = r == best_fixed
            ci_rows.append(row)
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(os.path.join(out, "test_results_ci.csv"), index=False)
    md += ["## 3. Per-unit bootstrap CIs (5-day blocks, 2,000 resamples)\n",
           "These CIs resample market days only; they do not include LLM randomness (see section 7).\n",
           md_table(ci), ""]

    # 4. pooled (the gap is the difference in cumulative return; the CI comes from the block bootstrap)
    if has_cal:
        def pooled_table(sub_units):
            rows_ = []
            for r in rules:
                if r == "calibrated":
                    continue
                gap = np.mean([cumulative_return(median_run(u, "calibrated")) - cumulative_return(median_run(u, r))
                               for u in sub_units])
                dif = sum((median_run(u, "calibrated") - median_run(u, r))[idx_by_unit[u]].sum(1)
                          for u in sub_units) * 100 / len(sub_units)
                rows_.append({"calibrated vs": r, "mean CR gap per unit": float(gap),
                              "95% CI": f"[{np.percentile(dif, 2.5):+.1f}, {np.percentile(dif, 97.5):+.1f}]",
                              "P(calibrated better)": float((dif > 0).mean())})
            return pd.DataFrame(rows_)

        pooled = pooled_table(units)
        pooled.to_csv(os.path.join(out, "pooled_comparison.csv"), index=False)
        md += [f"## 4. Pooled over {', '.join(units)}\n", md_table(pooled), ""]
        core = [u for u in units if u in CORE_TICKERS or u == cfg.port_name]
        if 0 < len(core) < len(units):
            pc = pooled_table(core)
            pc.to_csv(os.path.join(out, "pooled_comparison_core.csv"), index=False)
            md += [f"Core units only ({', '.join(core)}):\n", md_table(pc), ""]

    # 5. replication check
    ours = {"buy & hold": None, "FinCon": "overlap", "FinCon w/o belief updates": "none"}
    rep = []
    for u in units:
        for name, (cr, sr, mdd) in PAPER.get(u, {}).items():
            method = ours[name] or ("equal weight" if u == cfg.port_name else "buy & hold")
            o = results[(results.unit == u) & (results.method == method)]
            if len(o):
                o = o.iloc[0]
                rep.append({"unit": u, "paper": name, "ours": method, "paper CR %": cr, "ours CR %": o["CR %"],
                            "paper SR": sr, "ours SR": o["SR"], "paper MDD %": mdd, "ours MDD %": o["MDD %"]})
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(out, "replication_check.csv"), index=False)
    upd = pd.read_csv(os.path.join(out, "updates.csv"))
    conv = []
    for u in units:
        ov = upd[(upd.unit == u) & (upd.rule == "overlap")].sort_values("after_episode")["overlap"] * 100
        conv.append({"unit": u, "decision overlap by update (%)": " -> ".join(f"{x:.0f}" for x in ov),
                     "paper (GOOG)": " -> ".join(f"{x:.0f}" for x in PAPER_GOOG_OVERLAP) if u == "GOOG" else ""})
    md += ["## 5. Replication check (ours: `overlap` = FinCon's rule, `none` = no belief updates)\n",
           md_table(rep), "", md_table(pd.DataFrame(conv)), ""]

    # 6. placebo: first update compares episodes 1 and 2, which used the SAME initial beliefs
    first = upd[upd.after_episode == 2]
    placebo = first.pivot_table(index="unit", columns="rule", values="rules_allowed")
    placebo.loc["mean"] = placebo.mean()
    placebo_z = first.groupby("unit")[["z", "overlap"]].first()
    placebo.reset_index().to_csv(os.path.join(out, "placebo_first_update.csv"), index=False)
    md += ["## 6. Placebo test: rules allowed to change when the two episodes had identical beliefs\n",
           "Episodes 1 and 2 both use the initial beliefs, so any difference between them is LLM luck. "
           "A rule that learns only from real evidence should rewrite little here.\n",
           md_table(placebo.reset_index()), "", md_table(placebo_z.reset_index()), ""]

    # 7. noise floor: rules whose final beliefs equal the initial ones trade exactly like "none"
    noise = []
    for u in units:
        base = cumulative_return(median_run(u, "none")) if "none" in rules else None
        for r in rules:
            if r != "none" and trained[(u, r)]["final_beliefs"] == INITIAL_BELIEFS and base is not None:
                noise.append({"unit": u, "rule with unchanged beliefs": r, "none CR": base,
                              "this CR": cumulative_return(median_run(u, r)),
                              "gap from LLM randomness": cumulative_return(median_run(u, r)) - base})
    noise = pd.DataFrame(noise)
    noise.to_csv(os.path.join(out, "noise_floor.csv"), index=False)
    md += ["## 7. Noise floor: same beliefs, different LLM draws\n",
           md_table(noise) if len(noise) else "No rule ended with unchanged beliefs.", ""]

    # 8. does the step size follow the evidence?
    ev = []
    for r in [r for r in rules if r != "none"]:
        g = upd[upd.rule == r]
        if not len(g):
            continue
        noise_z = g["z"].abs() <= 1
        rho = g["z"].abs().corr(g["rules_allowed"], method="spearman") if g["rules_allowed"].nunique() > 1 else np.nan
        ev.append({"rule": r, "updates": len(g), "updates that rewrote": int((g.rules_allowed > 0).sum()),
                   "...on noise (|z| <= 1)": int(((g.rules_allowed > 0) & noise_z).sum()),
                   "mean step": g.rules_allowed.mean(),
                   "mean step when |z| <= 1": g.loc[noise_z, "rules_allowed"].mean(),
                   "Spearman(|z|, step)": rho})
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(out, "step_vs_evidence.csv"), index=False)
    md += ["## 8. Does the step size follow the evidence?\n",
           "Every belief update. 'On noise' = the rule rewrote although |z| <= 1, i.e. the better episode's "
           "advantage was within what LLM randomness produces.\n", md_table(ev), ""]

    # 9. one-table summary
    n_upd = len(units) * (cfg.n_episodes - 1)
    summ = []
    for r in rules:
        sub_ = results[results.method == r]
        e = ev[ev.rule == r]
        summ.append({"rule": r,
                     "updates that rewrote": f"{int(e['updates that rewrote'].iloc[0]) if len(e) else 0} of {n_upd}",
                     "...on noise": (f"{int(e['...on noise (|z| <= 1)'].iloc[0])} of {int(e['updates that rewrote'].iloc[0])}"
                                     if len(e) else "-"),
                     "placebo rewrites": float(placebo.loc["mean", r]) if r in placebo.columns else 0.0,
                     "avg CR %": sub_["CR %"].mean(), "avg SR": sub_["SR"].mean(), "avg MDD %": sub_["MDD %"].mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "rule_summary.csv"), index=False)
    md += [f"## 9. Summary per rule (averaged over {len(units)} units)\n", md_table(summ), ""]

    # 10. figures
    fig, axes = plt.subplots(1, len(units), figsize=(5 * len(units), 4), squeeze=False)
    for ax, u in zip(axes[0], units):
        dates = data.test_dates[u]
        ax.plot(dates, np.exp(np.cumsum(data.benchmark_pnl(u, dates))), color="black", lw=1, ls="--",
                label="equal weight" if u == cfg.port_name else "buy & hold")
        for r in rules:
            ax.plot(dates, np.exp(np.cumsum(median_run(u, r))), color=COLORS.get(r, "#333333"),
                    lw=2 if r == "calibrated" else 1.2, label=r)
        ax.set_title(f"{u}: test-period value of $1")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(out, "test_curves.png"), dpi=150); plt.close()

    learn = [r for r in rules if r != "none"]
    if len(upd):
        fig, ax = plt.subplots(figsize=(7, 4))
        piv = upd.groupby(["rule", "after_episode"])["rules_changed"].mean().unstack(0)
        cols = [r for r in learn if r in piv.columns]
        piv[cols].plot(kind="bar", ax=ax, color=[COLORS.get(r, "#333333") for r in cols])
        ax.set_ylabel("rules changed (mean over units)"); ax.set_xlabel("update after episode")
        ax.set_title("Step size chosen at each belief update")
        plt.tight_layout(); plt.savefig(os.path.join(out, "step_sizes.png"), dpi=150); plt.close()

        fig, ax = plt.subplots(figsize=(6, 4))
        jit = np.random.default_rng(0)
        for r, mk in [("overlap", "s"), ("naive", "^"), ("calibrated", "o")]:
            sub = upd[upd.rule == r]
            if len(sub):
                ax.scatter(sub["z"].abs(), sub["rules_allowed"] + jit.uniform(-0.12, 0.12, len(sub)),
                           color=COLORS[r], marker=mk, label=r)
        ax.axvline(1, color="#999999", ls=":", lw=1)
        ax.set_xlabel("|z|: evidence that the better episode really was better")
        ax.set_ylabel("rules allowed to change (of 8)"); ax.legend(); ax.set_title("Step size vs. evidence")
        plt.tight_layout(); plt.savefig(os.path.join(out, "edit_vs_evidence.png"), dpi=150); plt.close()
    md += ["## 10. Figures\n", "![test curves](test_curves.png)\n", "![step sizes](step_sizes.png)\n",
           "![edit vs evidence](edit_vs_evidence.png)\n"]

    learned = {f"{u}|{r}": trained[(u, r)]["final_beliefs"] for (u, r) in trained}
    with open(os.path.join(out, "learned_beliefs.json"), "w") as f:
        json.dump(learned, f, indent=2)
    run_info = {"model_requested": cfg.model, "model_versions_reported": saved["model_versions"],
                "units": units, "rules": rules, "test_runs": cfg.test_runs,
                "llm_calls_last_evaluate_step": saved["calls"],
                "machine": "pipeline code on this computer or Google Colab (CPU); LLM inference on OpenAI's servers"}
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\nWrote {out}/results.md and CSV/PNG files.")


if __name__ == "__main__":
    main()
