# Calibrated Step Sizes for FinCon's Verbal Reinforcement

FinCon (Yu et al., NeurIPS 2024) is an LLM multi-agent trading system that learns by rewriting its own
investment beliefs after each training episode (Conceptual Verbal Reinforcement, CVRF). How much it
rewrites is set by a heuristic: the overlap of trading decisions between two episodes. This project
rebuilds FinCon's single-stock and portfolio learning loop from scratch and replaces that heuristic with a
**calibrated step size**: the number of beliefs rewritten is proportional to the share of the better
episode's advantage that is statistically real, estimated with James–Stein shrinkage. No tuning is needed.

## The problem

FinCon learns by replaying the training period, comparing two episodes and having an LLM rewrite the
manager's investment beliefs. How much it rewrites is driven by τ, the overlap of trading decisions
between the two episodes (Algorithm 1, Table 1).

1. **Two runs with the same beliefs end with different profits.** The manager LLM samples its decisions
   (temperature 0.3), so close-call days go differently.
2. **One run always wins.** FinCon learns from the winner, whether its edge was real or noise.
3. **The step size ignores the evidence.** Overlap measures how *different* the runs traded, not how
   *reliably* the better run earned more.

In FinCon's own GOOG run (Fig. 8), the first comparison, between two episodes that both use the
starting beliefs, agreed on only 46.9% of days, which calls for a large rewrite on a gap that can only
be noise. Beliefs learned this way overfit the training period and are then frozen for trading.

**Question:** when an LLM agent learns from noisy results, how much should each update change its
beliefs?

## Setup

```bash
git clone https://github.com/DanioYao/FinCon-CalibratedCVRF && cd FinCon-CalibratedCVRF
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...                            # Windows: $env:OPENAI_API_KEY="sk-..."
```

No GPU is needed: the LLM runs on OpenAI's servers and the pipeline runs on a CPU. In Google Colab,
store the key under **Secrets** as `OPENAI_API_KEY`, or use `notebooks/calibrated_cvrf_colab.ipynb`.

## Usage

```bash
bash run_experiment.sh --tickers GOOG --no-portfolio --test-runs 1   # quick check, a few cents
bash run_experiment.sh --core                          # TSLA, GOOG, NIO + Portfolio 1, 3 test runs
bash run_experiment.sh                                 # final run: all 8 FinCon stocks + Portfolio 1
bash run_experiment.sh --mock                          # whole pipeline with no API calls
```

On Windows use `.\run_experiment.ps1` with the same arguments. Step by step:

```bash
python prepare_data.py                # config + prices/features  -> outputs/config.json, outputs/data/
python train.py                        # CVRF training, every rule -> outputs/trained.pkl, updates.csv
python evaluate.py                     # frozen-belief test runs   -> outputs/tests.pkl
python summarize.py                    # tables, statistics, plots -> outputs/results.md
```

Every LLM response is cached in `outputs/llm_cache.json`, so a rerun only pays for new calls. The prompts
and cache keys are identical to the Colab notebook's (checked: all 58,608 keys of a full mock run match),
so the notebook's cache (saved to Google Drive) can be copied into `outputs/` to reproduce that run at
no cost.

The Colab notebook runs in two stages: `STAGE = 1` (TSLA, GOOG, NIO + Portfolio 1), then `STAGE = 2`
(adds AMZN, MSFT, AAPL, NFLX, COIN, reusing the cache). It downloads a zip of all tables and figures.

Useful options for `prepare_data.py`: `--core` (TSLA, GOOG, NIO + Portfolio 1), `--test-runs N`,
`--rules ...` (subset of rules), `--model gpt-4-turbo` (FinCon's model), `--anonymize` (hide tickers
and dates to check look-ahead).

## Method

### The CVRF loop (FinCon Algorithm 1)

Episodes 1 and 2 replay the training period with the initial beliefs. After each episode from 2 on, the
risk-control LLM compares the last two episodes, explains why the better one earned more (by concept:
momentum, trend, volatility, risk) and rewrites **at most m** of the 8 belief rules, starting from the
better episode's beliefs. This gives 3 updates over 4 episodes. The step-size rules differ only in m:

| Rule | Rules rewritten per update |
|---|---|
| `none` | 0 (FinCon "w/o belief updates") |
| `fixed1`, `fixed3`, `fixed6` | always 1, 3 or 6 (hand-picked constants) |
| `overlap` | 8 · (1 − decision overlap) (FinCon; our explicit version, the paper gives no formula) |
| `calibrated` | 8 · max(0, 1 − 1/z²) (ours) |
| `naive` | 8 · (2Φ(\|z\|) − 1) (ablation: same evidence, no shrinkage) |

### Calibrated step size: derivation

Both episodes trade the same days, so let d_t be the daily PnL of the better episode minus the worse one,
with mean d̄ and standard deviation s over n days. The observed advantage d̄ estimates the true advantage
Δ with sampling variance σ² = s²/n, and z = d̄/σ is the paired t-statistic.

Treat Δ as drawn from a normal prior, Δ ~ N(0, τ²). The posterior mean is

&nbsp;&nbsp;&nbsp;&nbsp;E[Δ | d̄] = B · d̄,&nbsp;&nbsp; B = τ² / (τ² + σ²),

so B is the share of the observed advantage that is expected to be real. Estimating τ² from the data
itself (empirical Bayes: E[d̄²] = τ² + σ², so τ̂² = max(0, d̄² − σ²)) gives the positive-part
James–Stein factor

&nbsp;&nbsp;&nbsp;&nbsp;B̂ = max(0, 1 − σ²/d̄²) = max(0, 1 − 1/z²).

The calibrated rule rewrites m = round(8 · B̂) rules: the edit is proportional to the share of the
advantage that is believed to be real.

- **|z| ≤ 1 → no edit.** Because the better episode is chosen first, z is always positive, and luck
  alone gives |z| ≈ 0.8 on average. The naive mapping 2Φ(|z|) − 1 turns that into about 4 of 8 rules
  rewritten on pure noise (the `naive` ablation). The shrinkage rule rewrites nothing.
- **z = 2 → 6 rules, z = 3 → 7 rules.** Consistent advantages are learned from aggressively.
- **No tuning.** Everything comes from the two episodes being compared.

Same idea as calibrated preference optimization: trust an observed gap only as much as its
signal-to-noise ratio supports.

### How the code works

The pipeline runs in four steps, each saving its output for the next.

**1. `prepare_data.py`: settings and data.** Writes the experiment settings (`calibrated_cvrf/config.py`
defaults plus your command-line options) to `outputs/config.json`, downloads daily prices from Yahoo
Finance and computes the features the analyst report uses (`data.py`). Each unit gets its training and
test dates.

**2. `train.py`: CVRF training for every rule** (`experiment.py`).
- **Episodes 1 and 2** run once per unit with the initial 8 beliefs and are shared by every rule, so all
  rules start from the same comparison (the placebo).
- **One episode** (`agent.py`) is one pass through the training period. Each day the manager LLM gets
  the analyst report, its numbered beliefs, its recent PnL and, if the CVaR alert fired, a warning, and
  returns BUY, SELL or HOLD with a reason. The next day's return scores the action. For Portfolio 1, one
  call returns a direction per stock and the mean-variance optimizer (FinCon Eq. 1) sizes the positions.
- **After each episode from 2 on**, `update.py` compares the last two episodes:
  1. `step_size.py` picks the better episode, computes the overlap of their decisions and z from the
     daily PnL differences, and turns that into m for the rule being trained (0, 1, 3, 6, the overlap
     formula or the calibrated formula).
  2. If m = 0, the beliefs carry over unchanged and no LLM call is made.
  3. Otherwise the risk-control LLM gets both episodes' summaries, the days where they acted differently
     (largest PnL gaps first) and the better episode's beliefs, explains why the better one earned more,
     and proposes edits. The code keeps at most m of them, starting from the better episode's beliefs.
- Episodes 3 and 4 run with the updated beliefs, and a final update after episode 4 gives each rule's
  final beliefs. Every update is logged to `updates.csv` (overlap, z, rules allowed, rules changed).

**3. `evaluate.py`: testing.** Each rule's final beliefs are frozen and run on the unseen test period
3 times (`--test-runs`). No updates happen during testing.

**4. `summarize.py`: results.** Computes CR, Sharpe and max drawdown (`metrics.py`), takes the median
test run, pools return differences over units with 5-day block-bootstrap CIs, runs the diagnostics
(rewrites on noise, placebo, step size against evidence, run-to-run spread) and writes the tables,
figures and `outputs/results.md`.

**LLM calls and caching** (`llm.py`). Every call goes through one wrapper. Its cache key is a hash of
the model, temperature, messages and a tag (for example `train|calibrated|ep3`), so identical prompts
are never paid for twice and a rerun replays the same answers. The API key is read from the
environment, Colab Secrets or a prompt; `--mock` returns random but repeatable answers so the whole
pipeline can be tested for free. Units and rules run in parallel threads.

## Data

- **Prices:** daily adjusted closes from Yahoo Finance (FinCon's price source), downloaded from
  2021-09-01 so 20-day features exist on day one.
- **Analyst report shown to the LLM:** 1-, 5- and 20-day returns, 20-day volatility, and price versus its
  20-day average. Only past data is used; the next day's return only scores the action.
- **Not included:** FinCon's other inputs (news, 10-Q/10-K filings, analyst reports and earnings-call
  audio) come from paid subscriptions or proprietary data sources that are not publicly available, so
  only public price data is used. This also keeps the setup reproducible.

## Experiment

| Component | Configuration |
|---|---|
| Model | gpt-4o-mini-2024-07-18 (FinCon used gpt-4-turbo), temperature 0.3 for trading, 0 for belief updates |
| Units | All 8 of FinCon's stocks (TSLA, GOOG, NIO, AMZN, MSFT, AAPL, NFLX, COIN) + FinCon's Portfolio 1 (TSLA, MSFT, PFE) |
| Portfolio | One LLM call returns a direction per stock; Eq. 1 sizes positions (120-day shrinkage estimates, gross exposure 100%), rebalanced daily |
| Periods | train 2022-01-03 → 2022-10-04, test 2022-10-05 → 2023-06-10 (FinCon §4.1) |
| Training | 4 episodes, 3 belief updates, 8 belief rules; FinCon's daily CVaR alert (worst 1%); seed 42 |
| Testing | 3 test runs per rule with frozen beliefs, median run reported |
| Rules | none, fixed1/3/6, overlap (FinCon), naive (ablation), calibrated (ours) |
| Metrics | cumulative return (FinCon Eq. 5), Sharpe ratio, max drawdown |
| Statistics | 5-day block bootstrap CIs (2,000 resamples), paired comparisons pooled over units, placebo test, run-to-run noise floor |
| Compute | Google Colab CPU runtime (2 vCPUs, 12 GB RAM, no GPU); LLM inference on OpenAI's servers. Final run: 38,526 new API calls + 17,849 cached, 60 minutes |

## Results

Final run, all 9 units, median of 3 test runs. Raw tables and figures: `results/final_run/`.

| Rule | Updates that rewrote | …on noise (\|z\| ≤ 1) | Placebo rewrites | Avg return | Avg Sharpe | Avg max drawdown |
|---|---|---|---|---|---|---|
| none | 0 of 27 | – | 0 | 17.9% | 0.95 | 11.6% |
| overlap (FinCon) | 5 of 27 | 2 of 5 | 0 | 15.6% | 0.84 | 14.7% |
| fixed1 | 27 of 27 | 16 of 27 | 1 | 12.5% | 0.48 | 20.0% |
| fixed3 | 27 of 27 | 17 of 27 | 3 | 22.3% | 0.67 | 18.3% |
| fixed6 | 27 of 27 | 18 of 27 | 6 | 9.0% | 0.60 | 5.0% |
| naive | 25 of 27 | 19 of 25 | 3.56 | 13.3% | 0.90 | 9.1% |
| **calibrated (ours)** | **5 of 27** | **0 of 5** | **0.56** | **15.1%** | **1.10** | **8.5%** |

*Updates that rewrote:* of the 27 belief updates (3 per unit × 9 units), how many changed any belief.
*On noise:* how many of those happened while |z| ≤ 1. *Placebo rewrites:* rules allowed to change at
the first update, which compares two episodes with identical beliefs (ideal: 0).

- **It does not learn from noise.** None of calibrated's 5 rewrites happened with |z| ≤ 1; naive
  rewrote on noise 19 times and FinCon's rule 2 of 5 times. Removing the shrinkage (naive) raises
  placebo rewrites from 0.56 to 3.56.
- **Best risk-adjusted return of all 7 rules:** Sharpe 1.10 (no updates 0.95, FinCon 0.84), with the
  second-smallest drawdown.
- **Returns: no rule clearly beats another.** Pooled over 9 units, calibrated vs. FinCon is −0.6 points
  (95% CI [−13.4, +14.2]), vs. no updates −2.9 [−13.5, +9.2], vs. naive +1.7 [−7.7, +12.9]; every CI
  includes 0. Fixed 3's lead comes mostly from shorting NIO every day while it fell 65%.
- **FinCon's step size barely follows the evidence** (Spearman 0.24 between |z| and step; naive 0.99,
  calibrated 0.68). It rewrote at z = 0.58, 0.86 and 1.00 but not at z = 1.50 or 1.57.
- **FinCon's 0 on the placebo is incidental:** our placebo episodes agreed on 94–98% of days, so
  8 · (1 − overlap) rounds to 0. With the paper's 46.9% overlap, the same rule would rewrite about 4.
- **Noise can still pass:** on MSFT the placebo comparison reached z = 1.56 by chance and calibrated
  rewrote 5 rules. Shrinkage makes such updates rare, not impossible.
- **Noise floor:** the same beliefs run 3 times differ by 9.5 points on average and up to 39 (COIN).
  Two of three training comparisons had |z| ≤ 1.
- **Replication:** buy & hold matches the paper closely on most units (data OK); our simplified FinCon
  earns less than the paper's on every unit (smaller model, prices only) and its runs agree on most
  days (median 95%), so the overlap rule rarely fires.

![results by unit](figures/results_by_unit.png)

![step size vs evidence](figures/step_vs_evidence.png)

The pooled "gap" in `results/final_run/pooled_comparison.csv` is the bootstrap mean; the numbers above
are the direct difference of average returns, with the bootstrap 95% CI.

## Repository layout

```
calibrated_cvrf/
  config.py        experiment settings (FinCon defaults)
  data.py          Yahoo Finance prices, features, train/test dates
  llm.py           OpenAI wrapper with disk cache and mock mode
  agent.py         manager decisions, CVaR alert, portfolio optimizer (Eq. 1)
  step_size.py     none / fixed / overlap / naive / calibrated
  update.py        risk-control belief update
  experiment.py    training chains and frozen-belief testing
  metrics.py       CVaR, CR, Sharpe, max drawdown, block bootstrap
  io.py            passing results between pipeline steps
prepare_data.py    step 1: config and data
train.py           step 2: CVRF training for all rules
evaluate.py        step 3: test runs
summarize.py       step 4: tables, statistics, figures, results.md
run_experiment.sh  full pipeline (Mac/Linux/Colab)
run_experiment.ps1 full pipeline (Windows)
notebooks/         all-in-one Colab notebook (same prompts and cache keys; STAGE 1/2)
figures/           figures for this README
results/final_run/ tables and figures from the final 9-unit run (CSV, PNG, learned beliefs)
outputs/           run outputs (git-ignored)
```

## Limitations

- **Simplified FinCon:** one price-data analyst instead of seven analyst types; no news (paid
  Refinitiv), filings, reports, audio or memory module. Runs therefore agree on most days, which makes
  the noise problem milder than in the paper.
- **Smaller model than the paper:** gpt-4o-mini instead of gpt-4-turbo.
- **Short evidence:** ≈ 190 training days per comparison and 3 updates per unit; 9 units × 3 test runs
  is still too few to separate the rules on return.
- **One z per update:** the James–Stein factor is estimated from a single comparison; pooling z across
  updates (B̂ = max(0, 1 − (K − 2)/Σz²)) would give the classic estimator.
- **Our version of FinCon's rule:** the paper describes overlap as the learning rate but gives no formula;
  `overlap` uses 8 · (1 − overlap).
- **Normal approximation:** z assumes roughly normal daily PnL differences; returns are heavy-tailed and
  daily decisions are not independent.
- **Look-ahead risk:** the LLM may know how these stocks did in 2022–23; `--anonymize` hides names and
  dates to test this.
- **Portfolio scaling:** FinCon says Eq. 1's weights are "linearly scaled" without details; we scale to
  100% gross exposure.

## References

- Efron, B. & Morris, C. (1973). Stein's estimation rule and its competitors: an empirical Bayes
  approach. *Journal of the American Statistical Association* 68(341):117–130.
- Efron, B. (2011). Tweedie's formula and selection bias. *Journal of the American Statistical
  Association* 106(496):1602–1614.
- James, W. & Stein, C. (1961). Estimation with quadratic loss. *Proceedings of the Fourth Berkeley
  Symposium on Mathematical Statistics and Probability*, vol. 1, 361–379.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals
  of Statistics* 17(3):1217–1241.
- Pryzant, R., Iter, D., Li, J., Lee, Y. T., Zhu, C. & Zeng, M. (2023). Automatic prompt optimization
  with "gradient descent" and beam search. *EMNLP 2023*.
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*
  2(3):21–41.
- Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K. & Yao, S. (2023). Reflexion: Language agents with
  verbal reinforcement learning. *NeurIPS 2023*.
- Yang, C., Wang, X., Lu, Y., Liu, H., Le, Q. V., Zhou, D. & Chen, X. (2024). Large language models as
  optimizers. *ICLR 2024*.
- Yu, Y., Yao, Z., Li, H., Deng, Z., Jiang, Y., Cao, Y., Chen, Z., Suchow, J. W., Cui, Z., Liu, R.,
  Xu, Z., Zhang, D., Subbalakshmi, K., Xiong, G., He, Y., Huang, J., Li, D. & Xie, Q. (2024). FinCon: A
  synthesized LLM multi-agent system with conceptual verbal reinforcement for enhanced financial
  decision making. *NeurIPS 2024*. arXiv:2407.06567.
- Yuksekgonul, M., Bianchi, F., Boen, J., Liu, S., Huang, Z., Guestrin, C. & Zou, J. (2024). TextGrad:
  Automatic "differentiation" via text. arXiv:2406.07496.
