# routeset

[![CI](https://github.com/mans00rali/routeset/actions/workflows/ci.yml/badge.svg)](https://github.com/mans00rali/routeset/actions/workflows/ci.yml)

![routeset](assets/hero.png)

routeset routes bank complaints to one of nine queues using an LLM's label scores and split conformal prediction. Instead of trusting the model's raw confidence, it returns a set of plausible queues for each complaint, auto-routes only when the set is a single queue, and sends everything else to a triage list ordered by score and response deadline. Calibrating per true class (Mondrian conformal) keeps the rare fraud queue from being the one that is quietly misrouted. The scorer is an offline deterministic stand-in for an LLM, so everything runs without a network; an OpenAI-compatible adapter is included for real models. All data is synthetic.

## The problem

A retail bank's complaints unit routes complaints into nine queues, each with a regulatory response deadline. A fraud complaint that lands in card disputes loses days. Top-1 accuracy looks fine because the large queues dominate it, and the model's raw confidence is overconfident, so a single confidence threshold automates the easy queues and quietly misroutes the rare ones.

Split conformal prediction guarantees that the true queue is in the returned set with probability at least 1 - alpha, but only on average over all complaints. That marginal guarantee says nothing about a queue that is 4% of the volume. This project checks the guarantee empirically over 200 random splits, shows fraud coverage collapsing under it, and shows class-conditional (Mondrian) calibration fixing it at a stated cost in set size and automation.

## How it works

```mermaid
flowchart LR
    A[Complaint text] --> B[LLM label scorer<br/>probabilities over 9 queues]
    B --> C[Nonconformity scores<br/>LAC or APS]
    D[Calibration split<br/>true queues known] --> E[Calibration quantile<br/>marginal or per class]
    C --> F[Prediction set]
    E --> F
    F -->|set of size 1| G[Auto-route]
    F -->|2 or more, or empty| H[Triage list<br/>by score, then earliest deadline]
    G --> I[Evaluation<br/>coverage and misroutes]
    H --> I
```

- `scorer.py`: `FakeLLMScorer` builds log-odds from a fixed keyword lexicon (`lexicon.yaml`), adds per-document Gumbel noise seeded by sha256 of the document id, and applies a softmax at temperature 0.5. The temperature is the planted overconfidence. The lexicon scores "a charge I don't recognise" as card_disputes, which plants the confusion for fraud written in dispute vocabulary. `OpenAICompatScorer` asks a chat endpoint for JSON probabilities, renormalizes them and falls back to uniform scores on invalid JSON.
- `conformal.py`: LAC score `1 - p`, APS score (probability mass ranked above the label, optionally randomized), and the finite-sample quantile at rank `ceil((n + 1)(1 - alpha))`. In Mondrian mode each true class gets its own quantile; a class with too few calibration points gets `q = infinity` (always in the set) and is listed in the report.
- `route.py`: a singleton set is auto-routed; a set of two or more is triaged, ordered by probability with the earliest deadline as tie-break; an empty set is triaged.
- `baseline.py`: top-1 routing with a max-probability threshold tuned to the same auto-route rate as the conformal router.
- `evaluate.py`, `coverage_sim.py`: the Markdown report and the repeated-split coverage check.

The synthetic data (`routeset seed`) is 6,000 complaints built from templates with slot fillers, with these queue shares: card_disputes 22%, fees 16%, account_access 14%, payments_transfers 12%, loans 10%, mortgage_servicing 8%, credit_reporting 8%, customer_service 6%, fraud 4%. 5% contain typos, 8% raise a second issue (the label is the primary one), and 40% of fraud complaints are written in card-dispute vocabulary. The default split is 2,000 calibration and 4,000 test.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/routeset seed                                   # data/complaints.jsonl
.venv/bin/routeset calibrate --alpha 0.1 --method lac --mondrian
.venv/bin/routeset route "There is a charge I don't recognise from Pixel Hub for \$212.40 on 3 May."
.venv/bin/routeset eval --method lac --out report.md      # marginal vs Mondrian vs baseline
.venv/bin/routeset coverage-sim --splits 200
.venv/bin/python -m pytest -q
```

`calibrate` also takes `--method aps` and `--randomized`. To score with a real model instead of the offline scorer, set `ROUTESET_LLM_BASE_URL`, `ROUTESET_LLM_API_KEY` and `ROUTESET_LLM_MODEL` and pass `--scorer openai` to `route`.

## Example output

All numbers below come from `routeset seed`, `routeset eval --method lac` and `routeset coverage-sim` with the default seed (7), alpha = 0.1, 2,000 calibration and 4,000 test complaints.

Routing a complaint written the way a card dispute is written (a fraud lookalike) with Mondrian quantiles:

```text
                         Label scores
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ queue              ┃ probability ┃ deadline (days) ┃ in set ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ card_disputes      │       0.629 │              10 │ yes    │
│ customer_service   │       0.263 │              15 │        │
│ fees               │       0.060 │              15 │        │
│ fraud              │       0.027 │               2 │ yes    │
│ credit_reporting   │       0.010 │              30 │        │
│ account_access     │       0.004 │               5 │        │
│ loans              │       0.003 │              15 │        │
│ payments_transfers │       0.003 │               3 │        │
│ mortgage_servicing │       0.001 │              15 │        │
└────────────────────┴─────────────┴─────────────────┴────────┘
TRIAGE, candidates in order: card_disputes, fraud
```

Overall, on the test split (raw top-1 accuracy 0.838, raw ECE with 15 bins 0.080):

| Router | Coverage | Fraud coverage | Mean set size | Auto-route rate | Auto-route accuracy |
|---|---|---|---|---|---|
| Marginal conformal | 0.900 | 0.544 | 1.397 | 0.780 | 0.934 |
| Mondrian conformal | 0.897 | 0.918 | 1.532 | 0.585 | 0.930 |
| Threshold baseline (rate of marginal) | n/a | n/a | n/a | 0.780 | 0.933 |
| Threshold baseline (rate of Mondrian) | n/a | n/a | n/a | 0.585 | 0.956 |

Marginal mean set size is 1.397 and Mondrian mean set size is 1.532: per-class coverage costs 0.135 extra labels per complaint and lowers the auto-route rate from 0.780 to 0.585.

Per queue:

| Queue | Test n | Marginal coverage | Mondrian coverage | Marginal set size | Mondrian set size | Mondrian auto-route accuracy |
|---|---|---|---|---|---|---|
| card_disputes | 898 | 0.904 | 0.929 | 1.45 | 1.74 | 0.902 |
| fees | 626 | 0.925 | 0.887 | 1.27 | 1.46 | 0.919 |
| account_access | 570 | 0.914 | 0.861 | 1.34 | 1.43 | 0.930 |
| payments_transfers | 451 | 0.878 | 0.911 | 1.83 | 1.90 | 0.862 |
| loans | 403 | 0.938 | 0.896 | 1.29 | 1.35 | 0.952 |
| mortgage_servicing | 318 | 0.931 | 0.874 | 1.30 | 1.22 | 0.970 |
| credit_reporting | 313 | 0.923 | 0.895 | 1.34 | 1.45 | 0.958 |
| customer_service | 263 | 0.932 | 0.894 | 1.22 | 1.27 | 0.966 |
| fraud | 158 | 0.544 | 0.918 | 1.45 | 1.63 | 0.859 |

Auto-route accuracy is over complaints of that true queue that were auto-routed. Marginal conformal covers the large queues and gives up on fraud (0.544). Mondrian conformal restores fraud coverage to 0.918 and keeps every queue between 0.86 and 0.93, which is test-sample noise around 0.90 at these queue sizes.

Fraud complaints that were auto-routed to a wrong queue:

```text
Fraud complaints auto-routed to a wrong queue, at the Mondrian auto-route rate 0.585: Mondrian conformal 11, threshold baseline 26 (of 158 fraud complaints; baseline threshold 0.991).
At the marginal auto-route rate 0.780: marginal conformal 48, threshold baseline 49.
```

At the same auto-route rate the threshold baseline has higher auto-route accuracy overall (0.956 against 0.930) and fewer misroutes in every queue other than fraud. Its errors on fraud are more than twice Mondrian's, because the fraud complaints written in dispute vocabulary are exactly the ones the overconfident model is sure about (22 of its 26 fraud misroutes are of that kind).

Coverage over 200 random calibration/test splits:

| Coverage | Mean | 5th - 95th percentile | Theoretical band |
|---|---|---|---|
| Marginal (all queues) | 0.9004 | 0.889 - 0.915 | [0.9000, 0.9005] |
| Fraud, marginal conformal | 0.5354 | 0.497 - 0.577 | [0.9000, 0.9005] (not held) |
| Fraud, Mondrian conformal | 0.9069 | 0.837 - 0.963 | [0.9000, 0.9125] |

Mean set size: marginal 1.382, Mondrian 1.593.

The theoretical band is the expected coverage over calibration sets, `[1 - alpha, 1 - alpha + 1/(n+1)]`. The mean over splits sits inside it; the spread in the percentile column is test-set sampling noise on top of it. Under marginal conformal the fraud queue is nowhere near the band. Under Mondrian the fraud mean sits inside its own band, whose upper edge uses the number of fraud complaints in each calibration split.

## Design decisions

1. **APS uses the mass ranked above the label, not including it.** Non-randomized APS scores a label by the probability mass strictly above it, so the top label scores 0 and the set `{k : score_k <= q}` is never empty and has coverage of at least 1-alpha (ties at 0 make it conservative). The inclusive variant (stop once the cumulative mass reaches q) can overshoot the target, because the label that crosses the line is always added. The randomized variant adds `u * p` with a seeded uniform `u` per complaint, which is exact too but can return an empty set; those go to triage.
2. **Mondrian conditions on the true class, not the predicted class.** The guarantee becomes "the true queue is in the set with probability at least 1 - alpha, given it is fraud", which is what a fraud team needs. The cost is real: each class needs at least 9 calibration points at alpha = 0.1 (otherwise q is infinite and the class is always included), small classes get noisy quantiles, and the sets and triage queue grow.
3. **The baseline threshold is tuned on the test split.** Matching the auto-route rate exactly makes the comparison clean, but it hands the baseline information a deployed threshold would not have. Any advantage conformal shows here is therefore conservative.
4. **The scorer is simulated, and its failures are planted.** A keyword lexicon with Gumbel noise and a 0.5 temperature is deterministic and reproducible, and it has the two failure modes this project is about. The trade-off is that the overconfidence and the confusion are true by construction. They are not measurements of a particular LLM, so conclusions about size and cost transfer only as far as the data resembles the real model's errors.
5. **Triage order is within a set, not across complaints.** A set is ordered by probability, with the earliest response deadline breaking ties. Ordering the whole queue by deadline pressure would be a scheduling problem of its own and is not attempted.
6. **The lexicon is a fixed file.** The weights are hand-set and never fitted to the generated complaints, so the scorer does not get to learn the data it is scored on. Typos in a keyword lose its weight, which is how typos hurt accuracy.

## Testing

```bash
.venv/bin/python -m pytest -q
```

The suite runs offline and checks concrete values: the quantile rank (`n = 19` gives the 18th smallest score, `n = 8` gives infinity), set construction on `{a: 0.6, b: 0.3, c: 0.1}` for LAC and APS, scorer determinism and normalization, raw ECE above 0.05, marginal coverage in [0.88, 0.92] for LAC and APS, mean coverage over 200 splits in [0.895, 0.906], fraud coverage under marginal and Mondrian calibration, Mondrian fraud misroutes against the baseline, identical reports for the same seed, and the OpenAI-compatible adapter against a mocked HTTP transport. One test calls a live endpoint and is skipped unless `ROUTESET_LIVE=1`.

## Project layout

```text
src/routeset/
  queues.py        the nine queues, priors and deadlines
  templates.py     complaint templates and slot fillers
  synth.py         seeded generator (shares, typos, two-issue, disguised fraud)
  data.py          records, JSON-lines IO, splits, score matrices
  lexicon.yaml     fixed keyword weights for the offline scorer
  scorer.py        LabelScorer protocol, FakeLLMScorer, OpenAICompatScorer
  conformal.py     LAC and APS scores, quantile, marginal and Mondrian predictor
  calibration.py   saved quantiles for the route command
  route.py         singleton -> auto, otherwise triage
  baseline.py      matched-rate confidence-threshold router
  evaluate.py      coverage, set size, misroutes, ECE, Markdown report
  coverage_sim.py  repeated random splits against the theoretical band
  cli.py           typer commands: seed, calibrate, route, eval, coverage-sim
tests/             unit and end-to-end tests
```

## License

MIT. See `LICENSE`.

## Maintainer

Maintained by Mansoor Syed, IT Infrastructure Analyst, with a focus on reliable infrastructure and clear operational documentation. This project was originally authored by Mansoor Ali.

Contact: [mansoorsyed.dev@gmail.com](mailto:mansoorsyed.dev@gmail.com).