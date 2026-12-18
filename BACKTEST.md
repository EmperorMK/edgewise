# Real-data backtest: Premier League 2021-22 to 2026-27

Run 2026-12-18. Data: football-data.co.uk Premier League files
(`mmz4281/<season>/E0.csv`), 2,050 matches from 2021-08-13 to
2026-12-14. Entry prices are the average bookmaker 1X2 odds (AvgH/D/A),
closing prices are Bet365 closing (B365CH/D/A). Pinnacle columns stop
partway through 2025-26, so they were not used. Raw data is not
committed (`data/real/` is gitignored); download it from the source
and convert to the CSV format in README.md to reproduce.

Method, per the guide: walk-forward only, every match predicted from
prior matches (section 16), overround removed before comparing
(section 02), bets only where the edge gate passes (section 03),
1 unit flat stakes for measurement, CLV against closing (section 09),
tuning and holdout kept separate (sections 08 and 17).

## Tuning period: 2021-22 to 2024-25 (1,420 predicted matches)

60 variants were tried: blend weight {0, 0.25, 0.5, 0.75, 1.0} x
model error {0.03, 0.05, 0.08} x strength decay {1.0, 0.999, 0.997,
0.995}. That count matters (section 08): the best of 60 is expected to
flatter itself.

Findings:

- The market beats the model on Brier at every blend weight.
  Market fair Brier 0.5587. Pure model 0.5766 at best decay,
  50% blend 0.5649, 25% blend 0.5611. Base rate 0.6436.
- Strength decay helps at every blend: 0.997 beats no decay.
  Old squads were polluting current strengths.
- The original defaults (50% blend, no decay, 3c model error) took
  377 gated bets at **-27.8% ROI**. Calibration showed why: in every
  probability bin the model said more than happened (said 44%,
  happened 30%; said 25%, happened 16%). Conditional on disagreeing
  with the market, the model was usually the wrong one.
- Losses were not concentrated: home, draw and away all lost, and
  every odds bucket lost about 18%. This is overconfidence, not one
  bad market.
- The best ROI variant (50% blend, 5c model error, 0.995 decay) made
  +1.6% over 108 bets. As the best of 60 trials, that is what noise
  looks like until a holdout says otherwise.

## Holdout: 2025-26 and 2026-27 to date (530 matches, looked at once)

| Config | Brier | Market Brier | Bets | ROI | Avg CLV |
|---|---|---|---|---|---|
| Old defaults (0.5 / 0.03 / 1.0) | 0.6155 | 0.6149 | 129 | -4.6% | -0.003 |
| Conservative (0.25 / 0.03 / 0.997) | 0.6122 | 0.6149 | 14 | +180% | -0.002 |
| Best of grid (0.5 / 0.05 / 0.995) | 0.6118 | 0.6149 | 41 | +38% | -0.005 |
| Strict (0.25 / 0.05 / 0.997) | 0.6122 | 0.6149 | 7 | +144% | +0.003 |

The blended model edged past the market on Brier in the holdout,
which did not happen in tuning. The betting ROIs are meaningless:
7 to 41 bets at average odds above 5, so a couple of longshot wins
swing everything, and CLV is negative for three of four configs.
Section 07: a 3c edge needs about 1,200 trades to prove. Nobody here
has that. Evidence level: profit at best, arguably still win rate.

## What changed because of this

- Default blend weight 0.5 -> **0.25**.
- Default strength decay **0.997 per match** (was none).
- Backtest CLI gained `--decay`, `--journal-out`, ROI, win rate,
  average odds and a by-outcome split, so the next diagnosis is one
  command instead of a script.

## Verdict

The model is a competent probability estimator, close to the market
on Brier and far ahead of the base rate. It has **no proven betting
edge** against average bookmaker odds, and the aggressive settings
lose heavily. Paper trade at the conservative defaults, log every
forecast, and let CLV over hundreds of bets decide. The obvious
model upgrades, in order: xG instead of goals, lineups and injuries,
rest days, and a proper Dixon-Coles fit by maximum likelihood instead
of fixed rho.

## Round 2: xG, rest days, availability, Dixon-Coles MLE (2026-12-18)

xG from Understat via xgtables.io fixtures (credit Understat), merged
for 1,900 of 2,050 matches; 2026-27 has no xG file yet and falls back
to goals. Same tuning/holdout split, blend fixed at 25%.

Tuning Brier (market 0.5587):

| Variant | Brier | Bets | ROI |
|---|---|---|---|
| Strengths, goals only | 0.5611 | 34 | -0.1% |
| Strengths, xG weight 0.5 | 0.5604 | 17 | +29.9% |
| Strengths, xG weight 0.7 | 0.5602 | 19 | +2.5% |
| Strengths, xG weight 1.0 | 0.5599 | 27 | +21.3% |
| Dixon-Coles MLE, half-life 365, goals | 0.5618 | 86 | -43.3% |
| Dixon-Coles MLE, xG pseudo-likelihood | 0.5606 | 81 | -33.1% |
| Dixon-Coles MLE, xG, ridge 0.001 | 0.5601 | 75 | -32.7% |

- xG helps monotonically. Default is now pure xG for strengths when
  xG is present, goals as fallback. Holdout Brier was flat across
  xG weights (0.6122 to 0.6123), so this rests on tuning plus the
  principle that xG is the less noisy signal.
- Dixon-Coles MLE is implemented properly (analytic gradients checked
  against numeric, fitted rho -0.082 against the assumed -0.08, home
  advantage 1.20x) but it does not beat the strengths model here and
  its gated bets lose heavily: it disagrees with the market more and
  is wrong more. It stays available via `--model dixon-coles`, not
  the default.
- Rest days: coefficient swept -0.01 to +0.02, Brier moved by 0.0002.
  Raw data is confounded (short-rest matches score more, likely the
  holiday schedule). Mechanism implemented, default coefficient 0.
- Availability (lineups/injuries): implemented as a caller-supplied
  multiplier on expected goals (`--home-availability 0.92`). No free
  historical dataset exists to validate it, so it is labelled
  unvalidated rather than fitted to nothing.
- Betting ROIs remain small-sample noise in both directions. Still
  no proven edge; the model is closer to the market than it was.

## Audit addendum (2026-12-18, two adversarial reviews)

Two independent reviewers attacked this implementation against the
guide's 17 principles. They were right on the points that matter, and
the record is corrected here rather than quietly edited above:

- The "holdout" 2025-27 was evaluated under four configurations in
  round 1 and again for xG weights in round 2. It is validation
  data, not a holdout. Any future claim needs a fresh untouched
  period. The heading above saying "looked at once" was wrong.
- Trial count: 60 grid variants plus per-season runs, entry-book
  variants, holdout configs, and round 2 sweeps is 90+ trials. The
  Bonferroni t bar at 90 trials is about 3.27. Nothing in this
  report is near it.
- "Model Brier" was blended Brier. Pure model Brier on tuning data
  is 0.5712; blended 0.5599; market 0.5587. The model is not as
  close to the market as the headline suggested.
- The gate charged no spread in the football path. With the
  overround-implied half-spread charged, tuning gated bets fall
  from 27 to 8 and all 8 lost (-100% ROI, CLV vs fair close -0.5c,
  t -0.92). Validation-period bets fall from 14 to 6 with CLV
  -2.2c (t -2.88). The earlier positive ROIs were an artifact of a
  gate with placeholder costs.
- CLV is now measured against the fair closing probability with
  overround removed, with t and n printed.
- Entry prices are average-book odds: no single book offers them,
  so even these numbers are an upper bound, not executable ROI.

Fixes shipped with this addendum: evidence level is never hardcoded
(default win-rate, profit requires profit, level 4 requires level 3
and the Bonferroni bar), fees default nonzero outside bookmaker
paths, spread charged from overround, CLI input validation, Kelly
sized on model-error-shrunk probabilities, trial log appended by
backtest and scan, strategy check wired with real thresholds, bias
buckets and bootstrap and deflated Sharpe in grade output, scanner
arb charged fees with depth and completeness gates, bias signals
observe-only, walk-forward sorted with same-day batching, all
forecasts journalable, not only bets taken.

## Round 3 addendum (2026-12-19)

Round-2 re-audit found the awards layer still gameable and one
regression. Fixed: evidence profit is stake-weighted money after
fees (a journal losing 9,961 units had graded edge-over-price; it
now grades win-rate), bootstrap and Sharpe take per-unit returns,
evidence is earned from a graded journal via --evidence-journal
(the assertable --evidence flag is gone), grade and strategy-check
read the trial log, validation covers asks, odds, journal fields,
dates and model names, scanner residual is observe-only, crossed
books refused, arb annualized in the signal, resolved sets grade
at payoff, one position per market.

Gate convention corrected: edge against the ask already contains
the spread, so charging half-spread again double-counted it and
selected only extreme disagreements. The gate now charges fee plus
model error against ask-edge, the same charge the guide expresses
against the mid. Under the single-charge gate: tuning 27 bets,
+21.3% ROI, CLV cost-inclusive -0.8c (t -1.66), timing-only +0.2c;
validation 14 bets, +120.9% ROI, CLV cost-inclusive -2.1c
(t -4.20), timing-only -0.8c. Samples remain far below the roughly
1,200 trades a 3c edge needs; verdict unchanged, no proven edge.
