# Edgewise

A statistics-first prediction market and football trading model in Rust,
built rule by rule from *How to Use Statistics to Win on Prediction
Markets* (@jasperbellx). Zero dependencies, one static binary.

The loop, from section 16 of the guide:

```
Price -> Probability -> Edge -> Evidence -> Size
              ^                        |
              +---- update after every result
```

**Paper trading only.** Nothing here places a real bet. The decision
engine produces gated order intents with reasons; the shipped venue is
a paper venue with full accounting. A live venue (Polymarket, Kalshi,
an exchange, a bookmaker API) plugs in behind the `Venue` trait in
`src/trade.rs` once the evidence earns it. Section 17: if your evidence
is weak, do not size up.

## Run it

```sh
cargo build --release
./target/release/edgewise demo

# Prediction market: remove the overround, then gated decisions
./target/release/edgewise market --asks 0.40,0.35,0.30 --model 0.48,0.30,0.22 --bankroll 1000

# Football: fit on results, price a fixture, compare with book odds
./target/release/edgewise football --results data/sample_results.csv \
  --home Alpha --away Hotel --odds 1.45,4.20,7.50 --bankroll 1000

# In-play probabilities
./target/release/edgewise live --results data/sample_results.csv \
  --home Alpha --away Bravo --minute 60 --score 1-0 --reds 1-0

# Walk-forward backtest (predicts each match from prior matches only)
./target/release/edgewise backtest --results data/sample_results.csv

# BTC 15 minute digital option (guide section 15)
./target/release/edgewise btc --spot 100100 --strike 100000 --vol 0.50 --minutes 5 --ask 0.65

# Scan Polymarket for stale and mispriced markets (paper only),
# then grade the journaled signals against current prices
./target/release/edgewise scan --journal signals.csv
./target/release/edgewise scan-grade --journal signals.csv

# Grade a forecast journal, simulate variance
./target/release/edgewise grade --journal journal.csv
./target/release/edgewise simulate --win-p 0.55 --price 0.50 --stake 0.02 --bets 500
```

`data/sample_results.csv` is a synthetic 8-team league (56 matches,
invented teams, book odds generated from the true probabilities plus a
5% overround). It exists so the commands run out of the box. It proves
nothing about real football, and the backtest on it honestly shows the
market beating the model, which is the usual result.

## Your own football data

CSV with a header row:

```
date,home,away,home_goals,away_goals,odds_home,odds_draw,odds_away,closing_home,closing_draw,closing_away
2026-01-01,Arsenal,Chelsea,2,1,2.10,3.40,3.60,2.00,3.50,3.80
```

Odds columns are optional. Closing odds enable CLV in the backtest.
Free historical results with odds are available from football-data.co.uk.

## Every guide rule, in code

| Guide | Rule | Where |
|---|---|---|
| 01 Price is a probability | Ask to buy, bid to sell, mid is the market view | `market::Quote` |
| 02 Remove the overround | Proportional and power removal, arbitrage check | `market::fair_probabilities`, `fair_probabilities_power`, `arbitrage_profit` |
| 03 Edge and expected value | Trade only when edge beats fee + half spread + model error | `market::trade_gate` |
| 04 Base rate | Bayes in log odds, Beta shrinkage (7/10 reads 64.3%) | `prob::bayes_update`, `prob::BetaPrior` |
| 05 Grade your forecasts | Brier, log loss, skill vs market, calibration bins | `grade::brier`, `log_loss`, `calibration` |
| 06 Favorite-longshot bias | Outcome minus price by price bucket, with intervals | `grade::favorite_longshot` |
| 07 How many trades | t statistic, trades needed (1c edge: about 11,000) | `grade::t_stat`, `trades_needed`, `years_to_prove` |
| 08 Many tests fool you | Trial log, Bonferroni bar, deflated Sharpe | `journal::TrialLog`, `grade::bonferroni_t`, `deflated_sharpe` |
| 09 Closing line value | CLV average and t | `grade::clv` |
| 10 Variance | Monte Carlo paths, bootstrap of your own returns | `sim::monte_carlo`, `sim::bootstrap` |
| 11 Size with Kelly | YES, NO and decimal-odds Kelly, after fees | `market::kelly_yes`, `kelly_no`, `kelly_decimal_odds` |
| 12 Fraction of Kelly | Quarter Kelly default, per-trade and per-theme caps | `market::RiskConfig`, `sim::log_growth` |
| 13 Time costs money | Annualized return ranking | `market::annualized_return`, `trade::rank_by_annualized` |
| 14 The 95 cent trader | Win rate 95%, edge exactly 0, pinned as a test | `grade` tests |
| 15 BTC 15 minute market | Digital option P(up) = N(d2) | `btc::prob_up` |
| 16 One-page check | Five checks, verdict | `journal::strategy_check` |
| 17 Levels of evidence | Win rate, profit, edge t>3, CLV out-of-sample; sizing scales with it | `grade::Evidence` |

The guide's worked numbers are pinned as unit tests: the overround
table, the Kelly table, trades-needed table, Brier/log-loss table, the
CLV t of 4.9, the BTC 74% and 9c edge, and the variance simulation
(median 2.46x, 5th percentile 1.20x). `cargo test` runs 45 tests.

## The football model

- **Base rates first.** League home and away scoring rates, shrunk
  toward typical values until the data earns its say.
- **Attack and defence strengths** from xG when the data carries it
  (goals as fallback), each shrunk toward league average by 5 prior
  matches, so one 5-0 win does not make a team elite. xG improved
  Brier monotonically in the EPL backtest.
- **Expected goals** per side, then a Poisson score matrix with the
  Dixon-Coles low-score correction. 1X2, over/under 2.5, BTTS and
  correct score all read off the same matrix, so they never contradict
  each other.
- **Elo ratings** with home advantage and a goal-difference multiplier,
  as a second opinion.
- **Blend toward the market.** Raw model probabilities are blended with
  the bookmaker's fair probabilities (25% model by default). The market
  is a good first guess; a goals model that disagrees wildly with it is
  usually the one that is wrong. The EPL backtest in BACKTEST.md showed
  50% was overconfident in every calibration bin. Raise the model
  weight only with out-of-sample evidence.
- **In-play:** remaining expected goals scale with time left, red cards
  adjust both rates. Those multipliers are approximations.
- **Context:** rest days (computed from match dates in backtests) and
  squad availability multipliers for lineups and injuries
  (`--home-availability 0.92`). Rest showed no measurable effect in
  the EPL data, so its coefficient defaults to 0; availability is
  unvalidated because no free historical dataset exists.
- **Dixon-Coles MLE** (`--model dixon-coles`): joint maximum-likelihood
  fit of attack, defence, home advantage and rho with time decay and
  an optional xG pseudo-likelihood. It did not beat the strengths
  model on EPL data, so it is not the default.
- **Backtest is walk-forward:** every match is predicted from prior
  matches only, graded against the base rate and the market, with
  simulated bets only where the gate passes.

## Polymarket paper scanner

`edgewise scan` reads the public Gamma API (via curl, since
zero-dependency Rust has no TLS) and flags, without placing orders:

- **Neg-risk arbitrage**: selling every YES leg when bids sum above 1
  locks a profit whoever wins. Buying every leg below 1 only locks
  when an "Other" outcome makes the set exhaustive; otherwise the
  gap is reported as the implied price of an unlisted winner, which
  is a view, not an arb. Fees and capital lockup time still apply.
- **Wide spreads**: market-making candidates, half-spread per fill
  before adverse selection.
- **Stale books**: last trade outside the book, or mid unchanged
  since the previous scan despite volume (state file).
- **Longshot and favorite buckets**: extreme prices where the
  favorite-longshot bias lives. Candidates for measurement; the bias
  must be fitted on resolved markets before sizing anything.

Signals journal to CSV with structured entry prices (bid, ask, mid;
sums across legs for set signals) and the hypothesised direction.
`edgewise scan-grade --journal signals.csv` re-fetches each market or
event, drops repeat sightings of the same signal, and reports per-kind
mean move versus entry, mark-to-market until resolution, payoff after with its t statistic, or realised payoff once
a market has resolved. Wide-spread and stale-book signals make no
directional claim, so they are counted, not graded. Signals that
cannot be re-fetched are counted as missing, never as zero.

## Honest limits

- Beating a bookmaker's closing line with a goals model is hard; the
  sample backtest shows the market ahead, and real markets are sharper
  than the synthetic one. The value here is discipline: fair prices,
  gated edges, fractional Kelly, and grading that tries not to flatter you.
- Strengths decay at 0.997 per match so old squads fade. See
  BACKTEST.md for the real-data verdict: close to the market on
  Brier, no proven betting edge. xG strengths, rest days and
  availability multipliers are in; availability is unvalidated (no
  free historical lineup data), and motivation is not modelled.
- One league at a time; strengths are not comparable across leagues.
- Model error defaults to 3 points. If your true error is larger, the
  gate is too kind. Measure it from the journal calibration and set
  `--model-error` to match.
- Annualized returns on short horizons explode arithmetically; the CLI
  caps the display at 999%. Rank with it, do not believe it as a forecast.

## Layout

```
src/prob.rs      Bayes, shrinkage, normal CDF and quantile
src/market.rs    quotes, overround, edge gate, Kelly, risk caps
src/grade.rs     Brier, calibration, bias, t, CLV, evidence
src/sim.rs       Monte Carlo, bootstrap, Kelly growth curve
src/football.rs  Elo, xG strengths, context, score matrix, live, CSV
src/dixon_coles.rs  maximum-likelihood Dixon-Coles fit
src/btc.rs       digital option
src/trade.rs     decision engine, paper venue, Venue trait
src/polymarket.rs  Polymarket paper scanner and signal grading
src/journal.rs   forecast journal, strategy check, backtest
src/main.rs      CLI
```

Not financial advice. Paper trade until the journal, the CLV and the
holdout all say otherwise, and even then size at a fraction of Kelly.
