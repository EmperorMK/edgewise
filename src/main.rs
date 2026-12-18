//! Edgewise CLI. Paper trading only; see README.md.

use edgewise::dixon_coles::{DcConfig, DcModel};
use edgewise::football::{blend_with_market, parse_results_csv, FootballModel, MatchContext};
use edgewise::grade::{bonferroni_t, deflated_sharpe, favorite_longshot, Evidence};
use edgewise::journal::{
    football_backtest_config, grade_journal_trials, journal_from_csv, journal_to_csv,
    strategy_check, BacktestConfig, FootballModelKind, TrialLog,
};
use edgewise::market::{
    arbitrage_profit, decimal_odds_to_prob, fair_probabilities, fair_probabilities_power,
    overround, prob_to_decimal_odds, Quote, RiskConfig,
};
use edgewise::polymarket::{
    dedupe_journal, fetch, grade_signals, grade_summary, market_signals, neg_risk_signals,
    parse_event_markets, parse_event_markets_all, parse_markets, parse_signal_journal,
    signals_to_csv, GradeReference, PolyMarket, ScanConfig, Signal,
};
use edgewise::trade::{evaluate, rank_by_annualized, Action, Candidate};
use std::collections::HashMap;
use std::process::exit;

fn flags(args: &[String]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(key) = args[i].strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                map.insert(key.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                map.insert(key.to_string(), "true".to_string());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    map
}

fn num(f: &HashMap<String, String>, key: &str, default: f64) -> f64 {
    f.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn list(f: &HashMap<String, String>, key: &str) -> Vec<f64> {
    match f.get(key) {
        None => Vec::new(),
        Some(v) => v
            .split(',')
            .map(|s| {
                s.trim().parse::<f64>().unwrap_or_else(|_| {
                    eprintln!("--{key} has a non-numeric entry: {s}");
                    exit(2);
                })
            })
            .collect(),
    }
}

const KNOWN_FLAGS: &[&str] = &[
    "asks",
    "model",
    "bankroll",
    "kelly-fraction",
    "max-trade",
    "max-theme",
    "model-error",
    "fee",
    "min-net-edge",
    "spread",
    "days",
    "evidence",
    "results",
    "home",
    "away",
    "odds",
    "blend",
    "xg-weight",
    "home-rest",
    "away-rest",
    "home-availability",
    "away-availability",
    "rest-coef",
    "half-life",
    "dc-xg-weight",
    "dc-ridge",
    "minute",
    "score",
    "reds",
    "min-train",
    "decay",
    "journal-out",
    "dc-refit",
    "spot",
    "strike",
    "vol",
    "minutes",
    "ask",
    "journal",
    "out-of-sample",
    "trials",
    "win-p",
    "price",
    "stake",
    "bets",
    "paths",
    "seed",
    "limit",
    "min-spread",
    "min-liquidity",
    "state",
    "file",
    "trial-log",
    "forecasts-out",
];

fn validate_flags(f: &HashMap<String, String>) {
    for key in f.keys() {
        if !KNOWN_FLAGS.contains(&key.as_str()) {
            eprintln!(
                "unknown flag --{key}; refusing to guess (a typo here silently changes the gate)"
            );
            exit(2);
        }
    }
    let range = |key: &str, lo: f64, hi: f64| {
        if let Some(v) = f.get(key) {
            match v.parse::<f64>() {
                Ok(x) if (lo..=hi).contains(&x) => {}
                _ => {
                    eprintln!("--{key} must be a number in [{lo}, {hi}], got {v}");
                    exit(2);
                }
            }
        }
    };
    range("model-error", 0.0, 0.5);
    range("fee", 0.0, 0.5);
    range("kelly-fraction", 0.01, 1.0);
    range("max-trade", 0.0, 1.0);
    range("max-theme", 0.0, 1.0);
    range("blend", 0.0, 1.0);
    range("xg-weight", 0.0, 1.0);
    range("dc-xg-weight", 0.0, 1.0);
    range("spread", 0.0, 1.0);
    range("home-availability", 0.1, 1.5);
    range("away-availability", 0.1, 1.5);
    range("rest-coef", -0.1, 0.1);
    range("bankroll", 1.0, 1e12);
    range("days", 0.01, 3650.0);
    range("ask", 0.001, 0.999);
    range("vol", 0.001, 5.0);
    range("minutes", 0.01, 100000.0);
    range("decay", 0.9, 1.0);
    range("min-train", 0.0, 100000.0);
    range("trials", 1.0, 1000000.0);
    range("win-p", 0.0, 1.0);
    range("price", 0.001, 0.999);
    range("stake", 0.0001, 1.0);
    range("limit", 1.0, 10000.0);
    range("min-liquidity", 0.0, 1e12);
    range("min-net-edge", 0.0, 0.5);
    range("spot", 0.01, 1e12);
    range("strike", 0.01, 1e12);
    if let Some(m) = f.get("model") {
        if m.contains(',') {
            // probability list, validated in cmd_market
        } else if m != "strengths" && m != "dixon-coles" {
            eprintln!("--model must be strengths or dixon-coles, got {m}");
            exit(2);
        }
    }
}

/// Evidence is earned from a graded journal, never asserted by flag.
/// --evidence-journal grades that journal (stake-weighted profit,
/// trial log bar) and sizes at the level it actually earned.
fn evidence_from(f: &HashMap<String, String>) -> Evidence {
    if f.contains_key("evidence") {
        eprintln!(
            "--evidence no longer asserts a level; pass --evidence-journal journal.csv so the level is earned from graded trades"
        );
        exit(2);
    }
    match f.get("evidence-journal") {
        None => Evidence::WinRate,
        Some(path) => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("cannot read evidence journal {path}: {e}");
                exit(2);
            });
            let entries = journal_from_csv(&text).unwrap_or_else(|e| {
                eprintln!("bad evidence journal: {e}");
                exit(2);
            });
            let trials = trials_from(f);
            grade_journal_trials(&entries, false, trials).evidence
        }
    }
}

/// Trial count from the log the backtest and scan append to, so the
/// judging commands apply the same bar the exploring commands wrote.
fn trials_from(f: &HashMap<String, String>) -> usize {
    let path = f
        .get("trial-log")
        .cloned()
        .unwrap_or_else(|| "trials.csv".into());
    let logged = TrialLog::load(&path).count();
    let flagged = num(f, "trials", 0.0) as usize;
    logged.max(flagged).max(1)
}

/// Append this run to the trial log (section 08) and return the count.
fn record_trial(f: &HashMap<String, String>, label: &str) -> usize {
    let path = f
        .get("trial-log")
        .cloned()
        .unwrap_or_else(|| "trials.csv".into());
    let mut log = TrialLog::load(&path);
    log.record(label);
    log.save(&path);
    log.count()
}

fn pct(p: f64) -> String {
    format!("{:.1}%", p * 100.0)
}

fn usage() {
    println!(
        "edgewise: statistics-first prediction market and football model (paper only)\n\n\
         Commands:\n\
         \x20 demo\n\
         \x20 market   --asks 0.40,0.35,0.30 [--model 0.48,0.30,0.22] [--bankroll 1000]\n\
         \x20 football --results data.csv --home Arsenal --away Chelsea [--odds 2.10,3.40,3.60] [--bankroll 1000] [--blend 0.25]\n\
         \x20          [--model strengths|dixon-coles] [--xg-weight 1.0] [--home-rest 3] [--away-rest 7]\n\
         \x20          [--home-availability 0.92] [--away-availability 1.0] [--rest-coef 0.0]\n\
         \x20 live     --results data.csv --home Arsenal --away Chelsea --minute 60 --score 1-0 [--reds 0-1]\n\
         \x20 backtest --results data.csv [--min-train 30] [--blend 0.25] [--decay 0.997] [--journal-out journal.csv]\n\
         \x20          [--model strengths|dixon-coles] [--xg-weight 1.0] [--rest-coef 0.0] [--half-life 365]\n\
         \x20 btc      --spot 100100 --strike 100000 --vol 0.50 --minutes 5 [--ask 0.65]\n\
         \x20 grade    --journal journal.csv [--out-of-sample]\n\
         \x20 simulate --win-p 0.55 --price 0.50 --stake 0.02 --bets 500\n\
         \x20 scan     [--limit 500] [--journal signals.csv] [--state scan_state.csv]\n\
         \x20 scan-grade --journal signals.csv\n\
         \x20 strategy-check --journal journal.csv [--trials N]\n\n\
         Shared risk flags: --kelly-fraction 0.25 --max-trade 0.05 --max-theme 0.15\n\
         \x20 --model-error 0.03 --fee 0.01 --days 30 --evidence win-rate"
    );
}

fn risk_from(f: &HashMap<String, String>) -> RiskConfig {
    let d = RiskConfig::default();
    RiskConfig {
        kelly_fraction: num(f, "kelly-fraction", d.kelly_fraction),
        max_trade_frac: num(f, "max-trade", d.max_trade_frac),
        max_theme_frac: num(f, "max-theme", d.max_theme_frac),
        model_error: num(f, "model-error", d.model_error),
        fee: num(f, "fee", d.fee),
        min_net_edge: num(f, "min-net-edge", 0.0),
    }
}

fn print_decision(label: &str, d: &edgewise::trade::Decision) {
    let action = match d.action {
        Action::BuyYes => "BUY",
        Action::BuyNo => "BUY NO",
        Action::Pass => "PASS",
    };
    println!(
        "  {label:<10} {action:<7} model {} vs price {:.3} | edge {:+.1}c net {:+.1}c | full Kelly {} | stake {:.2} | ann. {:+.0}%",
        pct(d.model_p),
        d.price,
        d.raw_edge * 100.0,
        d.net_edge * 100.0,
        pct(d.full_kelly),
        d.stake,
        (d.annualized * 100.0).min(999.0)
    );
    for reason in &d.reasons {
        println!("             {reason}");
    }
}

fn cmd_market(f: &HashMap<String, String>) {
    let asks = list(f, "asks");
    if asks.iter().any(|a| *a <= 0.0 || *a >= 1.0) {
        eprintln!("--asks must each be in (0, 1)");
        exit(2);
    }
    if asks.len() < 2 {
        eprintln!("market needs --asks with at least two prices, e.g. --asks 0.40,0.35,0.30");
        exit(2);
    }
    let fair = fair_probabilities(&asks);
    let power = fair_probabilities_power(&asks);
    println!(
        "Overround: {:+.1}c (asks sum to {:.3})",
        overround(&asks) * 100.0,
        asks.iter().sum::<f64>()
    );
    for (i, ask) in asks.iter().enumerate() {
        println!(
            "  outcome {}: ask {:.3} | fair {} (proportional) | fair {} (power)",
            i + 1,
            ask,
            pct(fair[i]),
            pct(power[i])
        );
    }
    if let Some(profit) = arbitrage_profit(&asks, num(f, "fee", 0.01)) {
        println!(
            "Arbitrage: buying every YES locks in {:.1}c per set after the fee assumption, before depth checks.",
            profit * 100.0
        );
    }
    let model = list(f, "model");
    if model.len() == asks.len() && !model.is_empty() {
        let sum: f64 = model.iter().sum();
        if model.iter().any(|p| *p <= 0.0 || *p >= 1.0) || (sum - 1.0).abs() > 0.02 {
            eprintln!(
                "--model probabilities must each be in (0, 1) and sum to 1, got sum {sum:.3}"
            );
            exit(2);
        }
        let bankroll = num(f, "bankroll", 1000.0);
        let risk = risk_from(f);
        let spread = num(f, "spread", 0.02);
        let evidence = evidence_from(f);
        println!(
            "Decisions (bankroll {bankroll:.0}, evidence assumed: {}, spread assumed {:.1}c unless you pass --spread from a real book, paper):",
            evidence.label(),
            spread * 100.0
        );
        let mut theme_exposure = 0.0;
        let mut decisions = Vec::new();
        for (i, (p, ask)) in model.iter().zip(asks.iter()).enumerate() {
            let candidate = Candidate {
                market_id: format!("market-{}", i + 1),
                theme: "market".into(),
                outcome: format!("outcome {}", i + 1),
                model_p: *p,
                quote: Quote::new((ask - spread).max(0.0), *ask),
                days_to_resolution: num(f, "days", 30.0),
                allow_no: asks.len() == 2,
            };
            let d = evaluate(&candidate, bankroll, &risk, evidence, theme_exposure);
            theme_exposure += d.stake / bankroll;
            decisions.push((i + 1, d));
        }
        // One position per market: mirrored outcomes are the same
        // exposure, not two trades.
        let best_idx = decisions
            .iter()
            .enumerate()
            .filter(|(_, (_, d))| d.action != Action::Pass)
            .max_by(|a, b| a.1 .1.net_edge.partial_cmp(&b.1 .1.net_edge).unwrap())
            .map(|(i, _)| i);
        for (i, (_, d)) in decisions.iter_mut().enumerate() {
            if Some(i) != best_idx && d.action != Action::Pass {
                d.action = Action::Pass;
                d.stake = 0.0;
                d.reasons.push(
                    "same market exposure as the chosen side; one position per market".into(),
                );
            }
        }
        let mut ranked: Vec<_> = decisions.iter().map(|(_, d)| d.clone()).collect();
        rank_by_annualized(&mut ranked);
        for (i, d) in &decisions {
            print_decision(&format!("outcome {i}"), d);
        }
        if let Some(best) = ranked.iter().find(|d| d.action != Action::Pass) {
            println!(
                "Best by annualized return (section 13): {} at {:+.0}% capped display",
                best.outcome,
                (best.annualized * 100.0).min(999.0)
            );
        }
    } else {
        println!("Add --model p1,p2,... with your probabilities to get gated decisions.");
        println!("Rule: if you cannot name X and give a reason, you do not have a trade yet.");
    }
}

fn load_results(f: &HashMap<String, String>) -> Vec<edgewise::football::MatchResult> {
    let path = match f.get("results") {
        Some(p) => p.clone(),
        None => {
            eprintln!("needs --results path/to/results.csv");
            exit(2);
        }
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    parse_results_csv(&text).unwrap_or_else(|e| {
        eprintln!("bad results csv: {e}");
        exit(2);
    })
}

fn cmd_football(f: &HashMap<String, String>) {
    let results = load_results(f);
    let mut model = FootballModel::default();
    model.xg_weight = num(f, "xg-weight", 1.0);
    for r in &results {
        model.update(r);
    }
    let home = f.get("home").cloned().unwrap_or_else(|| "Home".into());
    let away = f.get("away").cloned().unwrap_or_else(|| "Away".into());
    let context = MatchContext {
        home_rest_days: f.get("home-rest").and_then(|v| v.parse().ok()),
        away_rest_days: f.get("away-rest").and_then(|v| v.parse().ok()),
        home_availability: num(f, "home-availability", 1.0),
        away_availability: num(f, "away-availability", 1.0),
        rest_coef: num(f, "rest-coef", 0.0),
    };
    let use_dc = f.get("model").map(|m| m == "dixon-coles").unwrap_or(false);
    let (lh, la, markets) = if use_dc {
        let dc = DcModel::fit(
            &results,
            &DcConfig {
                half_life_days: num(f, "half-life", 365.0),
                xg_weight: num(f, "dc-xg-weight", 0.0),
                ridge: num(f, "dc-ridge", 0.001),
                ..DcConfig::default()
            },
        );
        println!(
            "Dixon-Coles MLE fit: {} matches, home advantage {:.2}x, rho {:.3}, log-likelihood per match {:.3}",
            dc.matches_fitted,
            dc.home_adv.exp(),
            dc.rho,
            dc.log_likelihood
        );
        let (lh, la) = dc.expected_goals(&home, &away);
        let (lh, la) = context.adjust(lh, la);
        (lh, la, dc.markets_context(&home, &away, &context))
    } else {
        let (lh, la) = model.expected_goals(&home, &away);
        let (lh, la) = context.adjust(lh, la);
        (lh, la, model.markets_context(&home, &away, &context))
    };
    println!(
        "{home} vs {away} | fitted on {} matches | Elo {:.0} vs {:.0} (home expectancy {})",
        model.matches_seen,
        model.elo(&home),
        model.elo(&away),
        pct(model.elo_expectancy(&home, &away))
    );
    println!(
        "Expected goals: {home} {lh:.2}, {away} {la:.2} | attack {:.2}/{:.2}, defence weakness {:.2}/{:.2}",
        model.attack(&home),
        model.attack(&away),
        model.defence_weakness(&home),
        model.defence_weakness(&away)
    );
    println!(
        "Model 1X2: home {} draw {} away {} | fair odds {:.2} / {:.2} / {:.2}",
        pct(markets.home_win),
        pct(markets.draw),
        pct(markets.away_win),
        prob_to_decimal_odds(markets.home_win),
        prob_to_decimal_odds(markets.draw),
        prob_to_decimal_odds(markets.away_win)
    );
    println!(
        "Over 2.5 {} | Under 2.5 {} | BTTS yes {}",
        pct(markets.over_2_5),
        pct(markets.under_2_5),
        pct(markets.btts_yes)
    );
    let scores: Vec<String> = markets
        .top_scores
        .iter()
        .map(|((h, a), p)| format!("{h}-{a} {}", pct(*p)))
        .collect();
    println!("Top scorelines: {}", scores.join(", "));

    let odds = list(f, "odds");
    if odds.iter().any(|o| *o <= 1.0) {
        eprintln!("--odds are decimal and must each exceed 1");
        exit(2);
    }
    if odds.len() == 3 {
        let raw: Vec<f64> = odds.iter().map(|o| decimal_odds_to_prob(*o)).collect();
        let fair = fair_probabilities(&raw);
        let blend_weight = num(f, "blend", 0.25);
        let blended = blend_with_market(&markets.one_x_two(), &fair, blend_weight);
        println!(
            "Book overround {:+.1}c | market fair: {} / {} / {}",
            overround(&raw) * 100.0,
            pct(fair[0]),
            pct(fair[1]),
            pct(fair[2])
        );
        println!(
            "Blended model ({}% model, {}% market): {} / {} / {}",
            blend_weight * 100.0,
            (1.0 - blend_weight) * 100.0,
            pct(blended[0]),
            pct(blended[1]),
            pct(blended[2])
        );
        let bankroll = num(f, "bankroll", 1000.0);
        let mut risk = risk_from(f);
        if !f.contains_key("fee") {
            risk.fee = 0.0; // bookmaker margin is already in the price
        }
        let evidence = evidence_from(f);
        let labels = ["home", "draw", "away"];
        println!(
            "Decisions (bankroll {bankroll:.0}, evidence assumed: {}, paper):",
            evidence.label()
        );
        let mut theme_exposure = 0.0;
        for k in 0..3 {
            let price = raw[k];
            let candidate = Candidate {
                market_id: format!("{home}-vs-{away}"),
                theme: format!("{home} vs {away}"),
                outcome: labels[k].into(),
                model_p: blended[k],
                // Bid implied by the overround: fair is the mid, so
                // half-spread is price minus fair. The gate charges it.
                quote: Quote::new((2.0 * fair[k] - price).max(0.001), price),
                days_to_resolution: num(f, "days", 3.0),
                allow_no: false, // a bookmaker only lets you back an outcome
            };
            let d = evaluate(&candidate, bankroll, &risk, evidence, theme_exposure);
            theme_exposure += d.stake / bankroll;
            print_decision(labels[k], &d);
        }
    } else {
        println!("Add --odds home,draw,away (decimal) for overround removal and gated decisions.");
    }
}

fn cmd_live(f: &HashMap<String, String>) {
    let results = load_results(f);
    let model = FootballModel::fit(&results);
    let home = f.get("home").cloned().unwrap_or_else(|| "Home".into());
    let away = f.get("away").cloned().unwrap_or_else(|| "Away".into());
    let minute = num(f, "minute", 0.0);
    let score = f.get("score").cloned().unwrap_or_else(|| "0-0".into());
    let mut parts = score
        .split('-')
        .filter_map(|s| s.trim().parse::<u32>().ok());
    let (hs, as_) = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    let reds = f.get("reds").cloned().unwrap_or_else(|| "0-0".into());
    let mut rparts = reds.split('-').filter_map(|s| s.trim().parse::<u32>().ok());
    let (hr, ar) = (rparts.next().unwrap_or(0), rparts.next().unwrap_or(0));
    let m = model.live_markets(&home, &away, minute, hs, as_, hr, ar);
    println!("{home} {hs}-{as_} {away}, minute {minute:.0}, reds {hr}-{ar}");
    println!(
        "Live 1X2: home {} draw {} away {} | Over 2.5 {} | BTTS yes {}",
        pct(m.home_win),
        pct(m.draw),
        pct(m.away_win),
        pct(m.over_2_5),
        pct(m.btts_yes)
    );
}

fn cmd_backtest(f: &HashMap<String, String>) {
    let results = load_results(f);
    let risk = risk_from(f);
    let config = BacktestConfig {
        blend_weight: num(f, "blend", 0.25),
        decay_per_match: num(f, "decay", 0.997),
        xg_weight: num(f, "xg-weight", 1.0),
        rest_coef: num(f, "rest-coef", 0.0),
        kind: if f.get("model").map(|m| m == "dixon-coles").unwrap_or(false) {
            FootballModelKind::DixonColes
        } else {
            FootballModelKind::Strengths
        },
        dc: DcConfig {
            half_life_days: num(f, "half-life", 365.0),
            xg_weight: num(f, "dc-xg-weight", 0.0),
            ridge: num(f, "dc-ridge", 0.001),
            ..DcConfig::default()
        },
        dc_refit_every: num(f, "dc-refit", 100.0) as usize,
    };
    let mut risk = risk;
    if !f.contains_key("fee") {
        risk.fee = 0.0; // margin is in the odds; spread charged via overround
    }
    let trials = record_trial(
        f,
        &format!(
            "backtest blend={} decay={} xg={}",
            config.blend_weight, config.decay_per_match, config.xg_weight
        ),
    );
    let report =
        football_backtest_config(&results, num(f, "min-train", 30.0) as usize, &risk, &config);
    println!(
        "Trial {} recorded; Bonferroni t bar at this count: {:.2}",
        trials,
        bonferroni_t(trials)
    );
    if let Some(path) = f.get("journal-out") {
        match std::fs::write(path, journal_to_csv(&report.journal)) {
            Ok(()) => println!("Journal written to {path} ({} bets)", report.bets),
            Err(e) => eprintln!("cannot write journal to {path}: {e}"),
        }
    }
    println!(
        "Walk-forward backtest: {} matches predicted from prior matches only",
        report.predicted
    );
    println!(
        "Pure model Brier:   {:.4} (lower is better)",
        report.pure_model_brier_1x2
    );
    println!(
        "Blended Brier:      {:.4} ({}% model, rest market; not the model's own score)",
        report.model_brier_1x2,
        config.blend_weight * 100.0
    );
    println!("Base rate Brier:    {:.4}", report.base_rate_brier_1x2);
    match report.market_brier_1x2 {
        Some(m) => println!("Market fair Brier:  {m:.4}"),
        None => println!("Market fair Brier:  no odds columns in the data"),
    }
    println!(
        "Gated bets taken: {} | profit staking 1 unit each: {:+.2} units | ROI {:+.1}% | win rate {} | avg odds {:.2}",
        report.bets,
        report.bet_profit_per_unit,
        report.roi() * 100.0,
        pct(report.bet_win_rate()),
        report.avg_entry_odds()
    );
    let by = report.by_outcome();
    println!(
        "By outcome: home {} bets {:+.1}u | draw {} bets {:+.1}u | away {} bets {:+.1}u",
        by[0].0, by[0].1, by[1].0, by[1].1, by[2].0, by[2].1
    );
    match (report.avg_clv, report.clv_t) {
        (Some(c), Some(t)) => println!(
            "CLV cost-inclusive (fair close - entry ask): {:+.3} (t {t:.2}, n {}); timing only (fair close - fair entry): {:+.3}",
            c,
            report.bets,
            report.avg_clv_timing.unwrap_or(0.0)
        ),
        _ => println!("Average CLV: no closing odds in the data"),
    }
    if let Some(path) = f.get("forecasts-out") {
        match std::fs::write(path, journal_to_csv(&report.all_forecasts)) {
            Ok(()) => println!(
                "All forecasts journaled to {path} ({} rows)",
                report.all_forecasts.len()
            ),
            Err(e) => eprintln!("cannot write forecasts to {path}: {e}"),
        }
    }
    println!("Note: a short backtest is weak evidence. Section 07: a 3c edge needs about 1,200 trades to prove.");
}

fn cmd_btc(f: &HashMap<String, String>) {
    let r = edgewise::btc::prob_up(
        num(f, "spot", 100_100.0),
        num(f, "strike", 100_000.0),
        num(f, "vol", 0.50),
        num(f, "minutes", 5.0),
    );
    println!(
        "P(up) = {} (d2 {:.2}, sigma sqrt tau {:.4}%)",
        pct(r.prob_up),
        r.d2,
        r.sigma_sqrt_tau * 100.0
    );
    if let Some(ask) = f.get("ask").and_then(|v| v.parse::<f64>().ok()) {
        let risk = risk_from(f);
        let candidate = Candidate {
            market_id: "btc-15m".into(),
            theme: "btc-15m".into(),
            outcome: "up".into(),
            model_p: r.prob_up,
            quote: Quote::new((ask - num(f, "spread", 0.02)).max(0.0), ask),
            days_to_resolution: num(f, "minutes", 5.0) / 1440.0,
            allow_no: true,
        };
        println!(
            "Spread assumed {:.1}c, evidence assumed: {}",
            num(f, "spread", 0.02) * 100.0,
            evidence_from(f).label()
        );
        let d = evaluate(
            &candidate,
            num(f, "bankroll", 1000.0),
            &risk,
            evidence_from(f),
            0.0,
        );
        print_decision("up", &d);
        println!("Warning: the model breaks when prices jump, data is late, or the oracle uses a different price source.");
    }
}

fn cmd_grade(f: &HashMap<String, String>) {
    let path = match f.get("journal") {
        Some(p) => p.clone(),
        None => {
            eprintln!("needs --journal path/to/journal.csv");
            exit(2);
        }
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    let entries = journal_from_csv(&text).unwrap_or_else(|e| {
        eprintln!("bad journal: {e}");
        exit(2);
    });
    let trials = trials_from(f);
    let report = grade_journal_trials(&entries, f.contains_key("out-of-sample"), trials);
    if f.contains_key("out-of-sample") {
        println!("Note: out-of-sample is your assertion; level 4 also requires t above the Bonferroni bar and positive CLV.");
    }
    println!(
        "Trials counted: {trials}; Bonferroni t bar {:.2}",
        bonferroni_t(trials.max(1))
    );
    println!("Settled forecasts: {}", report.settled);
    println!(
        "Win rate {} (weakest evidence, meaningless without the price)",
        pct(report.win_rate)
    );
    println!("Profit: {:+.2}", report.profit);
    println!(
        "Brier {:.4} | skill vs market {:+.4} | log loss {:.4}",
        report.brier, report.brier_skill_vs_market, report.log_loss
    );
    println!(
        "Average outcome minus price: {:+.3} (t {:.2}); this edge needs about {:.0} trades to prove",
        report.avg_edge_over_price, report.edge_t, report.trades_needed_for_this_edge
    );
    match (report.clv_avg, report.clv_t) {
        (Some(c), Some(t)) => println!("Average CLV {:+.3} (t {t:.2})", c),
        _ => println!("CLV: no closing prices logged"),
    }
    println!("Evidence level: {}", report.evidence.label());
    // Section 06 buckets, 10 bootstrap, 08 deflated Sharpe: wired, not library-only.
    let resolved: Vec<_> = entries.iter().filter_map(|e| e.to_resolved()).collect();
    let edges = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.01];
    for bucket in favorite_longshot(&resolved, &edges) {
        if bucket.count >= 5 {
            println!(
                "  price bucket {:.0}-{:.0}c: n={} mean price {} outcome minus price {:+.3} (95% CI half-width {:.3})",
                bucket.lo * 100.0,
                bucket.hi * 100.0,
                bucket.count,
                pct(bucket.mean_price),
                bucket.mean_outcome_minus_price,
                bucket.ci95_half_width
            );
        }
    }
    let returns: Vec<f64> = entries.iter().filter_map(|e| e.return_per_unit()).collect();
    if returns.len() >= 10 {
        let boot = edgewise::sim::bootstrap(&returns, 0.02, 2000, 42);
        println!(
            "Bootstrap, equal 2% stakes per bet: median {:.2}x, 5th {:.2}x, median worst drawdown {:.0}%",
            boot.median,
            boot.p5,
            boot.median_worst_drawdown * 100.0
        );
        let mean = returns.iter().sum::<f64>() / returns.len() as f64;
        let var = returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / returns.len() as f64;
        let sharpe = if var > 0.0 { mean / var.sqrt() } else { 0.0 };
        println!(
            "Sharpe per bet {:.3}; deflated for {trials} trials: {:.3} (assumes skew 0, kurtosis 3, sharpe sd 1/sqrt(n))",
            sharpe,
            deflated_sharpe(sharpe, returns.len(), trials.max(1), 1.0 / (returns.len() as f64).sqrt(), 0.0, 3.0)
        );
    }
    for bin in &report.calibration {
        println!(
            "  calibration {:.0}-{:.0}%: n={} said {} happened {}",
            bin.lo * 100.0,
            bin.hi * 100.0,
            bin.count,
            pct(bin.mean_forecast),
            pct(bin.frequency)
        );
    }
}

fn cmd_simulate(f: &HashMap<String, String>) {
    let s = edgewise::sim::monte_carlo(
        num(f, "win-p", 0.55),
        num(f, "price", 0.50),
        num(f, "stake", 0.02),
        num(f, "bets", 500.0) as usize,
        num(f, "paths", 5000.0) as usize,
        num(f, "seed", 42.0) as u64,
    );
    println!(
        "Monte Carlo, {} paths: 5th {:.2}x | 25th {:.2}x | median {:.2}x | 75th {:.2}x | 95th {:.2}x",
        s.paths, s.p5, s.p25, s.median, s.p75, s.p95
    );
    println!(
        "Median worst drawdown {:.0}% | 1-in-20 drawdown {:.0}% | ended below start {}",
        s.median_worst_drawdown * 100.0,
        s.drawdown_1_in_20 * 100.0,
        pct(s.prob_below_start)
    );
}

fn cmd_demo() {
    println!("Guide worked examples, computed live:\n");
    let asks = [0.40, 0.35, 0.30];
    let fair = fair_probabilities(&asks);
    println!(
        "1. Overround: asks 0.40/0.35/0.30 sum to 1.05, fair is {}/{}/{}",
        pct(fair[0]),
        pct(fair[1]),
        pct(fair[2])
    );
    println!(
        "2. Shrinkage: 7 wins from 10 with a Beta(2,2) prior reads {}, not 70%",
        pct(edgewise::prob::BetaPrior::default().posterior_mean(7.0, 3.0))
    );
    println!(
        "3. Trades to prove an edge: 1c needs about {:.0}, 3c about {:.0}, 10c about {:.0}",
        edgewise::grade::trades_needed(0.01, 0.45),
        edgewise::grade::trades_needed(0.03, 0.45),
        edgewise::grade::trades_needed(0.10, 0.45)
    );
    let btc = edgewise::btc::prob_up(100_100.0, 100_000.0, 0.50, 5.0);
    println!(
        "4. BTC 15m: 0.10% above strike, 5 min left, 50% vol: P(up) {} vs ask 0.65 is a {:.0}c edge",
        pct(btc.prob_up),
        (btc.prob_up - 0.65) * 100.0
    );
    let s = edgewise::sim::monte_carlo(0.55, 0.5, 0.02, 500, 5000, 42);
    println!(
        "5. Variance: 55% win rate, 2% stakes, 500 bets: median {:.2}x, 5th {:.2}x, median worst drawdown {:.0}%",
        s.median,
        s.p5,
        s.median_worst_drawdown * 100.0
    );
    println!("\nTry: edgewise football --results data/sample_results.csv --home Alpha --away Bravo --odds 2.10,3.40,3.60");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        return;
    }
    let f = flags(&args[1..]);
    validate_flags(&f);
    match args[0].as_str() {
        "demo" => cmd_demo(),
        "market" => cmd_market(&f),
        "football" => cmd_football(&f),
        "live" => cmd_live(&f),
        "backtest" => cmd_backtest(&f),
        "btc" => cmd_btc(&f),
        "grade" => cmd_grade(&f),
        "scan" => cmd_scan(&f),
        "scan-grade" => cmd_scan_grade(&f),
        "strategy-check" => cmd_strategy_check(&f),
        "simulate" => cmd_simulate(&f),
        _ => usage(),
    }
}

fn cmd_scan(f: &HashMap<String, String>) {
    let config = ScanConfig {
        min_spread: num(f, "min-spread", 0.04),
        min_liquidity: num(f, "min-liquidity", 1000.0),
        ..ScanConfig::default()
    };
    let limit = num(f, "limit", 500.0) as usize;

    // Previous scan mids, for the unchanged-price stale check and CLV.
    let state_path = f
        .get("state")
        .cloned()
        .unwrap_or_else(|| "scan_state.csv".into());
    let mut previous_mids: HashMap<String, f64> = HashMap::new();
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(text) = std::fs::read_to_string(&state_path) {
        // First line: timestamp,<unix secs>. The unchanged-mid stale
        // check only means anything if the state is at least an hour old.
        let state_age = text
            .lines()
            .next()
            .and_then(|l| l.strip_prefix("timestamp,"))
            .and_then(|t| t.parse::<u64>().ok())
            .map(|t| now_secs.saturating_sub(t))
            .unwrap_or(0);
        if state_age >= 3600 {
            for line in text.lines().skip(1) {
                if let Some((slug, mid)) = line.rsplit_once(',') {
                    if let Ok(mid) = mid.parse() {
                        previous_mids.insert(slug.to_string(), mid);
                    }
                }
            }
        }
    }

    let mut markets: Vec<PolyMarket> = Vec::new();
    if let Some(path) = f.get("file") {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("cannot read {path}: {e}");
            std::process::exit(1);
        });
        markets = parse_markets(&text).unwrap_or_else(|e| {
            eprintln!("cannot parse {path}: {e}");
            std::process::exit(1);
        });
    } else {
        let mut offset = 0;
        while markets.len() < limit {
            let url = format!(
                "https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=100&offset={offset}&order=volume24hr&ascending=false"
            );
            match fetch(&url).and_then(|t| parse_markets(&t)) {
                Ok(page) => {
                    if page.is_empty() {
                        break;
                    }
                    markets.extend(page);
                    offset += 100;
                }
                Err(e) => {
                    eprintln!("fetch failed at offset {offset}: {e}");
                    break;
                }
            }
        }
    }
    let trials = record_trial(f, "scan");
    println!(
        "Scanned {} markets (paper only, no orders). Coverage: top by 24h volume, first 25 neg-risk events; the illiquid tail is not searched. Trial {trials} recorded.",
        markets.len()
    );

    let mut signals: Vec<Signal> = market_signals(&markets, &previous_mids, &config);

    // Neg-risk events need their full leg set; fetch each event seen.
    if f.get("file").is_none() {
        let mut event_ids: Vec<String> = Vec::new();
        for m in &markets {
            if m.neg_risk && !m.event_id.is_empty() && !event_ids.contains(&m.event_id) {
                event_ids.push(m.event_id.clone());
            }
        }
        println!(
            "Checking {} neg-risk events for locked arbitrage",
            event_ids.len().min(25)
        );
        for id in event_ids.iter().take(25) {
            let url = format!("https://gamma-api.polymarket.com/events/{id}");
            if let Ok((title, legs)) = fetch(&url).and_then(|t| parse_event_markets(&t)) {
                signals.extend(neg_risk_signals(&title, id, &legs, &config));
            }
        }
    }

    signals.sort_by(|a, b| {
        b.edge
            .partial_cmp(&a.edge)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in &signals {
        *counts.entry(s.kind).or_default() += 1;
    }
    let mut kinds: Vec<_> = counts.iter().collect();
    kinds.sort();
    for (kind, n) in kinds {
        println!("  {kind}: {n}");
    }
    // Locked arbitrage first, then the rest by edge.
    let priority = |kind: &str| match kind {
        "neg_risk_arb" => 0,
        "implied_residual" => 1,
        "wide_spread" => 2,
        "stale_book" => 3,
        _ => 4,
    };
    let mut display = signals.clone();
    display.sort_by(|a, b| {
        priority(a.kind).cmp(&priority(b.kind)).then(
            b.edge
                .partial_cmp(&a.edge)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    for s in display.iter().take(25) {
        println!("[{}] {} | {}", s.kind, s.title, s.detail);
    }

    // Journal signals and save state for the next scan's CLV check.
    let timestamp = now_secs.to_string();
    if let Some(path) = f.get("journal") {
        let csv = signals_to_csv(&signals, &timestamp);
        let body = if std::path::Path::new(path).exists() {
            csv.lines().skip(1).collect::<Vec<_>>().join("\n") + "\n"
        } else {
            csv
        };
        use std::io::Write;
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            Ok(mut file) => {
                let _ = file.write_all(body.as_bytes());
                println!("Journaled {} signals to {path}", signals.len());
            }
            Err(e) => eprintln!("cannot write journal {path}: {e}"),
        }
    }
    let mut state = format!("timestamp,{now_secs}\nslug,mid\n");
    for m in &markets {
        if let Some(mid) = m.mid() {
            state.push_str(&format!("{},{:.4}\n", m.slug, mid));
        }
    }
    if std::fs::write(&state_path, state).is_ok() {
        println!("State saved to {state_path} for stale and CLV checks");
    }
}

/// Grade a scanner journal against current prices: closing-line
/// value while markets are open, realised payoff once resolved.
/// Directional signals only; wide-spread and stale-book signals make
/// no directional claim and are counted, not graded.
fn cmd_scan_grade(f: &HashMap<String, String>) {
    let path = match f.get("journal") {
        Some(p) => p.clone(),
        None => {
            eprintln!("usage: edgewise scan-grade --journal signals.csv");
            exit(1);
        }
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(1);
    });
    let entries = match parse_signal_journal(&text) {
        Ok(v) => dedupe_journal(v),
        Err(e) => {
            eprintln!("{e}");
            exit(1);
        }
    };
    println!(
        "{} unique signals in journal (repeats from later scans dropped)",
        entries.len()
    );

    let mut reference = GradeReference::default();
    let mut slugs: Vec<String> = Vec::new();
    let mut event_ids: Vec<String> = Vec::new();
    for e in &entries {
        if e.direction.ends_with("_set") {
            if !e.event_id.is_empty() && !event_ids.contains(&e.event_id) {
                event_ids.push(e.event_id.clone());
            }
        } else if e.direction != "observe" && !slugs.contains(&e.slug) {
            slugs.push(e.slug.clone());
        }
    }
    for slug in &slugs {
        // The slug lookup hides closed markets unless asked, and
        // resolved markets are exactly the ones worth grading.
        let mut markets = fetch(&format!(
            "https://gamma-api.polymarket.com/markets?slug={slug}"
        ))
        .and_then(|t| parse_markets(&t))
        .unwrap_or_default();
        if markets.is_empty() {
            markets = fetch(&format!(
                "https://gamma-api.polymarket.com/markets?slug={slug}&closed=true"
            ))
            .and_then(|t| parse_markets(&t))
            .unwrap_or_default();
        }
        if let Some(m) = markets.first() {
            let price = if m.closed {
                m.outcome_price.or_else(|| m.mid())
            } else {
                m.mid()
            };
            if let Some(price) = price {
                reference.slug_price.insert(slug.clone(), price);
                reference.slug_resolved.insert(slug.clone(), m.closed);
            }
        }
    }
    for id in &event_ids {
        let url = format!("https://gamma-api.polymarket.com/events/{id}");
        if let Ok((_, legs)) = fetch(&url).and_then(|t| parse_event_markets_all(&t)) {
            if !legs.is_empty() {
                reference
                    .event_mid_sum
                    .insert(id.clone(), legs.iter().filter_map(|m| m.mid()).sum());
                reference
                    .event_resolved
                    .insert(id.clone(), legs.iter().all(|m| m.closed));
            }
        }
    }

    let (graded, observe, missing) = grade_signals(&entries, &reference);
    for (kind, n, mean, t, positive, resolved) in grade_summary(&graded) {
        println!(
            "{kind}: n={n} mean move vs entry {:+.2}c, t={t:.2}, {:.0}% positive, {resolved} resolved (unresolved rows are mark-to-market, not closing line value)",
            mean * 100.0,
            positive * 100.0
        );
    }
    println!(
        "graded {}, observe-only {observe}, could not re-fetch {missing} (counted, not zeroed)",
        graded.len()
    );
    println!("Before fees. Only resolved rows are realised payoff; the rest is");
    println!("mark-to-market at scan-grade time, not CLV. Entry spread is charged,");
    println!("after a scan mostly measures that spread. A t under about 3 is");
    println!("not evidence yet (guide sections 07-09).");
}

fn cmd_strategy_check(f: &HashMap<String, String>) {
    let path = match f.get("journal") {
        Some(p) => p.clone(),
        None => {
            eprintln!("needs --journal path/to/journal.csv");
            exit(2);
        }
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    let entries = journal_from_csv(&text).unwrap_or_else(|e| {
        eprintln!("bad journal: {e}");
        exit(2);
    });
    let trials = trials_from(f);
    let check = strategy_check(&entries, trials);
    for (name, passed, detail) in &check.checks {
        println!(
            "[{}] {}: {}",
            if *passed { "pass" } else { "FAIL" },
            name,
            detail
        );
    }
    println!("Verdict: {}", check.verdict);
}
