//! The forecast journal, the one-page strategy check and the football
//! backtest. Guide sections 05, 08, 09, 16 and 17: log every forecast
//! before you trade, count every idea you tested, keep a holdout.

use crate::dixon_coles::{DcConfig, DcModel};
use crate::football::{blend_with_market, date_to_days, FootballModel, MatchContext, MatchResult};
use crate::grade::{
    brier, brier_skill, calibration, clv, edge_over_price, evidence_level, log_loss, trades_needed,
    Evidence, Resolved,
};
use crate::market::{decimal_odds_to_prob, fair_probabilities, kelly_decimal_odds, RiskConfig};
use std::collections::HashMap;

/// One logged forecast. Written before the trade, settled after.
#[derive(Debug, Clone)]
pub struct JournalEntry {
    pub market_id: String,
    pub theme: String,
    pub outcome: String,
    pub model_p: f64,
    pub entry_price: f64,
    pub closing_price: Option<f64>,
    pub stake: f64,
    pub resolved: Option<bool>,
}

impl JournalEntry {
    pub fn to_resolved(&self) -> Option<Resolved> {
        self.resolved.map(|outcome| Resolved {
            forecast: self.model_p,
            market_price: self.entry_price,
            outcome,
            closing_price: self.closing_price,
        })
    }
    /// Profit if settled: shares pay 1 each.
    pub fn profit(&self) -> Option<f64> {
        self.resolved.map(|won| {
            if won && self.entry_price > 0.0 {
                self.stake / self.entry_price - self.stake
            } else {
                -self.stake
            }
        })
    }
}

pub const JOURNAL_HEADER: &str =
    "market_id,theme,outcome,model_p,entry_price,closing_price,stake,resolved";

pub fn journal_to_csv(entries: &[JournalEntry]) -> String {
    let mut out = String::from(JOURNAL_HEADER);
    out.push('\n');
    for e in entries {
        out.push_str(&format!(
            "{},{},{},{:.6},{:.6},{},{:.2},{}\n",
            e.market_id,
            e.theme,
            e.outcome,
            e.model_p,
            e.entry_price,
            e.closing_price
                .map(|c| format!("{c:.6}"))
                .unwrap_or_default(),
            e.stake,
            match e.resolved {
                Some(true) => "yes",
                Some(false) => "no",
                None => "",
            }
        ));
    }
    out
}

pub fn journal_from_csv(text: &str) -> Result<Vec<JournalEntry>, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let _header = lines.next().ok_or("empty journal")?;
    let mut out = Vec::new();
    for (n, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(',').map(|c| c.trim()).collect();
        if f.len() < 8 {
            return Err(format!("journal line {}: expected 8 fields", n + 2));
        }
        let num = |i: usize| {
            f[i].parse::<f64>()
                .map_err(|_| format!("journal line {}: bad number", n + 2))
        };
        out.push(JournalEntry {
            market_id: f[0].to_string(),
            theme: f[1].to_string(),
            outcome: f[2].to_string(),
            model_p: num(3)?,
            entry_price: num(4)?,
            closing_price: if f[5].is_empty() { None } else { Some(num(5)?) },
            stake: num(6)?,
            resolved: match f[7] {
                "yes" | "true" | "1" => Some(true),
                "no" | "false" | "0" => Some(false),
                _ => None,
            },
        });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct GradeReport {
    pub settled: usize,
    pub win_rate: f64,
    pub profit: f64,
    pub brier: f64,
    pub brier_skill_vs_market: f64,
    pub log_loss: f64,
    pub avg_edge_over_price: f64,
    pub edge_t: f64,
    pub trades_needed_for_this_edge: f64,
    pub clv_avg: Option<f64>,
    pub clv_t: Option<f64>,
    pub evidence: Evidence,
    pub calibration: Vec<crate::grade::CalibrationBin>,
}

pub fn grade_journal(entries: &[JournalEntry], out_of_sample: bool) -> GradeReport {
    let resolved: Vec<Resolved> = entries.iter().filter_map(|e| e.to_resolved()).collect();
    let (avg_edge, edge_t) = edge_over_price(&resolved);
    let clv_stats = clv(&resolved);
    GradeReport {
        settled: resolved.len(),
        win_rate: if resolved.is_empty() {
            0.0
        } else {
            resolved.iter().filter(|r| r.outcome).count() as f64 / resolved.len() as f64
        },
        profit: entries.iter().filter_map(|e| e.profit()).sum(),
        brier: brier(&resolved),
        brier_skill_vs_market: brier_skill(&resolved),
        log_loss: log_loss(&resolved),
        avg_edge_over_price: avg_edge,
        edge_t,
        trades_needed_for_this_edge: trades_needed(avg_edge, 0.45),
        clv_avg: clv_stats.map(|(m, _, _)| m),
        clv_t: clv_stats.map(|(_, t, _)| t),
        evidence: evidence_level(&resolved, out_of_sample),
        calibration: calibration(&resolved, 10),
    }
}

/// Section 08: keep a log of everything you tested, including failures.
/// Without that count you cannot tell whether your best result is real.
#[derive(Debug, Clone, Default)]
pub struct TrialLog {
    pub ideas_tested: usize,
    pub notes: Vec<String>,
}

impl TrialLog {
    pub fn record(&mut self, idea: &str) {
        self.ideas_tested += 1;
        self.notes.push(idea.to_string());
    }
    /// The t bar your best result must clear after this many trials.
    pub fn required_t(&self) -> f64 {
        crate::grade::bonferroni_t(self.ideas_tested.max(1))
    }
}

/// Section 16: check a strategy on one page, five checks in order.
#[derive(Debug, Clone)]
pub struct StrategyCheck {
    pub checks: Vec<(String, bool, String)>,
    pub verdict: String,
}

pub fn strategy_check(
    entries: &[JournalEntry],
    trials: &TrialLog,
    out_of_sample: bool,
    max_drawdown_accepted: f64,
    simulated_1_in_20_drawdown: f64,
) -> StrategyCheck {
    let report = grade_journal(entries, out_of_sample);
    let mut checks = Vec::new();

    checks.push((
        "1. Price and probability logged, edge after fees".to_string(),
        report.settled > 0,
        format!("{} settled forecasts in the journal", report.settled),
    ));
    checks.push((
        "2. Forecasts graded: Brier skill above 0 vs the market".to_string(),
        report.brier_skill_vs_market > 0.0,
        format!(
            "Brier {:.4}, skill {:+.4}, log loss {:.4}",
            report.brier, report.brier_skill_vs_market, report.log_loss
        ),
    ));
    let required_t = trials.required_t().max(3.0);
    checks.push((
        "3. Edge over price proven: t clears the bar, enough trades".to_string(),
        report.edge_t > required_t,
        format!(
            "avg edge {:+.3}, t {:.2}, bar {:.2} after {} trials; this edge needs about {:.0} trades, you have {}",
            report.avg_edge_over_price,
            report.edge_t,
            required_t,
            trials.ideas_tested,
            report.trades_needed_for_this_edge,
            report.settled
        ),
    ));
    let clv_ok = report.clv_avg.map(|c| c > 0.0).unwrap_or(false) && out_of_sample;
    checks.push((
        "4. Positive CLV and a holdout you looked at once".to_string(),
        clv_ok,
        match report.clv_avg {
            Some(c) => format!(
                "avg CLV {:+.3} (t {:.2}), out of sample: {}",
                c,
                report.clv_t.unwrap_or(0.0),
                out_of_sample
            ),
            None => "no closing prices logged yet".to_string(),
        },
    ));
    checks.push((
        "5. Sized at fractional Kelly, 1-in-20 drawdown acceptable".to_string(),
        simulated_1_in_20_drawdown <= max_drawdown_accepted,
        format!(
            "simulated 1-in-20 drawdown {:.0}%, you accepted {:.0}%",
            simulated_1_in_20_drawdown * 100.0,
            max_drawdown_accepted * 100.0
        ),
    ));

    let passed = checks.iter().filter(|(_, ok, _)| *ok).count();
    let verdict = match passed {
        5 => "all five checks pass: evidence is strong, sizing may rise one level".to_string(),
        3..=4 => "promising but unproven: keep paper trading at fractional Kelly".to_string(),
        _ => "evidence is weak: do not size up, move up one evidence level first".to_string(),
    };
    StrategyCheck { checks, verdict }
}

/// Walk-forward football backtest: predict each match from prior matches
/// only (no leakage), grade against the base rate and, when odds are in
/// the data, against the market and with simulated gated bets.
#[derive(Debug, Clone)]
pub struct BacktestReport {
    pub predicted: usize,
    pub model_brier_1x2: f64, // multiclass: sum of squared errors, 0..2
    pub base_rate_brier_1x2: f64,
    pub market_brier_1x2: Option<f64>,
    pub bets: usize,
    pub bet_profit_per_unit: f64, // total profit staking 1 unit per bet
    pub avg_clv: Option<f64>,
    pub journal: Vec<JournalEntry>,
}

impl BacktestReport {
    pub fn roi(&self) -> f64 {
        if self.bets == 0 {
            0.0
        } else {
            self.bet_profit_per_unit / self.bets as f64
        }
    }
    pub fn bet_win_rate(&self) -> f64 {
        if self.journal.is_empty() {
            0.0
        } else {
            self.journal
                .iter()
                .filter(|e| e.resolved == Some(true))
                .count() as f64
                / self.journal.len() as f64
        }
    }
    pub fn avg_entry_odds(&self) -> f64 {
        if self.journal.is_empty() {
            0.0
        } else {
            self.journal
                .iter()
                .map(|e| 1.0 / e.entry_price)
                .sum::<f64>()
                / self.journal.len() as f64
        }
    }
    /// (bets, profit) split by home, draw, away.
    pub fn by_outcome(&self) -> [(usize, f64); 3] {
        let mut out = [(0usize, 0.0f64); 3];
        for e in &self.journal {
            let k = match e.outcome.as_str() {
                "home" => 0,
                "draw" => 1,
                _ => 2,
            };
            out[k].0 += 1;
            out[k].1 += e.profit().unwrap_or(0.0);
        }
        out
    }
}

pub fn football_backtest(
    results: &[MatchResult],
    min_train: usize,
    blend_weight: f64,
    risk: &RiskConfig,
) -> BacktestReport {
    football_backtest_decay(results, min_train, blend_weight, risk, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FootballModelKind {
    Strengths,
    DixonColes,
}

#[derive(Debug, Clone, Copy)]
pub struct BacktestConfig {
    pub blend_weight: f64,
    pub decay_per_match: f64,
    pub xg_weight: f64,
    pub rest_coef: f64,
    pub kind: FootballModelKind,
    pub dc: DcConfig,
    /// Refit Dixon-Coles every this many matches (it is a batch fit).
    pub dc_refit_every: usize,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            blend_weight: 0.25,
            decay_per_match: 0.997,
            xg_weight: 1.0, // pure xG when present, see BACKTEST.md
            rest_coef: 0.0,
            kind: FootballModelKind::Strengths,
            dc: DcConfig::default(),
            dc_refit_every: 100,
        }
    }
}

pub fn football_backtest_decay(
    results: &[MatchResult],
    min_train: usize,
    blend_weight: f64,
    risk: &RiskConfig,
    decay_per_match: f64,
) -> BacktestReport {
    let config = BacktestConfig {
        blend_weight,
        decay_per_match,
        ..BacktestConfig::default()
    };
    football_backtest_config(results, min_train, risk, &config)
}

pub fn football_backtest_config(
    results: &[MatchResult],
    min_train: usize,
    risk: &RiskConfig,
    config: &BacktestConfig,
) -> BacktestReport {
    let blend_weight = config.blend_weight;
    let mut model = FootballModel::default();
    model.decay_per_match = config.decay_per_match;
    model.xg_weight = config.xg_weight;
    let mut dc_model: Option<DcModel> = None;
    let mut last_played: HashMap<String, i64> = HashMap::new();
    let mut base_counts = [0.0_f64; 3];
    let (mut model_brier, mut base_brier, mut market_brier) = (0.0, 0.0, 0.0);
    let mut market_n = 0usize;
    let mut predicted = 0usize;
    let mut journal = Vec::new();
    let mut bet_profit = 0.0;
    let mut clv_diffs = Vec::new();

    for (i, r) in results.iter().enumerate() {
        let actual = match r.home_goals.cmp(&r.away_goals) {
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Less => 2,
        };
        if i >= min_train {
            let today = date_to_days(&r.date);
            let rest = |team: &str| match (today, last_played.get(team)) {
                (Some(t), Some(prev)) => Some((t - prev) as f64),
                _ => None,
            };
            let context = MatchContext {
                home_rest_days: rest(&r.home),
                away_rest_days: rest(&r.away),
                rest_coef: config.rest_coef,
                ..MatchContext::default()
            };
            let markets = match config.kind {
                FootballModelKind::Strengths => model.markets_context(&r.home, &r.away, &context),
                FootballModelKind::DixonColes => {
                    if dc_model.is_none() || i % config.dc_refit_every.max(1) == 0 {
                        dc_model = Some(DcModel::fit(&results[..i], &config.dc));
                    }
                    dc_model
                        .as_ref()
                        .expect("fitted above")
                        .markets_context(&r.home, &r.away, &context)
                }
            };
            let raw = markets.one_x_two();
            let probs: Vec<f64> = match r.odds {
                Some(odds) => {
                    let fair = fair_probabilities(
                        &odds
                            .iter()
                            .map(|o| decimal_odds_to_prob(*o))
                            .collect::<Vec<_>>(),
                    );
                    blend_with_market(&raw, &fair, blend_weight)
                }
                None => raw.to_vec(),
            };
            let total_base: f64 = base_counts.iter().sum();
            let base: Vec<f64> = if total_base > 0.0 {
                base_counts.iter().map(|c| c / total_base).collect()
            } else {
                vec![0.45, 0.27, 0.28]
            };
            let sq = |p: &[f64]| {
                (0..3)
                    .map(|k| {
                        let o = if k == actual { 1.0 } else { 0.0 };
                        (p[k] - o).powi(2)
                    })
                    .sum::<f64>()
            };
            model_brier += sq(&probs);
            base_brier += sq(&base);
            predicted += 1;

            if let Some(odds) = r.odds {
                let fair = fair_probabilities(
                    &odds
                        .iter()
                        .map(|o| decimal_odds_to_prob(*o))
                        .collect::<Vec<_>>(),
                );
                market_brier += sq(&fair);
                market_n += 1;

                // Simulated bet: only when the gate passes, best side only.
                let names = ["home", "draw", "away"];
                let mut best: Option<(usize, f64)> = None;
                for k in 0..3 {
                    let price = decimal_odds_to_prob(odds[k]);
                    let gate =
                        crate::market::trade_gate(probs[k], price, risk.fee, 0.0, risk.model_error);
                    if gate.passes
                        && kelly_decimal_odds(probs[k], odds[k]) > 0.0
                        && best.map(|(_, e)| gate.net_edge > e).unwrap_or(true)
                    {
                        best = Some((k, gate.net_edge));
                    }
                }
                if let Some((k, _)) = best {
                    let won = k == actual;
                    bet_profit += if won { odds[k] - 1.0 } else { -1.0 };
                    let closing_price = r.closing_odds.map(|co| decimal_odds_to_prob(co[k]));
                    if let Some(cp) = closing_price {
                        clv_diffs.push(cp - decimal_odds_to_prob(odds[k]));
                    }
                    journal.push(JournalEntry {
                        market_id: format!("{}-{}-{}", r.date, r.home, r.away),
                        theme: format!("{} vs {}", r.home, r.away),
                        outcome: names[k].to_string(),
                        model_p: probs[k],
                        entry_price: decimal_odds_to_prob(odds[k]),
                        closing_price,
                        stake: 1.0,
                        resolved: Some(won),
                    });
                }
            }
        }
        base_counts[actual] += 1.0;
        if let Some(today) = date_to_days(&r.date) {
            last_played.insert(r.home.clone(), today);
            last_played.insert(r.away.clone(), today);
        }
        model.update(r);
    }

    let n = predicted.max(1) as f64;
    BacktestReport {
        predicted,
        model_brier_1x2: model_brier / n,
        base_rate_brier_1x2: base_brier / n,
        market_brier_1x2: if market_n > 0 {
            Some(market_brier / market_n as f64)
        } else {
            None
        },
        bets: journal.len(),
        bet_profit_per_unit: bet_profit,
        avg_clv: if clv_diffs.is_empty() {
            None
        } else {
            Some(clv_diffs.iter().sum::<f64>() / clv_diffs.len() as f64)
        },
        journal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::football::MatchResult;

    #[test]
    fn journal_roundtrip_and_grade() {
        let entries = vec![
            JournalEntry {
                market_id: "m1".into(),
                theme: "t".into(),
                outcome: "home".into(),
                model_p: 0.60,
                entry_price: 0.50,
                closing_price: Some(0.55),
                stake: 10.0,
                resolved: Some(true),
            },
            JournalEntry {
                market_id: "m2".into(),
                theme: "t".into(),
                outcome: "away".into(),
                model_p: 0.55,
                entry_price: 0.50,
                closing_price: Some(0.52),
                stake: 10.0,
                resolved: Some(false),
            },
        ];
        let csv = journal_to_csv(&entries);
        let back = journal_from_csv(&csv).unwrap();
        assert_eq!(back.len(), 2);
        let report = grade_journal(&back, false);
        assert_eq!(report.settled, 2);
        assert!((report.profit - 0.0).abs() < 1e-9); // +10 then -10
        assert!(report.clv_avg.unwrap() > 0.0);
        assert_eq!(report.evidence, Evidence::WinRate);
    }

    #[test]
    fn backtest_is_walk_forward() {
        // Strong beats Weak repeatedly; after warmup the model must know.
        let mut results = Vec::new();
        for i in 0..40 {
            let (h, a, hg, ag) = if i % 2 == 0 {
                ("Strong", "Weak", 3, 0)
            } else {
                ("Weak", "Strong", 0, 2)
            };
            results.push(MatchResult {
                date: format!("2026-01-{:02}", i + 1),
                home: h.into(),
                away: a.into(),
                home_goals: hg,
                away_goals: ag,
                odds: Some([1.50, 4.00, 6.00]),
                closing_odds: None,
                home_xg: None,
                away_xg: None,
            });
        }
        let report = football_backtest(&results, 10, 0.5, &RiskConfig::default());
        assert_eq!(report.predicted, 30);
        assert!(report.model_brier_1x2 < report.base_rate_brier_1x2);
        assert!(report.market_brier_1x2.is_some());
    }

    #[test]
    fn trial_log_raises_the_bar() {
        let mut log = TrialLog::default();
        log.record("favorites");
        let one = log.required_t();
        for i in 0..99 {
            log.record(&format!("variant {i}"));
        }
        assert!(log.required_t() > one);
    }
}
