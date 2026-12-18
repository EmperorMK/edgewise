//! Grading forecasts and proving an edge. Guide sections 05 to 09 and 17.

use crate::prob::{clamp_prob, mean, normal_cdf, normal_quantile, std_dev};

/// One resolved forecast: what you said, what the market said, what happened.
#[derive(Debug, Clone, Copy)]
pub struct Resolved {
    pub forecast: f64,     // your probability for YES
    pub market_price: f64, // price when you forecast (entry)
    pub outcome: bool,     // true if YES happened
    pub closing_price: Option<f64>,
}

impl Resolved {
    fn o(&self) -> f64 {
        if self.outcome {
            1.0
        } else {
            0.0
        }
    }
}

/// Section 05: Brier score, average of (f - o)^2. Lower is better.
/// Always saying 50% scores 0.25.
pub fn brier(rows: &[Resolved]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    mean(
        &rows
            .iter()
            .map(|r| (r.forecast - r.o()).powi(2))
            .collect::<Vec<_>>(),
    )
}

pub fn market_brier(rows: &[Resolved]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    mean(
        &rows
            .iter()
            .map(|r| (r.market_price - r.o()).powi(2))
            .collect::<Vec<_>>(),
    )
}

/// Brier skill score: 1 - (your Brier / market Brier). Above 0 over many
/// resolved markets means you beat the price.
pub fn brier_skill(rows: &[Resolved]) -> f64 {
    let m = market_brier(rows);
    if m <= 0.0 {
        return 0.0;
    }
    1.0 - brier(rows) / m
}

/// Log loss punishes confident mistakes very hard (0.99 and wrong is 4.605).
pub fn log_loss(rows: &[Resolved]) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    mean(
        &rows
            .iter()
            .map(|r| {
                let f = clamp_prob(r.forecast);
                -(r.o() * f.ln() + (1.0 - r.o()) * (1.0 - f).ln())
            })
            .collect::<Vec<_>>(),
    )
}

/// Calibration bins (section 05): said 70%, happened how often?
#[derive(Debug, Clone)]
pub struct CalibrationBin {
    pub lo: f64,
    pub hi: f64,
    pub count: usize,
    pub mean_forecast: f64,
    pub frequency: f64,
}

pub fn calibration(rows: &[Resolved], bins: usize) -> Vec<CalibrationBin> {
    let mut out = Vec::new();
    for i in 0..bins {
        let lo = i as f64 / bins as f64;
        let hi = (i + 1) as f64 / bins as f64;
        let in_bin: Vec<&Resolved> = rows
            .iter()
            .filter(|r| {
                r.forecast >= lo && (r.forecast < hi || (i == bins - 1 && r.forecast <= hi))
            })
            .collect();
        if in_bin.is_empty() {
            continue;
        }
        out.push(CalibrationBin {
            lo,
            hi,
            count: in_bin.len(),
            mean_forecast: mean(&in_bin.iter().map(|r| r.forecast).collect::<Vec<_>>()),
            frequency: mean(&in_bin.iter().map(|r| r.o()).collect::<Vec<_>>()),
        });
    }
    out
}

/// Section 06 favorite-longshot test: group by price, average
/// (outcome - price) per group with a 95% interval. Cheap groups negative
/// and expensive groups positive means the bias is in your data.
#[derive(Debug, Clone)]
pub struct BiasBucket {
    pub lo: f64,
    pub hi: f64,
    pub count: usize,
    pub mean_price: f64,
    pub mean_outcome_minus_price: f64,
    pub ci95_half_width: f64,
}

pub fn favorite_longshot(rows: &[Resolved], edges: &[f64]) -> Vec<BiasBucket> {
    let mut out = Vec::new();
    for w in edges.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let group: Vec<&Resolved> = rows
            .iter()
            .filter(|r| r.market_price >= lo && r.market_price < hi)
            .collect();
        if group.is_empty() {
            continue;
        }
        let diffs: Vec<f64> = group.iter().map(|r| r.o() - r.market_price).collect();
        // Binomial floor: near-boundary buckets have near-constant
        // diffs, and observed variance alone claims false certainty.
        let p_hat = group.iter().map(|r| r.o()).sum::<f64>() / group.len() as f64;
        let binom_se = (p_hat * (1.0 - p_hat) / group.len() as f64).sqrt();
        let se = if group.len() > 1 {
            std_dev(&diffs) / (group.len() as f64).sqrt()
        } else {
            0.0
        };
        out.push(BiasBucket {
            lo,
            hi,
            count: group.len(),
            mean_price: mean(&group.iter().map(|r| r.market_price).collect::<Vec<_>>()),
            mean_outcome_minus_price: mean(&diffs),
            ci95_half_width: (1.96 * se).max(1.96 * binom_se),
        });
    }
    out
}

/// Section 07: t statistic of a series. Above 2 is the usual bar, ask for
/// 3 if you tried many ideas.
pub fn t_stat(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    // Floor the sd: a constant series must not produce an infinite
    // t, and zero variance reads as unmeasured, not proven.
    let sd = std_dev(xs).max(0.01);
    mean(xs) / (sd / (xs.len() as f64).sqrt())
}

/// Average of (outcome - price): the skill test that removes the price.
/// Section 14: the 95 cent trader who wins 19 of 20 scores exactly 0.
pub fn edge_over_price(rows: &[Resolved]) -> (f64, f64) {
    let diffs: Vec<f64> = rows.iter().map(|r| r.o() - r.market_price).collect();
    (mean(&diffs), t_stat(&diffs))
}

/// Trades needed to prove an average edge (section 07), one-sided test at
/// p below 0.01 (z = 2.33), one trade's standard deviation about 0.45.
/// A 1c edge needs about 11,000 trades; a 10c edge about 110.
pub fn trades_needed(edge: f64, std_per_trade: f64) -> f64 {
    if edge <= 0.0 {
        return f64::INFINITY;
    }
    (2.33 * std_per_trade / edge).powi(2)
}

/// Years of data to reach t = 2 at a given annual Sharpe.
pub fn years_to_prove(annual_sharpe: f64) -> f64 {
    if annual_sharpe <= 0.0 {
        return f64::INFINITY;
    }
    (2.0 / annual_sharpe).powi(2)
}

/// Section 08: Bonferroni bar. Testing M ideas, ask for p below 0.05 / M.
/// Returns the t statistic that corresponds to that p, one-sided.
pub fn bonferroni_t(trials: usize) -> f64 {
    if trials == 0 {
        return 0.0;
    }
    normal_quantile(1.0 - 0.05 / trials as f64)
}

/// Expected best Sharpe from M zero-edge strategies (section 08: the best
/// of 1,000 random strategies shows a Sharpe near 3.2 on a year of data).
pub fn expected_max_sharpe_null(trials: usize, sharpe_std: f64) -> f64 {
    if trials <= 1 {
        return 0.0;
    }
    let m = trials as f64;
    let gamma = std::f64::consts::EULER_GAMMA;
    sharpe_std
        * ((1.0 - gamma) * normal_quantile(1.0 - 1.0 / m)
            + gamma * normal_quantile(1.0 - 1.0 / (m * std::f64::consts::E)))
}

/// Deflated Sharpe Ratio (Bailey and Lopez de Prado): the probability the
/// true Sharpe is above what M trials of pure noise would produce.
/// `sharpe` and `sharpe_std` are per-period; `periods` is the sample size.
pub fn deflated_sharpe(
    sharpe: f64,
    periods: usize,
    trials: usize,
    sharpe_std: f64,
    skew: f64,
    kurtosis: f64,
) -> f64 {
    if periods < 2 {
        return 0.0;
    }
    let sr0 = expected_max_sharpe_null(trials, sharpe_std);
    let denom = (1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe * sharpe).max(1e-12);
    normal_cdf((sharpe - sr0) * ((periods - 1) as f64).sqrt() / denom.sqrt())
}

/// Section 09 closing line value for a YES buy: closing minus entry.
/// Positive average CLV over many trades is the earliest sign you are right.
pub fn clv(rows: &[Resolved]) -> Option<(f64, f64, usize)> {
    let diffs: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.closing_price.map(|c| c - r.market_price))
        .collect();
    if diffs.is_empty() {
        return None;
    }
    Some((mean(&diffs), t_stat(&diffs), diffs.len()))
}

/// Section 17: four levels of evidence, weakest to strongest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Evidence {
    WinRate = 1,
    Profit = 2,
    EdgeOverPrice = 3,
    ClvOutOfSample = 4,
}

impl Evidence {
    /// Parse a CLI evidence claim. Callers must only pass a level a
    /// graded journal actually earned; the CLI default is WinRate.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "win-rate" | "winrate" | "1" => Some(Evidence::WinRate),
            "profit" | "2" => Some(Evidence::Profit),
            "edge" | "edge-over-price" | "3" => Some(Evidence::EdgeOverPrice),
            "clv" | "clv-out-of-sample" | "4" => Some(Evidence::ClvOutOfSample),
            _ => None,
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Evidence::WinRate => "win rate (weakest: meaningless without the price)",
            Evidence::Profit => "profit (read it next to t and trade count)",
            Evidence::EdgeOverPrice => "edge over price with t above 3",
            Evidence::ClvOutOfSample => "positive CLV and out-of-sample results (strongest)",
        }
    }
    /// Sizing multiplier: if your evidence is weak, do not size up.
    pub fn size_multiplier(&self) -> f64 {
        match self {
            Evidence::WinRate => 0.25,
            Evidence::Profit => 0.5,
            Evidence::EdgeOverPrice => 0.75,
            Evidence::ClvOutOfSample => 1.0,
        }
    }
}

pub fn evidence_level(rows: &[Resolved], out_of_sample: bool) -> Evidence {
    evidence_level_trials(rows, out_of_sample, 1)
}

/// Evidence level with multiple-testing discipline: the t bar is the
/// stricter of 3 and the Bonferroni bar for `trials` recorded trials.
/// Profit level requires actual profit after the prices paid; level 4
/// requires level 3 underneath it, never a flag alone.
pub fn evidence_level_trials(rows: &[Resolved], out_of_sample: bool, trials: usize) -> Evidence {
    // Per-share profit; journal grading passes stake-weighted money
    // profit through evidence_level_money instead.
    let profit: f64 = rows.iter().map(|r| r.o() - r.market_price).sum();
    evidence_level_money(rows, out_of_sample, trials, profit)
}

/// Evidence level where profit is stake-weighted money after fees,
/// the same number the journal prints. A journal that lost money
/// cannot earn profit, edge or CLV level however its per-share
/// average looks.
pub fn evidence_level_money(
    rows: &[Resolved],
    out_of_sample: bool,
    trials: usize,
    money_profit: f64,
) -> Evidence {
    let (_, t) = edge_over_price(rows);
    let profit = money_profit;
    let clv_strong = clv(rows)
        .map(|(m, ct, n)| m > 0.0 && ct > 2.0 && n >= 30)
        .unwrap_or(false);
    let t_bar = 3.0f64.max(bonferroni_t(trials.max(1)));
    if clv_strong && out_of_sample && t > t_bar && rows.len() >= 30 && profit > 0.0 {
        Evidence::ClvOutOfSample
    } else if t > t_bar && rows.len() >= 30 && profit > 0.0 {
        Evidence::EdgeOverPrice
    } else if rows.len() >= 30 && profit > 0.0 {
        Evidence::Profit
    } else {
        Evidence::WinRate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(f: f64, price: f64, outcome: bool) -> Resolved {
        Resolved {
            forecast: f,
            market_price: price,
            outcome,
            closing_price: None,
        }
    }

    #[test]
    fn brier_and_log_loss_table_from_guide() {
        assert!((brier(&[row(0.80, 0.8, true)]) - 0.04).abs() < 1e-9);
        assert!((log_loss(&[row(0.80, 0.8, true)]) - 0.223).abs() < 1e-3);
        assert!((brier(&[row(0.50, 0.5, true)]) - 0.25).abs() < 1e-9);
        assert!((log_loss(&[row(0.50, 0.5, false)]) - 0.693).abs() < 1e-3);
        assert!((brier(&[row(0.99, 0.99, false)]) - 0.98).abs() < 1e-2);
        assert!((log_loss(&[row(0.99, 0.99, false)]) - 4.605).abs() < 1e-3);
    }

    #[test]
    fn losing_journal_earns_no_evidence() {
        let rows: Vec<Resolved> = (0..40)
            .map(|_| Resolved {
                forecast: 0.5,
                market_price: 0.5,
                outcome: false,
                closing_price: Some(0.5),
            })
            .collect();
        assert_eq!(evidence_level(&rows, true), Evidence::WinRate);
    }

    #[test]
    fn ninety_five_cent_trader_has_no_edge() {
        // Section 14: 19 wins, 1 loss, all bought at 95c. Win rate 95%,
        // net result 0, average outcome minus price 0, t is 0.
        let mut rows: Vec<Resolved> = (0..19).map(|_| row(0.95, 0.95, true)).collect();
        rows.push(row(0.95, 0.95, false));
        let (avg, t) = edge_over_price(&rows);
        assert!(avg.abs() < 1e-12);
        assert!(t.abs() < 1e-9);
    }

    #[test]
    fn trades_needed_table_from_guide() {
        assert!((trades_needed(0.01, 0.45) - 11_000.0).abs() < 100.0);
        assert!((trades_needed(0.02, 0.45) - 2_750.0).abs() < 30.0);
        assert!((trades_needed(0.03, 0.45) - 1_200.0).abs() < 30.0); // exact: 1222
        assert!((trades_needed(0.05, 0.45) - 440.0).abs() < 5.0);
        assert!((trades_needed(0.10, 0.45) - 110.0).abs() < 2.0);
        assert!((years_to_prove(1.5) - 1.8).abs() < 0.05);
        assert!((years_to_prove(0.5) - 16.0).abs() < 0.1);
    }

    #[test]
    fn multiple_testing_bars() {
        // 100 tests need p below 0.0005, about t = 3.5 (guide rounds).
        assert!((bonferroni_t(100) - 3.29).abs() < 0.25);
        // Best of 1,000 zero-edge strategies, Sharpe std 1: near 3.2.
        let best = expected_max_sharpe_null(1000, 1.0);
        assert!(best > 2.8 && best < 3.6, "best={best}");
        // A Sharpe of 3.2 from 1,000 trials on 252 days deflates hard.
        let dsr = deflated_sharpe(
            3.2 / 252f64.sqrt(),
            252,
            1000,
            1.0 / 252f64.sqrt(),
            0.0,
            3.0,
        );
        assert!(dsr < 0.95, "dsr={dsr}");
    }

    #[test]
    fn clv_example_from_guide() {
        // 200 trades, average CLV +2.1c, sd 6c: t is about 4.9.
        let mut rows = Vec::new();
        for i in 0..200 {
            let clv_i = if i % 2 == 0 {
                0.021 + 0.06
            } else {
                0.021 - 0.06
            };
            rows.push(Resolved {
                forecast: 0.5,
                market_price: 0.40,
                outcome: i % 2 == 0,
                closing_price: Some(0.40 + clv_i),
            });
        }
        let (avg, t, n) = clv(&rows).unwrap();
        assert_eq!(n, 200);
        assert!((avg - 0.021).abs() < 1e-9);
        assert!((t - 4.9).abs() < 0.15, "t={t}");
    }

    #[test]
    fn calibration_and_skill() {
        let rows: Vec<Resolved> = (0..100).map(|i| row(0.70, 0.50, i < 70)).collect();
        let bins = calibration(&rows, 10);
        assert_eq!(bins.len(), 1);
        assert!((bins[0].frequency - 0.70).abs() < 1e-9);
        assert!(brier_skill(&rows) > 0.0);
    }
}
