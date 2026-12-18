//! Variance, Monte Carlo and bootstrap. Guide sections 10 and 12.
//! Zero dependencies, so the RNG is SplitMix64: small, fast, seedable,
//! and good enough for bankroll paths. Seed it and results reproduce.

use crate::prob::percentile;

#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }
    pub fn index(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Debug, Clone)]
pub struct PathStats {
    pub paths: usize,
    pub p5: f64,
    pub p25: f64,
    pub median: f64,
    pub p75: f64,
    pub p95: f64,
    pub median_worst_drawdown: f64,
    pub drawdown_1_in_20: f64,
    pub prob_below_start: f64,
}

fn summarize(mut finals: Vec<f64>, mut drawdowns: Vec<f64>) -> PathStats {
    let paths = finals.len();
    let below = finals.iter().filter(|x| **x < 1.0).count() as f64 / paths.max(1) as f64;
    finals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    drawdowns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    PathStats {
        paths,
        p5: percentile(&finals, 0.05),
        p25: percentile(&finals, 0.25),
        median: percentile(&finals, 0.50),
        p75: percentile(&finals, 0.75),
        p95: percentile(&finals, 0.95),
        median_worst_drawdown: percentile(&drawdowns, 0.50),
        drawdown_1_in_20: percentile(&drawdowns, 0.95),
        prob_below_start: below,
    }
}

/// Section 10: replay a bettor who wins with probability `win_p` on a
/// contract priced `price`, staking `stake_frac` of the current bankroll
/// each time. Bankroll starts at 1. Even money is price 0.5.
pub fn monte_carlo(
    win_p: f64,
    price: f64,
    stake_frac: f64,
    bets: usize,
    paths: usize,
    seed: u64,
) -> PathStats {
    let mut rng = Rng::new(seed);
    let payout = if price > 0.0 { 1.0 / price - 1.0 } else { 0.0 }; // profit per unit staked
    let mut finals = Vec::with_capacity(paths);
    let mut drawdowns = Vec::with_capacity(paths);
    for _ in 0..paths {
        let mut bank = 1.0_f64;
        let mut peak = 1.0_f64;
        let mut worst_dd = 0.0_f64;
        for _ in 0..bets {
            let stake = bank * stake_frac;
            if rng.bernoulli(win_p) {
                bank += stake * payout;
            } else {
                bank -= stake;
            }
            if bank <= 0.0 {
                bank = 0.0;
                worst_dd = 1.0;
                break;
            }
            peak = peak.max(bank);
            worst_dd = worst_dd.max(1.0 - bank / peak);
        }
        finals.push(bank);
        drawdowns.push(worst_dd);
    }
    summarize(finals, drawdowns)
}

/// Section 10 bootstrap: resample your own past trade returns (per unit
/// staked, e.g. +1.5 for a win at 40c, -1 for a loss) with replacement.
pub fn bootstrap(returns: &[f64], stake_frac: f64, paths: usize, seed: u64) -> PathStats {
    let mut rng = Rng::new(seed);
    let mut finals = Vec::with_capacity(paths);
    let mut drawdowns = Vec::with_capacity(paths);
    if returns.is_empty() {
        return summarize(vec![1.0], vec![0.0]);
    }
    for _ in 0..paths {
        let mut bank = 1.0_f64;
        let mut peak = 1.0_f64;
        let mut worst_dd = 0.0_f64;
        for _ in 0..returns.len() {
            let r = returns[rng.index(returns.len())];
            bank *= 1.0 + stake_frac * r;
            if bank <= 0.0 {
                bank = 0.0;
                worst_dd = 1.0;
                break;
            }
            peak = peak.max(bank);
            worst_dd = worst_dd.max(1.0 - bank / peak);
        }
        finals.push(bank);
        drawdowns.push(worst_dd);
    }
    summarize(finals, drawdowns)
}

/// Section 12 growth curve: expected log growth per bet at a stake share.
/// Full Kelly is the peak; twice Kelly has no growth; half Kelly keeps
/// about 75% of the growth with much smaller swings.
pub fn log_growth(win_p: f64, price: f64, stake_frac: f64) -> f64 {
    let payout = 1.0 / price - 1.0;
    let win = (1.0 + stake_frac * payout).max(1e-12).ln();
    let lose = (1.0 - stake_frac).max(1e-12).ln();
    win_p * win + (1.0 - win_p) * lose
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_variance_example() {
        // 55% win rate, even money, 2% stake, 500 bets. Guide median about
        // 2.46x, 5th percentile about 1.20x, median worst drawdown 24%.
        let s = monte_carlo(0.55, 0.5, 0.02, 500, 5000, 42);
        assert!(s.median > 1.9 && s.median < 3.1, "median={}", s.median);
        assert!(s.p5 > 0.8 && s.p5 < 1.7, "p5={}", s.p5);
        assert!(
            s.median_worst_drawdown > 0.15 && s.median_worst_drawdown < 0.35,
            "dd={}",
            s.median_worst_drawdown
        );
        assert!(s.prob_below_start < 0.08);
    }

    #[test]
    fn twice_kelly_loses() {
        // 55% even money: full Kelly is 10%, twice Kelly 20% has no growth.
        let full = log_growth(0.55, 0.5, 0.10);
        let half = log_growth(0.55, 0.5, 0.05);
        let twice = log_growth(0.55, 0.5, 0.20);
        assert!(full > half && half > 0.0);
        assert!((half / full - 0.75).abs() < 0.03);
        assert!(twice.abs() < 0.001, "twice={twice}");
        let s = monte_carlo(0.55, 0.5, 0.20, 500, 3000, 7);
        assert!(s.median < 1.2, "median={}", s.median);
    }

    #[test]
    fn bootstrap_reproduces_with_seed() {
        let returns = vec![1.5, -1.0, 1.5, -1.0, 0.8, -1.0, 2.0, -1.0];
        let a = bootstrap(&returns, 0.02, 1000, 99);
        let b = bootstrap(&returns, 0.02, 1000, 99);
        assert_eq!(a.median, b.median);
    }
}
