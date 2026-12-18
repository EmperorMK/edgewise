//! Market prices as probabilities. Guide sections 01, 02, 03, 11, 12, 13.

use crate::prob::clamp_prob;

/// A two-sided quote on a YES contract that pays 1.
#[derive(Debug, Clone, Copy)]
pub struct Quote {
    pub bid: f64, // what you get when you sell YES
    pub ask: f64, // what you pay to buy YES
}

impl Quote {
    /// Reject crossed or out-of-range quotes instead of clamping them
    /// into looking tradeable.
    pub fn try_new(bid: f64, ask: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&bid) || !(0.0..=1.0).contains(&ask) {
            return Err(format!("quote outside [0, 1]: bid {bid}, ask {ask}"));
        }
        if bid > ask {
            return Err(format!("crossed book: bid {bid} above ask {ask}"));
        }
        Ok(Self { bid, ask })
    }
    pub fn new(bid: f64, ask: f64) -> Self {
        Self {
            bid: bid.clamp(0.0, 1.0),
            ask: ask.clamp(0.0, 1.0),
        }
    }
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) / 2.0
    }
    pub fn spread(&self) -> f64 {
        (self.ask - self.bid).max(0.0)
    }
    /// Buying NO is the mirror trade: its ask is 1 minus the YES bid.
    pub fn no_ask(&self) -> f64 {
        1.0 - self.bid
    }
}

/// Decimal sports odds to the raw implied probability (before overround).
pub fn decimal_odds_to_prob(odds: f64) -> f64 {
    if odds <= 1.0 {
        return 1.0;
    }
    1.0 / odds
}

pub fn prob_to_decimal_odds(p: f64) -> f64 {
    1.0 / clamp_prob(p)
}

/// Section 02: the overround is how far the asks sum past 1.
pub fn overround(prices: &[f64]) -> f64 {
    prices.iter().sum::<f64>() - 1.0
}

/// Proportional removal: fair_i = c_i / S. Spreads the margin evenly.
pub fn fair_probabilities(prices: &[f64]) -> Vec<f64> {
    let s: f64 = prices.iter().sum();
    if s <= 0.0 {
        return vec![];
    }
    prices.iter().map(|c| c / s).collect()
}

/// Power removal: find k with sum(c_i^k) = 1. The guide warns more margin
/// often sits in the cheap outcomes; the power method loads more of the
/// correction onto longshots than the proportional method does.
pub fn fair_probabilities_power(prices: &[f64]) -> Vec<f64> {
    let s: f64 = prices.iter().sum();
    if s <= 0.0 || prices.is_empty() {
        return vec![];
    }
    if (s - 1.0).abs() < 1e-12 {
        return prices.to_vec();
    }
    let f = |k: f64| prices.iter().map(|c| c.powf(k)).sum::<f64>() - 1.0;
    // f is decreasing in k for prices in (0,1). Bracket and bisect.
    let (mut lo, mut hi) = (0.01_f64, 50.0_f64);
    if f(lo) < 0.0 {
        return fair_probabilities(prices);
    }
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k = (lo + hi) / 2.0;
    let raw: Vec<f64> = prices.iter().map(|c| c.powf(k)).collect();
    fair_probabilities(&raw)
}

/// Section 02 arbitrage: all asks sum below 1, so buying every YES costs
/// less than the guaranteed payout of 1. Returns profit per set before
/// fees, or None. Depth and fees still have to be checked by the caller.
pub fn arbitrage_profit(asks: &[f64], fee_per_leg: f64) -> Option<f64> {
    let cost: f64 = asks.iter().sum::<f64>() + fee_per_leg * asks.len() as f64;
    if cost < 1.0 {
        Some(1.0 - cost)
    } else {
        None
    }
}

/// Section 03: edge and expected value for one share.
pub fn edge(model_p: f64, price: f64) -> f64 {
    model_p - price
}
pub fn expected_return(model_p: f64, price: f64) -> f64 {
    if price <= 0.0 {
        return 0.0;
    }
    (model_p - price) / price
}

/// The section 03 trade gate. Convention, stated once: edge is
/// measured against the ask, which already contains the spread, so
/// costs are fee plus model error. The guide's half-spread term is
/// the same charge expressed against the mid: p - mid - half_spread
/// equals p - ask. Charging both double-counts the spread and
/// selects only extreme disagreements. `spread` is accepted for
/// reporting and must not be charged again here.
#[derive(Debug, Clone, Copy)]
pub struct Gate {
    pub raw_edge: f64,
    pub costs: f64,
    pub net_edge: f64,
    pub passes: bool,
}

pub fn trade_gate(model_p: f64, ask: f64, fee: f64, spread: f64, model_error: f64) -> Gate {
    let raw_edge = model_p - ask;
    let _ = spread; // already inside the ask, see convention above
    let costs = fee + model_error;
    Gate {
        raw_edge,
        costs,
        net_edge: raw_edge - costs,
        passes: raw_edge > costs,
    }
}

/// Section 11 Kelly, computed after fees at the price you can really get.
/// Buy YES: f* = (p - c) / (1 - c), with c including the fee.
pub fn kelly_yes(model_p: f64, ask: f64, fee: f64) -> f64 {
    let c = ask + fee;
    if c >= 1.0 || model_p <= c {
        return 0.0;
    }
    ((model_p - c) / (1.0 - c)).clamp(0.0, 1.0)
}

/// Buy NO: f* = (c - p) / c where p and c are the YES probability and price.
pub fn kelly_no(model_p_yes: f64, yes_price: f64, fee: f64) -> f64 {
    // Mirror into a YES trade on NO: p_no = 1 - p, ask_no = 1 - yes bid.
    // Here yes_price is the YES bid, so the NO ask is 1 - yes_price.
    kelly_yes(1.0 - model_p_yes, 1.0 - yes_price, fee)
}

/// Kelly for a sports bet at decimal odds: f* = (p * odds - 1) / (odds - 1).
pub fn kelly_decimal_odds(model_p: f64, odds: f64) -> f64 {
    if odds <= 1.0 {
        return 0.0;
    }
    ((model_p * odds - 1.0) / (odds - 1.0)).clamp(0.0, 1.0)
}

/// Section 12: use a quarter to a half of Kelly, then cap each topic and
/// each single trade. Take the smallest of the numbers.
#[derive(Debug, Clone, Copy)]
pub struct RiskConfig {
    pub kelly_fraction: f64, // 0.25 to 0.5 per the guide
    pub max_trade_frac: f64, // hard cap on one trade, share of bankroll
    pub max_theme_frac: f64, // cap on correlated bets on one theme
    pub model_error: f64,    // how wrong your p can plausibly be
    pub fee: f64,            // per share
    pub min_net_edge: f64,   // extra hurdle past the gate
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            kelly_fraction: 0.25,
            max_trade_frac: 0.05,
            max_theme_frac: 0.15,
            model_error: 0.03,
            // Conservative nonzero default: a gate that assumes free
            // trading contradicts section 03. Venues with no explicit
            // fee (bookmaker odds carry the margin in the price) set
            // fee 0 explicitly and say why.
            fee: 0.01,
            min_net_edge: 0.0,
        }
    }
}

impl RiskConfig {
    /// Stake in currency for a YES buy, given current theme exposure.
    pub fn stake_yes(
        &self,
        bankroll: f64,
        model_p: f64,
        ask: f64,
        theme_exposure_frac: f64,
    ) -> f64 {
        self.stake_yes_evidence(
            bankroll,
            model_p,
            ask,
            theme_exposure_frac,
            crate::grade::Evidence::WinRate,
        )
    }

    /// One sizing rule everywhere: Kelly on the model-error-shrunk
    /// probability, fractional, evidence-scaled, capped.
    pub fn stake_yes_evidence(
        &self,
        bankroll: f64,
        model_p: f64,
        ask: f64,
        theme_exposure_frac: f64,
        evidence: crate::grade::Evidence,
    ) -> f64 {
        let shrunk = (model_p - self.model_error).max(0.0);
        let full = kelly_yes(shrunk, ask, self.fee);
        let frac = (full * self.kelly_fraction * evidence.size_multiplier())
            .min(self.max_trade_frac)
            .min((self.max_theme_frac - theme_exposure_frac).max(0.0));
        (bankroll * frac).max(0.0)
    }
}

/// Section 13: time costs money. Annualized expected return so a small
/// edge that pays in a month can be ranked against one that pays in a year.
pub fn annualized_return(model_p: f64, price: f64, days_to_resolution: f64) -> f64 {
    if price <= 0.0 || days_to_resolution <= 0.0 {
        return 0.0;
    }
    let r = model_p / price - 1.0;
    if r <= -1.0 {
        return -1.0;
    }
    (1.0 + r).powf(365.0 / days_to_resolution) - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overround_example_from_guide() {
        let asks = [0.40, 0.35, 0.30];
        assert!((overround(&asks) - 0.05).abs() < 1e-12);
        let fair = fair_probabilities(&asks);
        assert!((fair[0] - 0.381).abs() < 1e-3);
        assert!((fair[1] - 0.333).abs() < 1e-3);
        assert!((fair[2] - 0.286).abs() < 1e-3);
        assert!((fair.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn power_method_loads_longshots() {
        let asks = [0.90, 0.15];
        let prop = fair_probabilities(&asks);
        let power = fair_probabilities_power(&asks);
        assert!((power.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // Longshot fair probability is lower under power removal.
        assert!(power[1] < prop[1]);
    }

    #[test]
    fn arbitrage_example_from_guide() {
        assert!((arbitrage_profit(&[0.30, 0.33, 0.32], 0.0).unwrap() - 0.05).abs() < 1e-12);
        assert!(arbitrage_profit(&[0.40, 0.35, 0.30], 0.0).is_none());
        assert!(arbitrage_profit(&[0.30, 0.33, 0.32], 0.02).is_none());
    }

    #[test]
    fn edge_and_gate() {
        // Guide: price 40c, true chance 48%, edge 8c, return 20%.
        assert!((edge(0.48, 0.40) - 0.08).abs() < 1e-12);
        assert!((expected_return(0.48, 0.40) - 0.20).abs() < 1e-12);
        // 3 point edge with 5 point model error is noise: gate fails.
        assert!(!trade_gate(0.48, 0.46, 0.0, 0.0, 0.05).passes);
        assert!(trade_gate(0.48, 0.40, 0.01, 0.02, 0.03).passes);
    }

    #[test]
    fn kelly_table_from_guide() {
        assert!((kelly_yes(0.48, 0.40, 0.0) - 0.1333).abs() < 1e-3);
        assert!((kelly_no(0.30, 0.40, 0.0) - 0.25).abs() < 1e-9);
        assert!((kelly_yes(0.95, 0.90, 0.0) - 0.50).abs() < 1e-9);
        assert_eq!(kelly_yes(0.40, 0.40, 0.0), 0.0);
        // Decimal odds form agrees: p=0.48 at odds 2.5 is price 0.40.
        assert!((kelly_decimal_odds(0.48, 2.5) - kelly_yes(0.48, 0.40, 0.0)).abs() < 1e-9);
    }

    #[test]
    fn annualized_example_from_guide() {
        // Buy at 95c, believe 98%: R = 3.2%. 30 days is about 46% a year,
        // 300 days about 3.9% a year.
        assert!((annualized_return(0.98, 0.95, 30.0) - 0.46).abs() < 0.01);
        assert!((annualized_return(0.98, 0.95, 300.0) - 0.039).abs() < 0.005);
    }

    #[test]
    fn fractional_kelly_caps() {
        let risk = RiskConfig::default();
        // Shrunk p 0.96 vs cost 0.51: full Kelly about 92%, quarter
        // Kelly x win-rate evidence 0.25 still exceeds the 5% trade cap.
        assert!((risk.stake_yes(1000.0, 0.99, 0.50, 0.0) - 50.0).abs() < 1e-9);
        // Theme already at 14% of the 15% cap: only 1% of room left.
        assert!((risk.stake_yes(1000.0, 0.99, 0.50, 0.14) - 10.0).abs() < 1e-9);
        assert_eq!(risk.stake_yes(1000.0, 0.99, 0.50, 0.15), 0.0);
    }
}
