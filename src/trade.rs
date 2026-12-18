//! The decision engine and paper venue. Every candidate runs the same
//! loop from section 16: price, probability, edge, evidence, size.
//! A trade only exists when the gate passes; everything else is a pass
//! with the reason written down. Live venues plug in behind `Venue`;
//! the shipped venue is paper only, so no real money can move by accident.

use crate::grade::Evidence;
use crate::market::{annualized_return, kelly_yes, trade_gate, Quote, RiskConfig};

#[derive(Debug, Clone)]
pub struct Candidate {
    pub market_id: String,
    pub theme: String, // correlated bets share a theme and its cap
    pub outcome: String,
    pub model_p: f64, // your probability this outcome happens (YES)
    pub quote: Quote,
    pub days_to_resolution: f64,
    /// Prediction markets let you buy NO; a sportsbook only lets you back
    /// an outcome, so football candidates set this false.
    pub allow_no: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    BuyYes,
    BuyNo,
    Pass,
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub action: Action,
    pub market_id: String,
    pub theme: String,
    pub outcome: String,
    pub model_p: f64, // probability of the side being bought
    pub price: f64,   // ask paid for that side
    pub raw_edge: f64,
    pub net_edge: f64, // after fee, half spread and model error
    pub full_kelly: f64,
    pub stake: f64, // currency, after fraction, caps and evidence
    pub annualized: f64,
    pub reasons: Vec<String>,
}

/// Evaluate both sides of a binary market and pick the better one.
/// `theme_exposure_frac` is what you already have on this theme.
pub fn evaluate(
    candidate: &Candidate,
    bankroll: f64,
    risk: &RiskConfig,
    evidence: Evidence,
    theme_exposure_frac: f64,
) -> Decision {
    let mut sides = vec![(Action::BuyYes, candidate.model_p, candidate.quote.ask)];
    if candidate.allow_no {
        sides.push((
            Action::BuyNo,
            1.0 - candidate.model_p,
            candidate.quote.no_ask(),
        ));
    }
    let mut best: Option<Decision> = None;
    for (action, p, ask) in sides {
        let gate = trade_gate(p, ask, risk.fee, candidate.quote.spread(), risk.model_error);
        // Size on the shrunk probability: the model error that the
        // gate charges must also come out of Kelly, or sizing trusts
        // exactly the overconfidence the gate exists to discount.
        let shrunk_p = (p - risk.model_error).max(0.0);
        let full_kelly = kelly_yes(shrunk_p, ask, risk.fee);
        let mut reasons = Vec::new();
        if !gate.passes {
            reasons.push(format!(
                "gate failed: edge {:.3} does not beat fee + half spread + model error ({:.3})",
                gate.raw_edge, gate.costs
            ));
        }
        if gate.net_edge < risk.min_net_edge {
            reasons.push(format!(
                "net edge {:.3} below minimum {:.3}",
                gate.net_edge, risk.min_net_edge
            ));
        }
        let passes = gate.passes && gate.net_edge >= risk.min_net_edge && full_kelly > 0.0;
        let stake = if passes {
            let frac = (full_kelly * risk.kelly_fraction * evidence.size_multiplier())
                .min(risk.max_trade_frac)
                .min((risk.max_theme_frac - theme_exposure_frac).max(0.0));
            (bankroll * frac).max(0.0)
        } else {
            0.0
        };
        if passes && stake <= 0.0 {
            reasons.push("theme cap already full".to_string());
        }
        if passes && stake > 0.0 {
            reasons.push(format!(
                "edge {:.1}c survives costs; sizing at {:.0}% Kelly x {:.2} evidence, capped",
                gate.raw_edge * 100.0,
                risk.kelly_fraction * 100.0,
                evidence.size_multiplier()
            ));
        }
        let decision = Decision {
            action: if passes && stake > 0.0 {
                action
            } else {
                Action::Pass
            },
            market_id: candidate.market_id.clone(),
            theme: candidate.theme.clone(),
            outcome: candidate.outcome.clone(),
            model_p: p,
            price: ask,
            raw_edge: gate.raw_edge,
            net_edge: gate.net_edge,
            full_kelly,
            stake,
            annualized: annualized_return(shrunk_p, ask + risk.fee, candidate.days_to_resolution),
            reasons,
        };
        let better = match &best {
            None => true,
            Some(b) => decision.net_edge > b.net_edge,
        };
        if better {
            best = Some(decision);
        }
    }
    best.expect("two sides always evaluated")
}

/// Rank passing decisions by annualized return (section 13), not raw edge.
pub fn rank_by_annualized(decisions: &mut [Decision]) {
    decisions.sort_by(|a, b| {
        let rank = |d: &Decision| {
            if d.action == Action::Pass {
                f64::NEG_INFINITY
            } else {
                d.annualized
            }
        };
        rank(b).partial_cmp(&rank(a)).unwrap()
    });
}

/// A venue executes order intents. Implement this for a real exchange or
/// bookmaker API; the engine above never changes.
pub trait Venue {
    fn name(&self) -> &str;
    fn balance(&self) -> f64;
    fn place(&mut self, decision: &Decision) -> Result<String, String>;
}

#[derive(Debug, Clone)]
pub struct Position {
    pub market_id: String,
    pub theme: String,
    pub outcome: String,
    pub side: Action,
    pub price: f64,
    pub stake: f64,
    pub shares: f64,
    pub settled: Option<bool>, // true if the bought side won
}

impl Position {
    pub fn profit(&self) -> Option<f64> {
        self.settled.map(|won| {
            if won {
                self.shares - self.stake
            } else {
                -self.stake
            }
        })
    }
}

/// Paper venue: full accounting, no real money. This is the default and
/// the only venue shipped; section 17 says weak evidence does not size
/// up, and paper is where evidence gets earned.
#[derive(Debug, Clone)]
pub struct PaperVenue {
    pub cash: f64,
    pub positions: Vec<Position>,
    next_id: u64,
}

impl PaperVenue {
    pub fn new(starting_cash: f64) -> Self {
        Self {
            cash: starting_cash,
            positions: Vec::new(),
            next_id: 1,
        }
    }

    pub fn theme_exposure_frac(&self, theme: &str, bankroll: f64) -> f64 {
        if bankroll <= 0.0 {
            return 0.0;
        }
        self.positions
            .iter()
            .filter(|p| p.theme == theme && p.settled.is_none())
            .map(|p| p.stake)
            .sum::<f64>()
            / bankroll
    }

    /// Settle by winning side, so opposite-side positions on the same
    /// market settle opposite ways.
    pub fn settle_side(&mut self, market_id: &str, winning_side: Action) -> f64 {
        let mut paid = 0.0;
        for p in self.positions.iter_mut() {
            if p.market_id == market_id && p.settled.is_none() {
                let won = p.side == winning_side;
                p.settled = Some(won);
                if won {
                    paid += p.shares;
                    self.cash += p.shares;
                }
            }
        }
        paid
    }

    pub fn settle_yes(&mut self, market_id: &str, yes_won: bool) -> f64 {
        self.settle_side(
            market_id,
            if yes_won {
                Action::BuyYes
            } else {
                Action::BuyNo
            },
        )
    }

    pub fn realized_profit(&self) -> f64 {
        self.positions.iter().filter_map(|p| p.profit()).sum()
    }
}

impl Venue for PaperVenue {
    fn name(&self) -> &str {
        "paper"
    }
    fn balance(&self) -> f64 {
        self.cash
    }
    fn place(&mut self, decision: &Decision) -> Result<String, String> {
        if decision.action == Action::Pass {
            return Err("decision is a pass, nothing to place".into());
        }
        if decision.stake <= 0.0 {
            return Err("stake is zero".into());
        }
        if decision.stake > self.cash {
            return Err(format!(
                "stake {:.2} exceeds cash {:.2}",
                decision.stake, self.cash
            ));
        }
        if decision.price <= 0.0 || decision.price >= 1.0 {
            return Err("price outside (0, 1)".into());
        }
        if decision.net_edge <= 0.0 {
            return Err(
                "decision does not clear the gate; venue refuses forged or stale decisions".into(),
            );
        }
        if decision.model_p <= decision.price {
            return Err("model probability does not beat price".into());
        }
        self.cash -= decision.stake;
        let id = format!("paper-{}", self.next_id);
        self.next_id += 1;
        self.positions.push(Position {
            market_id: decision.market_id.clone(),
            theme: decision.theme.clone(),
            outcome: decision.outcome.clone(),
            side: decision.action,
            price: decision.price,
            stake: decision.stake,
            shares: decision.stake / decision.price,
            settled: None,
        });
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(model_p: f64, bid: f64, ask: f64) -> Candidate {
        Candidate {
            market_id: "m1".into(),
            theme: "test".into(),
            outcome: "YES".into(),
            model_p,
            quote: Quote::new(bid, ask),
            days_to_resolution: 30.0,
            allow_no: true,
        }
    }

    #[test]
    fn strong_edge_buys_yes_capped() {
        let risk = RiskConfig::default();
        let d = evaluate(
            &candidate(0.48, 0.38, 0.40),
            1000.0,
            &risk,
            Evidence::Profit,
            0.0,
        );
        assert_eq!(d.action, Action::BuyYes);
        // Shrunk p 0.45, cost 0.41 with fee: full Kelly 6.8%,
        // quarter Kelly x 0.5 evidence = 0.85% of 1000.
        assert!((d.stake - 8.47).abs() < 0.1, "stake={}", d.stake);
    }

    #[test]
    fn noise_edge_passes_with_reason() {
        let risk = RiskConfig::default();
        // Model 48%, price 46c: edge inside model error, skip (guide).
        let d = evaluate(
            &candidate(0.48, 0.44, 0.46),
            1000.0,
            &risk,
            Evidence::Profit,
            0.0,
        );
        assert_eq!(d.action, Action::Pass);
        assert_eq!(d.stake, 0.0);
        assert!(!d.reasons.is_empty());
    }

    #[test]
    fn overpriced_yes_buys_no() {
        let risk = RiskConfig::default();
        let d = evaluate(
            &candidate(0.30, 0.40, 0.42),
            1000.0,
            &risk,
            Evidence::EdgeOverPrice,
            0.0,
        );
        assert_eq!(d.action, Action::BuyNo);
        assert!((d.price - 0.60).abs() < 1e-9); // NO ask = 1 - YES bid
    }

    #[test]
    fn paper_venue_accounting() {
        let risk = RiskConfig::default();
        let d = evaluate(
            &candidate(0.48, 0.38, 0.40),
            1000.0,
            &risk,
            Evidence::Profit,
            0.0,
        );
        let mut venue = PaperVenue::new(1000.0);
        let id = venue.place(&d).unwrap();
        assert_eq!(id, "paper-1");
        assert!((venue.balance() - (1000.0 - d.stake)).abs() < 1e-9);
        assert!(venue.theme_exposure_frac("test", 1000.0) > 0.0);
        venue.settle_yes("m1", true);
        assert!(venue.realized_profit() > 0.0);
        assert!(venue.balance() > 1000.0);
        // A pass cannot be placed.
        let pass = evaluate(
            &candidate(0.48, 0.44, 0.46),
            1000.0,
            &risk,
            Evidence::Profit,
            0.0,
        );
        assert!(venue.place(&pass).is_err());
    }
}
