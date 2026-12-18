//! Section 15 worked case: a 15 minute BTC market is a digital option.
//! P(up) = N(d2), d2 = ln(S / K) / (sigma * sqrt(tau)).

use crate::prob::normal_cdf;

#[derive(Debug, Clone, Copy)]
pub struct DigitalOption {
    pub prob_up: f64,
    pub d2: f64,
    pub sigma_sqrt_tau: f64,
}

/// `spot` is the price now, `strike` the window open, `annual_vol` yearly
/// volatility (0.50 for 50%), `minutes_left` time to resolution.
pub fn prob_up(spot: f64, strike: f64, annual_vol: f64, minutes_left: f64) -> DigitalOption {
    let tau_years = minutes_left / 525_600.0; // 1 minute = 1/525,600 year
    let sigma_sqrt_tau = annual_vol * tau_years.sqrt();
    if sigma_sqrt_tau <= 0.0 || spot <= 0.0 || strike <= 0.0 {
        return DigitalOption {
            prob_up: if spot > strike { 1.0 } else { 0.0 },
            d2: 0.0,
            sigma_sqrt_tau,
        };
    }
    let d2 = (spot / strike).ln() / sigma_sqrt_tau;
    DigitalOption {
        prob_up: normal_cdf(d2),
        d2,
        sigma_sqrt_tau,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::market::kelly_yes;

    #[test]
    fn guide_example() {
        // sigma 50%/yr, 5 minutes left, BTC 0.10% above K: P about 0.74.
        // YES at 0.65 gives 9c edge, Kelly 25.7%, half Kelly about 12.9%.
        let r = prob_up(100_100.0, 100_000.0, 0.50, 5.0);
        assert!((r.sigma_sqrt_tau - 0.00154).abs() < 0.00005);
        assert!((r.d2 - 0.65).abs() < 0.02);
        assert!((r.prob_up - 0.74).abs() < 0.01);
        let edge = r.prob_up - 0.65;
        assert!((edge - 0.09).abs() < 0.01);
        assert!((kelly_yes(r.prob_up, 0.65, 0.0) - 0.257).abs() < 0.01);
    }

    #[test]
    fn at_strike_is_a_coin_flip() {
        let r = prob_up(100_000.0, 100_000.0, 0.50, 15.0);
        assert!((r.prob_up - 0.5).abs() < 1e-6);
    }
}
