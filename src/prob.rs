//! Probability primitives. Guide sections 01, 04 and 15.

/// Clamp into the open interval (0, 1) so logs and odds never explode.
pub fn clamp_prob(p: f64) -> f64 {
    if p.is_nan() {
        return 0.5;
    }
    p.clamp(1e-9, 1.0 - 1e-9)
}

pub fn logit(p: f64) -> f64 {
    let p = clamp_prob(p);
    (p / (1.0 - p)).ln()
}

pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Bayes in log odds (section 04): each piece of evidence adds
/// ln[P(evidence | true) / P(evidence | false)] to the prior log odds.
pub fn bayes_update(prior: f64, likelihood_ratios: &[f64]) -> f64 {
    let mut lo = logit(prior);
    for lr in likelihood_ratios {
        if *lr > 0.0 && lr.is_finite() {
            lo += lr.ln();
        }
    }
    sigmoid(lo)
}

/// Beta shrinkage (section 04). A Beta(2,2) prior acts like 4 imaginary
/// trades split evenly, so 7 wins from 10 reads as 64.3%, not 70%.
#[derive(Debug, Clone, Copy)]
pub struct BetaPrior {
    pub alpha: f64,
    pub beta: f64,
}

impl Default for BetaPrior {
    fn default() -> Self {
        Self {
            alpha: 2.0,
            beta: 2.0,
        }
    }
}

impl BetaPrior {
    pub fn posterior_mean(&self, wins: f64, losses: f64) -> f64 {
        (self.alpha + wins) / (self.alpha + self.beta + wins + losses)
    }
    /// Posterior standard deviation: how unsure the shrunk estimate still is.
    pub fn posterior_sd(&self, wins: f64, losses: f64) -> f64 {
        let a = self.alpha + wins;
        let b = self.beta + losses;
        let n = a + b;
        (a * b / (n * n * (n + 1.0))).sqrt()
    }
}

/// Standard normal CDF via the Abramowitz and Stegun erf approximation.
pub fn normal_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.2316419 * x.abs());
    let poly = t
        * (0.319381530
            + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    let tail = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt() * poly;
    if x >= 0.0 {
        1.0 - tail
    } else {
        tail
    }
}

/// Inverse standard normal CDF (Acklam's approximation).
#[allow(clippy::excessive_precision)] // published coefficients
pub fn normal_quantile(p: f64) -> f64 {
    let p = clamp_prob(p);
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239e0,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

pub fn std_dev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64).sqrt()
}

pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinkage_matches_guide() {
        let p = BetaPrior::default().posterior_mean(7.0, 3.0);
        assert!((p - 9.0 / 14.0).abs() < 1e-12);
    }

    #[test]
    fn bayes_log_odds_adds() {
        // Prior 50%, evidence twice as likely if true: posterior 2/3.
        assert!((bayes_update(0.5, &[2.0]) - 2.0 / 3.0).abs() < 1e-9);
        assert!((bayes_update(0.5, &[2.0, 2.0]) - 0.8).abs() < 1e-9);
    }

    #[test]
    fn normal_roundtrip() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-3);
        assert!((normal_quantile(0.975) - 1.96).abs() < 1e-2);
        assert!((normal_cdf(normal_quantile(0.01)) - 0.01).abs() < 1e-3);
    }
}
