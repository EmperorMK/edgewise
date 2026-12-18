//! Maximum-likelihood Dixon-Coles fit. Instead of attack/defence ratios
//! from raw goal counts, fit every team's attack and defence, home
//! advantage and the low-score correlation rho jointly by maximizing
//! the weighted log-likelihood of past scorelines, with exponential
//! time decay so recent matches count more. Analytic gradients, Adam
//! optimizer, ridge prior pulling strengths toward league average.
//!
//! log lambda_home = mu + home_adv + attack[home] + defence[away]
//! log lambda_away = mu + attack[away] + defence[home]
//! defence is weakness: positive concedes more.

use crate::football::{date_to_days, markets_from_lambdas, FootballMarkets, MatchResult};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct DcModel {
    pub mu: f64,
    pub home_adv: f64,
    pub rho: f64,
    pub attack: HashMap<String, f64>,
    pub defence: HashMap<String, f64>,
    pub log_likelihood: f64,
    pub matches_fitted: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct DcConfig {
    /// Days for a match's weight to halve. 365 is a common choice.
    pub half_life_days: f64,
    /// Ridge strength on attack/defence (prior toward average).
    pub ridge: f64,
    pub iterations: usize,
    pub learning_rate: f64,
    /// Weight on xG in a pseudo-likelihood: when xG is present, the
    /// Poisson mean is also scored against xG as if fractional goals.
    /// 0 is the classic goals-only fit.
    pub xg_weight: f64,
}

impl Default for DcConfig {
    fn default() -> Self {
        Self {
            half_life_days: 365.0,
            ridge: 0.001,
            iterations: 400,
            learning_rate: 0.05,
            xg_weight: 0.0,
        }
    }
}

struct Prepared {
    home: usize,
    away: usize,
    hg: f64,
    ag: f64,
    home_xg: Option<f64>,
    away_xg: Option<f64>,
    weight: f64,
}

fn log_factorial(k: f64) -> f64 {
    // Only integer goals reach here; xG terms use the same form with the
    // constant dropped, which does not affect the optimum.
    if k <= 1.0 {
        0.0
    } else {
        (2..=(k as u32)).map(|i| (i as f64).ln()).sum()
    }
}

/// Weighted negative log-likelihood and gradient.
/// Parameter layout: [mu, home_adv, rho_raw, attack..., defence...]
/// rho = -0.25 + 0.30 * sigmoid(rho_raw), keeping it in [-0.25, 0.05].
fn loss_and_grad(
    params: &[f64],
    data: &[Prepared],
    n_teams: usize,
    ridge: f64,
    xg_weight: f64,
) -> (f64, Vec<f64>) {
    let mu = params[0];
    let home_adv = params[1];
    let rho = -0.25 + 0.30 * crate::prob::sigmoid(params[2]);
    let drho_draw =
        0.30 * crate::prob::sigmoid(params[2]) * (1.0 - crate::prob::sigmoid(params[2]));
    let att = &params[3..3 + n_teams];
    let def = &params[3 + n_teams..3 + 2 * n_teams];
    let mut grad = vec![0.0; params.len()];
    let mut loss = 0.0;
    let total_weight: f64 = data.iter().map(|d| d.weight).sum();

    for d in data {
        let log_lh = mu + home_adv + att[d.home] + def[d.away];
        let log_la = mu + att[d.away] + def[d.home];
        let lh = log_lh.exp();
        let la = log_la.exp();

        // Effective goals: blend actual goals with xG when asked.
        let (gh, ga) = match (d.home_xg, d.away_xg) {
            (Some(hx), Some(ax)) if xg_weight > 0.0 => (
                (1.0 - xg_weight) * d.hg + xg_weight * hx,
                (1.0 - xg_weight) * d.ag + xg_weight * ax,
            ),
            _ => (d.hg, d.ag),
        };

        // Poisson log-likelihood (constants kept for reporting).
        let mut ll =
            gh * log_lh - lh - log_factorial(d.hg) + ga * log_la - la - log_factorial(d.ag);
        // d ll / d log lambda
        let mut dll_dloglh = gh - lh;
        let mut dll_dlogla = ga - la;
        let mut dll_drho = 0.0;

        // Dixon-Coles tau for low scores, only on actual integer scores.
        let (h, a) = (d.hg as u32, d.ag as u32);
        let tau = match (h, a) {
            (0, 0) => 1.0 - lh * la * rho,
            (0, 1) => 1.0 + lh * rho,
            (1, 0) => 1.0 + la * rho,
            (1, 1) => 1.0 - rho,
            _ => 1.0,
        };
        if tau > 1e-9 && tau != 1.0 {
            ll += tau.ln();
            let (dtau_dlh, dtau_dla, dtau_drho) = match (h, a) {
                (0, 0) => (-la * rho, -lh * rho, -lh * la),
                (0, 1) => (rho, 0.0, lh),
                (1, 0) => (0.0, rho, la),
                (1, 1) => (0.0, 0.0, -1.0),
                _ => (0.0, 0.0, 0.0),
            };
            dll_dloglh += lh * dtau_dlh / tau;
            dll_dlogla += la * dtau_dla / tau;
            dll_drho += dtau_drho / tau;
        }

        let w = d.weight / total_weight;
        loss -= w * ll;
        // Gradient of loss = -w * d ll / d param.
        grad[0] -= w * (dll_dloglh + dll_dlogla);
        grad[1] -= w * dll_dloglh;
        grad[2] -= w * dll_drho * drho_draw;
        grad[3 + d.home] -= w * dll_dloglh;
        grad[3 + n_teams + d.away] -= w * dll_dloglh;
        grad[3 + d.away] -= w * dll_dlogla;
        grad[3 + n_teams + d.home] -= w * dll_dlogla;
    }

    // Ridge prior toward average, and centering is handled by the prior.
    for i in 0..2 * n_teams {
        loss += ridge * params[3 + i] * params[3 + i];
        grad[3 + i] += 2.0 * ridge * params[3 + i];
    }
    (loss, grad)
}

impl DcModel {
    pub fn fit(results: &[MatchResult], config: &DcConfig) -> Self {
        let mut teams: Vec<String> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for r in results {
            for t in [&r.home, &r.away] {
                if !index.contains_key(t) {
                    index.insert(t.clone(), teams.len());
                    teams.push(t.clone());
                }
            }
        }
        let n = teams.len().max(1);
        let last_day = results
            .iter()
            .filter_map(|r| date_to_days(&r.date))
            .max()
            .unwrap_or(0);
        let data: Vec<Prepared> = results
            .iter()
            .map(|r| {
                let age = date_to_days(&r.date)
                    .map(|d| (last_day - d) as f64)
                    .unwrap_or(0.0);
                Prepared {
                    home: index[&r.home],
                    away: index[&r.away],
                    hg: r.home_goals as f64,
                    ag: r.away_goals as f64,
                    home_xg: r.home_xg,
                    away_xg: r.away_xg,
                    weight: 0.5f64.powf(age / config.half_life_days.max(1.0)),
                }
            })
            .collect();

        // mu for about 1.25 goals, home advantage about 1.3x.
        let mut params = vec![0.0; 3 + 2 * n];
        params[0] = 0.22;
        params[1] = 0.28;
        params[2] = -0.5; // rho near -0.14 to start, optimizer decides

        // Adam.
        let (mut m, mut v) = (vec![0.0; params.len()], vec![0.0; params.len()]);
        let (b1, b2, eps) = (0.9, 0.999, 1e-8);
        for step in 1..=config.iterations {
            let (_, grad) = loss_and_grad(&params, &data, n, config.ridge, config.xg_weight);
            for i in 0..params.len() {
                m[i] = b1 * m[i] + (1.0 - b1) * grad[i];
                v[i] = b2 * v[i] + (1.0 - b2) * grad[i] * grad[i];
                let m_hat = m[i] / (1.0 - b1.powi(step as i32));
                let v_hat = v[i] / (1.0 - b2.powi(step as i32));
                params[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
            }
        }
        let (loss, _) = loss_and_grad(&params, &data, n, config.ridge, config.xg_weight);

        let attack: HashMap<String, f64> = teams
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), params[3 + i]))
            .collect();
        let defence: HashMap<String, f64> = teams
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), params[3 + n + i]))
            .collect();
        Self {
            mu: params[0],
            home_adv: params[1],
            rho: -0.25 + 0.30 * crate::prob::sigmoid(params[2]),
            attack,
            defence,
            log_likelihood: -loss,
            matches_fitted: results.len(),
        }
    }

    pub fn expected_goals(&self, home: &str, away: &str) -> (f64, f64) {
        let att_h = self.attack.get(home).copied().unwrap_or(0.0);
        let def_a = self.defence.get(away).copied().unwrap_or(0.0);
        let att_a = self.attack.get(away).copied().unwrap_or(0.0);
        let def_h = self.defence.get(home).copied().unwrap_or(0.0);
        (
            (self.mu + self.home_adv + att_h + def_a)
                .exp()
                .clamp(0.05, 6.0),
            (self.mu + att_a + def_h).exp().clamp(0.05, 6.0),
        )
    }

    pub fn markets(&self, home: &str, away: &str) -> FootballMarkets {
        let (lh, la) = self.expected_goals(home, away);
        markets_from_lambdas(lh, la, self.rho)
    }

    pub fn markets_context(
        &self,
        home: &str,
        away: &str,
        context: &crate::football::MatchContext,
    ) -> FootballMarkets {
        let (lh, la) = self.expected_goals(home, away);
        let (lh, la) = context.adjust(lh, la);
        markets_from_lambdas(lh, la, self.rho)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::football::MatchResult;

    fn result(home: &str, away: &str, hg: u32, ag: u32, day: u32) -> MatchResult {
        MatchResult {
            date: format!("2026-01-{day:02}"),
            home: home.into(),
            away: away.into(),
            home_goals: hg,
            away_goals: ag,
            odds: None,
            closing_odds: None,
            home_xg: None,
            away_xg: None,
        }
    }

    #[test]
    fn gradient_matches_numeric() {
        let data = vec![
            Prepared {
                home: 0,
                away: 1,
                hg: 0.0,
                ag: 0.0,
                home_xg: None,
                away_xg: None,
                weight: 1.0,
            },
            Prepared {
                home: 1,
                away: 0,
                hg: 2.0,
                ag: 1.0,
                home_xg: None,
                away_xg: None,
                weight: 0.5,
            },
            Prepared {
                home: 0,
                away: 1,
                hg: 1.0,
                ag: 1.0,
                home_xg: None,
                away_xg: None,
                weight: 1.0,
            },
        ];
        let params = vec![0.22, 0.28, -0.5, 0.3, -0.2, -0.1, 0.25];
        let (_, grad) = loss_and_grad(&params, &data, 2, 0.01, 0.0);
        for i in 0..params.len() {
            let mut up = params.clone();
            up[i] += 1e-6;
            let mut down = params.clone();
            down[i] -= 1e-6;
            let numeric = (loss_and_grad(&up, &data, 2, 0.01, 0.0).0
                - loss_and_grad(&down, &data, 2, 0.01, 0.0).0)
                / 2e-6;
            assert!(
                (grad[i] - numeric).abs() < 1e-4,
                "param {i}: {} vs {numeric}",
                grad[i]
            );
        }
    }

    #[test]
    fn fit_recovers_strong_team_and_home_advantage() {
        let mut results = Vec::new();
        for i in 0..30 {
            let day = (i % 28) + 1;
            results.push(result("Strong", "Weak", 3, 0, day));
            results.push(result("Weak", "Strong", 1, 2, day));
            results.push(result("Mid", "Weak", 2, 0, day));
            results.push(result("Weak", "Mid", 1, 1, day));
            results.push(result("Strong", "Mid", 2, 0, day));
            results.push(result("Mid", "Strong", 1, 1, day));
        }
        let model = DcModel::fit(&results, &DcConfig::default());
        assert!(model.attack["Strong"] > model.attack["Weak"] + 0.5);
        assert!(model.defence["Weak"] > model.defence["Strong"]);
        assert!(model.home_adv > 0.0);
        assert!(model.rho >= -0.25 && model.rho <= 0.05);
        let m = model.markets("Strong", "Weak");
        assert!(m.home_win > 0.6, "home_win={}", m.home_win);
        assert!((m.home_win + m.draw + m.away_win - 1.0).abs() < 1e-9);
    }
}
