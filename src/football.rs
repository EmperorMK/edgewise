//! Football model. The guide's rules applied to a sport:
//! start from a base rate (league scoring), shrink small samples toward
//! it (section 04), remove the bookmaker overround before comparing
//! (section 02), and blend toward the market, because the market price
//! is a good first guess and your model error is real (sections 01, 03).
//!
//! Model: attack/defence strengths from goals, expected goals for each
//! side, a Poisson score matrix with the Dixon-Coles low-score
//! correction, and Elo ratings as a second opinion. Markets priced from
//! the matrix: 1X2, over/under, both teams to score, correct score.
//! In-play probabilities rescale the remaining expected goals.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct MatchResult {
    pub date: String,
    pub home: String,
    pub away: String,
    pub home_goals: u32,
    pub away_goals: u32,
    /// Optional decimal 1X2 odds at the time, for backtests against the market.
    pub odds: Option<[f64; 3]>,
    /// Optional closing decimal 1X2 odds, for CLV.
    pub closing_odds: Option<[f64; 3]>,
    /// Optional expected goals. When present, strengths learn from a
    /// blend of goals and xG instead of goals alone: xG is the less
    /// noisy measure of how a team actually played.
    pub home_xg: Option<f64>,
    pub away_xg: Option<f64>,
}

/// Days since civil epoch for a YYYY-MM-DD date (Howard Hinnant's
/// algorithm), for rest-day arithmetic without a date crate.
pub fn date_to_days(date: &str) -> Option<i64> {
    let mut parts = date.split('-');
    let y: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let d: i64 = parts.next()?.parse().ok()?;
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146097 + doe)
}

/// Match context the base model cannot see: rest and squad availability
/// (lineups and injuries summarized as a multiplier on attacking output,
/// 1.0 is a full-strength side, 0.92 a key attacker missing, and so on).
/// Availability has no free historical dataset, so it is an input the
/// caller supplies from team news, not something fitted here.
#[derive(Debug, Clone, Copy)]
pub struct MatchContext {
    pub home_rest_days: Option<f64>,
    pub away_rest_days: Option<f64>,
    pub home_availability: f64,
    pub away_availability: f64,
    /// Expected-goals change per rest day away from a 5-day baseline,
    /// capped. Default 0: raw EPL data shows a small, confounded rest
    /// effect, so the coefficient is fitted by backtest, not assumed.
    pub rest_coef: f64,
}

impl Default for MatchContext {
    fn default() -> Self {
        Self {
            home_rest_days: None,
            away_rest_days: None,
            home_availability: 1.0,
            away_availability: 1.0,
            rest_coef: 0.0,
        }
    }
}

impl MatchContext {
    pub fn rest_factor(&self, rest_days: Option<f64>) -> f64 {
        match rest_days {
            None => 1.0,
            Some(days) => {
                let capped = days.clamp(2.0, 8.0);
                1.0 + self.rest_coef * (capped - 5.0)
            }
        }
    }
    /// Apply rest and availability to expected goals.
    pub fn adjust(&self, lambda_home: f64, lambda_away: f64) -> (f64, f64) {
        (
            (lambda_home
                * self.rest_factor(self.home_rest_days)
                * self.home_availability.clamp(0.1, 1.5))
            .max(0.01),
            (lambda_away
                * self.rest_factor(self.away_rest_days)
                * self.away_availability.clamp(0.1, 1.5))
            .max(0.01),
        )
    }
}

#[derive(Debug, Clone, Default)]
struct TeamStats {
    matches: f64,
    goals_for: f64,
    goals_against: f64,
    elo: f64,
}

#[derive(Debug, Clone)]
pub struct FootballModel {
    teams: HashMap<String, TeamStats>,
    pub home_goals_per_match: f64,
    pub away_goals_per_match: f64,
    pub matches_seen: usize,
    /// Matches of prior added before trusting a team's own numbers.
    pub shrinkage_matches: f64,
    /// Dixon-Coles rho. Negative values lift 0-0 and 1-1, as in real data.
    pub rho: f64,
    pub elo_home_advantage: f64,
    /// Per-match decay on team goal counts. 1.0 never forgets; 0.997
    /// halves the weight of a match after about 231 further matches,
    /// so last season's squad stops dominating this season's strengths.
    pub decay_per_match: f64,
    /// Weight on xG versus goals when learning strengths, 0 to 1.
    /// Only applies to matches that carry xG.
    pub xg_weight: f64,
}

impl Default for FootballModel {
    fn default() -> Self {
        Self {
            teams: HashMap::new(),
            // Typical top-flight base rates, replaced by the data as it arrives.
            home_goals_per_match: 1.55,
            away_goals_per_match: 1.15,
            matches_seen: 0,
            shrinkage_matches: 5.0,
            rho: -0.08,
            elo_home_advantage: 60.0,
            decay_per_match: 0.997, // tuned on EPL 2021-25, see BACKTEST.md
            xg_weight: 1.0,         // pure xG when present, see BACKTEST.md
        }
    }
}

fn poisson_pmf(lambda: f64, k: u32) -> f64 {
    if lambda <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    // Iterative form avoids factorials and stays stable for small k.
    let mut p = (-lambda).exp();
    for i in 1..=k {
        p *= lambda / i as f64;
    }
    p
}

impl FootballModel {
    pub fn fit(results: &[MatchResult]) -> Self {
        let mut model = Self::default();
        for r in results {
            model.update(r);
        }
        model
    }

    fn team_mut(&mut self, name: &str) -> &mut TeamStats {
        self.teams.entry(name.to_string()).or_insert(TeamStats {
            matches: 0.0,
            goals_for: 0.0,
            goals_against: 0.0,
            elo: 1500.0,
        })
    }

    /// Walk-forward safe: call this only with matches already played.
    pub fn update(&mut self, r: &MatchResult) {
        if self.decay_per_match < 1.0 {
            for t in self.teams.values_mut() {
                t.matches *= self.decay_per_match;
                t.goals_for *= self.decay_per_match;
                t.goals_against *= self.decay_per_match;
            }
        }
        // League base rates with a prior of 20 matches at the defaults,
        // so a handful of early results cannot swing them wildly.
        let prior = 20.0;
        let n = self.matches_seen as f64;
        self.home_goals_per_match =
            (self.home_goals_per_match * (prior + n) + r.home_goals as f64) / (prior + n + 1.0);
        self.away_goals_per_match =
            (self.away_goals_per_match * (prior + n) + r.away_goals as f64) / (prior + n + 1.0);
        self.matches_seen += 1;

        // Elo with goal-difference multiplier.
        let home_elo = self.team_mut(&r.home).elo;
        let away_elo = self.team_mut(&r.away).elo;
        let expected_home =
            1.0 / (1.0 + 10f64.powf(-(home_elo + self.elo_home_advantage - away_elo) / 400.0));
        let actual_home = match r.home_goals.cmp(&r.away_goals) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Less => 0.0,
        };
        let gd = (r.home_goals as i32 - r.away_goals as i32).abs();
        let multiplier = match gd {
            0 | 1 => 1.0,
            2 => 1.5,
            _ => (11.0 + gd as f64) / 8.0,
        };
        let delta = 20.0 * multiplier * (actual_home - expected_home);
        self.team_mut(&r.home).elo += delta;
        self.team_mut(&r.away).elo -= delta;

        let w = self.xg_weight.clamp(0.0, 1.0);
        let eff_home = match r.home_xg {
            Some(xg) => (1.0 - w) * r.home_goals as f64 + w * xg,
            None => r.home_goals as f64,
        };
        let eff_away = match r.away_xg {
            Some(xg) => (1.0 - w) * r.away_goals as f64 + w * xg,
            None => r.away_goals as f64,
        };
        let h = self.team_mut(&r.home);
        h.matches += 1.0;
        h.goals_for += eff_home;
        h.goals_against += eff_away;
        let a = self.team_mut(&r.away);
        a.matches += 1.0;
        a.goals_for += eff_away;
        a.goals_against += eff_home;
    }

    pub fn elo(&self, team: &str) -> f64 {
        self.teams.get(team).map(|t| t.elo).unwrap_or(1500.0)
    }

    pub fn matches_played(&self, team: &str) -> f64 {
        self.teams.get(team).map(|t| t.matches).unwrap_or(0.0)
    }

    /// Attack strength relative to league average (1.0 is average),
    /// shrunk toward 1.0 by the prior matches (section 04 shrinkage).
    pub fn attack(&self, team: &str) -> f64 {
        let league = (self.home_goals_per_match + self.away_goals_per_match) / 2.0;
        match self.teams.get(team) {
            None => 1.0,
            Some(t) => {
                let k = self.shrinkage_matches;
                ((t.goals_for + k * league) / (t.matches + k)) / league
            }
        }
    }

    /// Defence weakness relative to league average: above 1.0 concedes
    /// more than average, so it multiplies the opponent's expected goals.
    pub fn defence_weakness(&self, team: &str) -> f64 {
        let league = (self.home_goals_per_match + self.away_goals_per_match) / 2.0;
        match self.teams.get(team) {
            None => 1.0,
            Some(t) => {
                let k = self.shrinkage_matches;
                ((t.goals_against + k * league) / (t.matches + k)) / league
            }
        }
    }

    /// Expected goals (lambda) for home and away.
    pub fn expected_goals(&self, home: &str, away: &str) -> (f64, f64) {
        let lambda_home =
            self.home_goals_per_match * self.attack(home) * self.defence_weakness(away);
        let lambda_away =
            self.away_goals_per_match * self.attack(away) * self.defence_weakness(home);
        (lambda_home.clamp(0.05, 6.0), lambda_away.clamp(0.05, 6.0))
    }

    /// Score probability matrix, home goals by away goals, 0..=10 each,
    /// Dixon-Coles corrected and normalized.
    pub fn score_matrix(&self, home: &str, away: &str) -> Vec<Vec<f64>> {
        let (lh, la) = self.expected_goals(home, away);
        self.matrix_from_lambdas(lh, la)
    }

    #[allow(clippy::needless_range_loop)] // h and a are the scoreline
    fn matrix_from_lambdas(&self, lh: f64, la: f64) -> Vec<Vec<f64>> {
        let max = 10usize;
        let mut m = vec![vec![0.0; max + 1]; max + 1];
        let mut total = 0.0;
        for h in 0..=max {
            for a in 0..=max {
                let mut p = poisson_pmf(lh, h as u32) * poisson_pmf(la, a as u32);
                // Dixon-Coles tau for the four low-score cells.
                let tau = match (h, a) {
                    (0, 0) => 1.0 - lh * la * self.rho,
                    (0, 1) => 1.0 + lh * self.rho,
                    (1, 0) => 1.0 + la * self.rho,
                    (1, 1) => 1.0 - self.rho,
                    _ => 1.0,
                };
                p *= tau.max(0.0);
                m[h][a] = p;
                total += p;
            }
        }
        if total > 0.0 {
            for row in m.iter_mut() {
                for cell in row.iter_mut() {
                    *cell /= total;
                }
            }
        }
        m
    }

    pub fn markets(&self, home: &str, away: &str) -> FootballMarkets {
        markets_from_matrix(&self.score_matrix(home, away), 0, 0)
    }

    pub fn markets_context(
        &self,
        home: &str,
        away: &str,
        context: &MatchContext,
    ) -> FootballMarkets {
        let (lh, la) = self.expected_goals(home, away);
        let (lh, la) = context.adjust(lh, la);
        markets_from_lambdas(lh, la, self.rho)
    }

    /// In-play 1X2 and totals given the minute, current score and red
    /// cards. Remaining expected goals scale with time left; a red card
    /// cuts the short-handed side's rate and lifts the opponent's.
    /// These multipliers are approximations, labelled as such.
    #[allow(clippy::too_many_arguments)]
    pub fn live_markets(
        &self,
        home: &str,
        away: &str,
        minute: f64,
        home_score: u32,
        away_score: u32,
        home_reds: u32,
        away_reds: u32,
    ) -> FootballMarkets {
        let (lh, la) = self.expected_goals(home, away);
        let frac_left = ((90.0 - minute) / 90.0).clamp(0.0, 1.0);
        let red_adj = |own: u32, opp: u32| 0.75f64.powi(own as i32) * 1.15f64.powi(opp as i32);
        let lh_left = lh * frac_left * red_adj(home_reds, away_reds);
        let la_left = la * frac_left * red_adj(away_reds, home_reds);
        let matrix = self.matrix_from_lambdas(lh_left.max(0.001), la_left.max(0.001));
        markets_from_matrix(&matrix, home_score, away_score)
    }

    /// Elo win expectancy for the home side (draws count half).
    pub fn elo_expectancy(&self, home: &str, away: &str) -> f64 {
        1.0 / (1.0
            + 10f64.powf(-(self.elo(home) + self.elo_home_advantage - self.elo(away)) / 400.0))
    }
}

#[derive(Debug, Clone)]
pub struct FootballMarkets {
    pub home_win: f64,
    pub draw: f64,
    pub away_win: f64,
    pub over_2_5: f64,
    pub under_2_5: f64,
    pub btts_yes: f64,
    pub btts_no: f64,
    /// Most likely scorelines, best first.
    pub top_scores: Vec<((u32, u32), f64)>,
}

impl FootballMarkets {
    pub fn one_x_two(&self) -> [f64; 3] {
        [self.home_win, self.draw, self.away_win]
    }
}

#[allow(clippy::needless_range_loop)] // h and a are the scoreline
/// Markets from expected goals and a Dixon-Coles rho. Shared by the
/// strengths model and the maximum-likelihood Dixon-Coles fit.
pub fn markets_from_lambdas(lambda_home: f64, lambda_away: f64, rho: f64) -> FootballMarkets {
    let max = 10usize;
    let mut m = vec![vec![0.0; max + 1]; max + 1];
    let mut total = 0.0;
    for h in 0..=max {
        for a in 0..=max {
            let mut p = poisson_pmf(lambda_home, h as u32) * poisson_pmf(lambda_away, a as u32);
            let tau = match (h, a) {
                (0, 0) => 1.0 - lambda_home * lambda_away * rho,
                (0, 1) => 1.0 + lambda_home * rho,
                (1, 0) => 1.0 + lambda_away * rho,
                (1, 1) => 1.0 - rho,
                _ => 1.0,
            };
            p *= tau.max(0.0);
            m[h][a] = p;
            total += p;
        }
    }
    if total > 0.0 {
        for row in m.iter_mut() {
            for cell in row.iter_mut() {
                *cell /= total;
            }
        }
    }
    markets_from_matrix(&m, 0, 0)
}

fn markets_from_matrix(m: &[Vec<f64>], base_home: u32, base_away: u32) -> FootballMarkets {
    let (mut hw, mut dr, mut aw, mut over, mut btts) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut scores: Vec<((u32, u32), f64)> = Vec::new();
    for (h, row) in m.iter().enumerate() {
        for (a, p) in row.iter().enumerate() {
            let fh = base_home + h as u32;
            let fa = base_away + a as u32;
            match fh.cmp(&fa) {
                std::cmp::Ordering::Greater => hw += p,
                std::cmp::Ordering::Equal => dr += p,
                std::cmp::Ordering::Less => aw += p,
            }
            if fh + fa >= 3 {
                over += p;
            }
            if fh >= 1 && fa >= 1 {
                btts += p;
            }
            scores.push(((fh, fa), *p));
        }
    }
    scores.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
    scores.truncate(5);
    FootballMarkets {
        home_win: hw,
        draw: dr,
        away_win: aw,
        over_2_5: over,
        under_2_5: 1.0 - over,
        btts_yes: btts,
        btts_no: 1.0 - btts,
        top_scores: scores,
    }
}

/// Blend model probabilities toward the market's fair probabilities.
/// The market is a good first guess (section 01); a raw goals model that
/// disagrees wildly with it is usually the one that is wrong. `weight`
/// is how much of your own model you keep, 0.25 is the tuned default, see BACKTEST.md and it
/// should only rise with out-of-sample evidence (section 17).
pub fn blend_with_market(model: &[f64], market_fair: &[f64], weight: f64) -> Vec<f64> {
    let w = weight.clamp(0.0, 1.0);
    let blended: Vec<f64> = model
        .iter()
        .zip(market_fair.iter())
        .map(|(m, k)| w * m + (1.0 - w) * k)
        .collect();
    crate::market::fair_probabilities(&blended)
}

/// Parse results CSV. Header row required; columns:
/// date,home,away,home_goals,away_goals[,odds_home,odds_draw,odds_away
/// [,closing_home,closing_draw,closing_away[,home_xg,away_xg]]]
/// Team names must not contain commas.
pub fn parse_results_csv(text: &str) -> Result<Vec<MatchResult>, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or("empty csv")?;
    let cols: Vec<&str> = header.split(',').map(|c| c.trim()).collect();
    let idx = |name: &str| cols.iter().position(|c| *c == name);
    let (i_date, i_home, i_away, i_hg, i_ag) = (
        idx("date").unwrap_or(0),
        idx("home").ok_or("missing home column")?,
        idx("away").ok_or("missing away column")?,
        idx("home_goals").ok_or("missing home_goals column")?,
        idx("away_goals").ok_or("missing away_goals column")?,
    );
    let odds_idx = (idx("odds_home"), idx("odds_draw"), idx("odds_away"));
    let xg_idx = (idx("home_xg"), idx("away_xg"));
    let closing_idx = (
        idx("closing_home"),
        idx("closing_draw"),
        idx("closing_away"),
    );
    let mut out = Vec::new();
    for (n, line) in lines.enumerate() {
        let f: Vec<&str> = line.split(',').map(|c| c.trim()).collect();
        let get = |i: usize| f.get(i).copied().unwrap_or("");
        let parse_goals = |i: usize| {
            get(i)
                .parse::<u32>()
                .map_err(|_| format!("line {}: bad goals value", n + 2))
        };
        // Malformed odds fail loudly; silently dropping them would
        // change which matches get graded without anyone noticing.
        let parse_odds =
            |t: (Option<usize>, Option<usize>, Option<usize>)| -> Result<Option<[f64; 3]>, String> {
                match t {
                    (Some(a), Some(b), Some(c)) => {
                        let v = [get(a), get(b), get(c)];
                        if v.iter().all(|s| s.is_empty()) {
                            return Ok(None);
                        }
                        let mut parsed = [0.0; 3];
                        for (i, cell) in v.iter().enumerate() {
                            parsed[i] = cell.parse::<f64>().map_err(|_| {
                                format!("line {}: malformed odds value {cell}", n + 2)
                            })?;
                            if parsed[i] <= 1.0 {
                                return Err(format!(
                                    "line {}: decimal odds must exceed 1, got {}",
                                    n + 2,
                                    parsed[i]
                                ));
                            }
                        }
                        Ok(Some(parsed))
                    }
                    _ => Ok(None),
                }
            };
        let date = get(i_date).to_string();
        let date_ok = date_to_days(&date).is_some() && {
            let parts: Vec<i64> = date.split('-').filter_map(|x| x.parse().ok()).collect();
            parts.len() == 3
                && (1990..=2100).contains(&parts[0])
                && (1..=12).contains(&parts[1])
                && (1..=31).contains(&parts[2])
        };
        if !date_ok {
            return Err(format!("line {}: bad date {date}, want YYYY-MM-DD", n + 2));
        }
        out.push(MatchResult {
            date,
            home: get(i_home).to_string(),
            away: get(i_away).to_string(),
            home_goals: parse_goals(i_hg)?,
            away_goals: parse_goals(i_ag)?,
            odds: parse_odds(odds_idx)?,
            closing_odds: parse_odds(closing_idx)?,
            home_xg: match xg_idx.0 {
                Some(i) if !get(i).is_empty() => Some(
                    get(i)
                        .parse::<f64>()
                        .ok()
                        .filter(|v| *v >= 0.0)
                        .ok_or_else(|| format!("line {}: bad home_xg", n + 2))?,
                ),
                _ => None,
            },
            away_xg: match xg_idx.1 {
                Some(i) if !get(i).is_empty() => Some(
                    get(i)
                        .parse::<f64>()
                        .ok()
                        .filter(|v| *v >= 0.0)
                        .ok_or_else(|| format!("line {}: bad away_xg", n + 2))?,
                ),
                _ => None,
            },
        });
    }
    // Duplicates would double-count a match in training and grading.
    let mut seen = std::collections::HashSet::new();
    for r in &out {
        let key = format!("{}|{}|{}", r.date, r.home, r.away);
        if !seen.insert(key.clone()) {
            return Err(format!("duplicate match in csv: {key}"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(home: &str, away: &str, hg: u32, ag: u32) -> MatchResult {
        MatchResult {
            date: "2026-01-01".into(),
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
    fn probabilities_sum_to_one() {
        let model = FootballModel::default();
        let m = model.markets("A", "B");
        assert!((m.home_win + m.draw + m.away_win - 1.0).abs() < 1e-9);
        assert!((m.over_2_5 + m.under_2_5 - 1.0).abs() < 1e-9);
        // Home advantage: unknown teams, home side favoured, draw near 25%.
        assert!(m.home_win > m.away_win);
        assert!(m.draw > 0.20 && m.draw < 0.32, "draw={}", m.draw);
    }

    #[test]
    fn strong_team_is_favoured_and_elo_moves() {
        let mut results = Vec::new();
        for _ in 0..10 {
            results.push(result("Strong", "Weak", 3, 0));
            results.push(result("Weak", "Strong", 0, 2));
        }
        let model = FootballModel::fit(&results);
        assert!(model.elo("Strong") > model.elo("Weak") + 100.0);
        assert!(model.attack("Strong") > 1.2);
        let m = model.markets("Strong", "Weak");
        assert!(m.home_win > 0.65, "home_win={}", m.home_win);
        assert!(model.elo_expectancy("Strong", "Weak") > 0.7);
    }

    #[test]
    fn shrinkage_pulls_small_samples() {
        // One 5-0 win must not make attack strength explode.
        let model = FootballModel::fit(&[result("New", "Old", 5, 0)]);
        assert!(model.attack("New") < 2.0, "attack={}", model.attack("New"));
        assert_eq!(model.attack("Unknown"), 1.0);
    }

    #[test]
    fn live_late_lead_is_nearly_safe() {
        let model = FootballModel::default();
        let early = model.live_markets("A", "B", 5.0, 1, 0, 0, 0);
        let late = model.live_markets("A", "B", 88.0, 1, 0, 0, 0);
        assert!(late.home_win > early.home_win);
        assert!(late.home_win > 0.9, "late={}", late.home_win);
        // A red card hurts the leading side.
        let red = model.live_markets("A", "B", 60.0, 1, 0, 1, 0);
        let no_red = model.live_markets("A", "B", 60.0, 1, 0, 0, 0);
        assert!(red.home_win < no_red.home_win);
    }

    #[test]
    fn blend_moves_toward_market() {
        let blended = blend_with_market(&[0.60, 0.25, 0.15], &[0.45, 0.28, 0.27], 0.5);
        assert!((blended[0] - 0.525).abs() < 1e-9);
        assert!((blended.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn decay_forgets_old_strength() {
        let mut results = Vec::new();
        for _ in 0..20 {
            results.push(result("Strong", "Weak", 3, 0));
        }
        for _ in 0..20 {
            results.push(result("Strong", "Weak", 0, 1));
        }
        let mut decayed = FootballModel {
            decay_per_match: 0.95,
            ..FootballModel::default()
        };
        for r in &results {
            decayed.update(r);
        }
        let undecayed = FootballModel::fit(&results);
        assert!(decayed.attack("Strong") < undecayed.attack("Strong"));
    }

    #[test]
    fn xg_strengths_learn_from_chances_not_finishing() {
        // Same goals, very different xG: the xG model must rate the
        // team creating chances above the team riding its luck.
        let mut lucky = Vec::new();
        let mut creating = Vec::new();
        for _ in 0..10 {
            let mut r = result("Lucky", "Opp", 1, 0);
            r.home_xg = Some(0.4);
            r.away_xg = Some(1.8);
            lucky.push(r);
            let mut r = result("Creating", "Opp", 1, 0);
            r.home_xg = Some(2.4);
            r.away_xg = Some(0.5);
            creating.push(r);
        }
        let m1 = FootballModel::fit(&lucky);
        let m2 = FootballModel::fit(&creating);
        assert!(m2.attack("Creating") > m1.attack("Lucky") + 0.3);
        assert!(m2.defence_weakness("Creating") < m1.defence_weakness("Lucky"));
    }

    #[test]
    fn rest_and_availability_adjust_lambdas() {
        let ctx = MatchContext {
            home_rest_days: Some(2.0),
            away_rest_days: Some(8.0),
            home_availability: 0.9,
            away_availability: 1.0,
            rest_coef: 0.01,
        };
        let (lh, la) = ctx.adjust(2.0, 1.0);
        assert!((lh - 2.0 * 0.97 * 0.9).abs() < 1e-9);
        assert!((la - 1.03).abs() < 1e-9);
        assert_eq!(
            date_to_days("2026-01-08").unwrap() - date_to_days("2026-01-01").unwrap(),
            7
        );
    }

    #[test]
    fn csv_parsing() {
        let csv = "date,home,away,home_goals,away_goals,odds_home,odds_draw,odds_away\n\
                   2026-01-01,Arsenal,Chelsea,2,1,2.10,3.40,3.60\n\
                   2026-01-02,Liverpool,City,0,0,,,\n";
        let rows = parse_results_csv(csv).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].odds, Some([2.10, 3.40, 3.60]));
        assert_eq!(rows[1].odds, None);
    }
}
