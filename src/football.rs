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

        let h = self.team_mut(&r.home);
        h.matches += 1.0;
        h.goals_for += r.home_goals as f64;
        h.goals_against += r.away_goals as f64;
        let a = self.team_mut(&r.away);
        a.matches += 1.0;
        a.goals_for += r.away_goals as f64;
        a.goals_against += r.home_goals as f64;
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
/// is how much of your own model you keep, 0.5 is a sane start and it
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
/// [,closing_home,closing_draw,closing_away]]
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
        let parse_odds = |t: (Option<usize>, Option<usize>, Option<usize>)| match t {
            (Some(a), Some(b), Some(c)) => {
                let v = [get(a), get(b), get(c)];
                let parsed: Vec<f64> = v.iter().filter_map(|s| s.parse().ok()).collect();
                if parsed.len() == 3 && parsed.iter().all(|o| *o > 1.0) {
                    Some([parsed[0], parsed[1], parsed[2]])
                } else {
                    None
                }
            }
            _ => None,
        };
        out.push(MatchResult {
            date: get(i_date).to_string(),
            home: get(i_home).to_string(),
            away: get(i_away).to_string(),
            home_goals: parse_goals(i_hg)?,
            away_goals: parse_goals(i_ag)?,
            odds: parse_odds(odds_idx),
            closing_odds: parse_odds(closing_idx),
        });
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
        let mut decayed = FootballModel::default();
        decayed.decay_per_match = 0.95;
        for r in &results {
            decayed.update(r);
        }
        let undecayed = FootballModel::fit(&results);
        assert!(decayed.attack("Strong") < undecayed.attack("Strong"));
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
