//! Edgewise: a statistics-first prediction market and football trading
//! model, built rule by rule from "How to Use Statistics to Win on
//! Prediction Markets" (@jasperbellx).
//!
//! The loop (section 16): price -> probability -> edge -> evidence -> size,
//! updating after every result.
//!
//! - `prob`: base rates, Bayes in log odds, Beta shrinkage (04)
//! - `market`: price as probability, overround, edge, gate, Kelly,
//!   fractional Kelly with theme caps, annualized return (01, 02, 03,
//!   11, 12, 13)
//! - `grade`: Brier, log loss, calibration, favorite-longshot bias,
//!   t statistics, trades needed, Bonferroni, deflated Sharpe, CLV,
//!   evidence levels (05, 06, 07, 08, 09, 17)
//! - `sim`: Monte Carlo variance, bootstrap, Kelly growth curve (10, 12)
//! - `football`: Elo plus shrunk attack/defence strengths (xG-weighted),
//!   rest and availability context, Poisson score
//!   matrix with Dixon-Coles correction, 1X2 / totals / BTTS, in-play
//! - `dixon_coles`: maximum-likelihood Dixon-Coles fit with time decay
//! - `btc`: the 15 minute digital option worked case (15)
//! - `trade`: candidate evaluation, ranking, paper venue, `Venue` trait
//! - `journal`: forecast log, grading, trial log, one-page strategy
//!   check, walk-forward football backtest (16)
//!
//! Paper trading only. Nothing here places a real bet; a live venue
//! plugs in behind `trade::Venue` once the evidence earns it.

pub mod btc;
pub mod dixon_coles;
pub mod football;
pub mod grade;
pub mod journal;
pub mod market;
pub mod polymarket;
pub mod prob;
pub mod sim;
pub mod trade;
