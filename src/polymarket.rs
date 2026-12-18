//! Polymarket paper scanner: stale and mispriced markets, no orders.
//!
//! Data comes from the public Gamma API. Zero-dependency Rust has no
//! TLS, so fetching shells out to curl; parsing and signal logic are
//! pure and tested offline with `--file`.
//!
//! Signals, in order of how much they can be trusted:
//! - `neg_risk_arb`: in a neg-risk event, selling every YES leg when
//!   the bids sum above 1 locks a profit regardless of who wins,
//!   including an unlisted winner. Buying every leg below 1 only locks
//!   if an "Other" outcome makes the set exhaustive; without it the
//!   gap is the implied price of an unlisted winner, reported as
//!   `implied_residual`, not arbitrage.
//! - `wide_spread`: spread wide enough that providing liquidity earns
//!   real money per fill, if adverse selection does not take it back.
//! - `stale_book`: last trade far outside the current book, or a mid
//!   unchanged since the previous scan while volume traded.
//! - `longshot_bias` / `favorite_bias`: extreme prices far from
//!   expiry, where the favorite-longshot bias lives (guide section 06).
//!   Candidates for measurement, not trades: the bias size must be
//!   fitted from resolved markets before sizing anything.
//!
//! Every signal is journaled to CSV with its entry prices so a later
//! scan can grade closing line value (section 09) before real money.

use std::collections::HashMap;

// ---------- minimal JSON ----------

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            Json::Str(s) => s.parse().ok(),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> bool {
        matches!(self, Json::Bool(true))
    }
    pub fn as_arr(&self) -> Option<&Vec<Json>> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
}

pub fn parse_json(input: &str) -> Result<Json, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let value = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing data at byte {pos}"));
    }
    Ok(value)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_value(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    skip_ws(b, pos);
    match b.get(*pos) {
        Some(b'{') => {
            *pos += 1;
            let mut pairs = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Ok(Json::Obj(pairs));
            }
            loop {
                skip_ws(b, pos);
                let key = match parse_value(b, pos)? {
                    Json::Str(s) => s,
                    _ => return Err(format!("object key not a string at {pos}")),
                };
                skip_ws(b, pos);
                if b.get(*pos) != Some(&b':') {
                    return Err(format!("expected ':' at {pos}"));
                }
                *pos += 1;
                let value = parse_value(b, pos)?;
                pairs.push((key, value));
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b'}') => {
                        *pos += 1;
                        return Ok(Json::Obj(pairs));
                    }
                    _ => return Err(format!("expected ',' or '}}' at {pos}")),
                }
            }
        }
        Some(b'[') => {
            *pos += 1;
            let mut items = Vec::new();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(Json::Arr(items));
            }
            loop {
                items.push(parse_value(b, pos)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b']') => {
                        *pos += 1;
                        return Ok(Json::Arr(items));
                    }
                    _ => return Err(format!("expected ',' or ']' at {pos}")),
                }
            }
        }
        Some(b'"') => Ok(Json::Str(parse_string(b, pos)?)),
        Some(b't') => expect_lit(b, pos, "true", Json::Bool(true)),
        Some(b'f') => expect_lit(b, pos, "false", Json::Bool(false)),
        Some(b'n') => expect_lit(b, pos, "null", Json::Null),
        Some(_) => parse_number(b, pos),
        None => Err("unexpected end of input".into()),
    }
}

fn expect_lit(b: &[u8], pos: &mut usize, lit: &str, value: Json) -> Result<Json, String> {
    if b[*pos..].starts_with(lit.as_bytes()) {
        *pos += lit.len();
        Ok(value)
    } else {
        Err(format!("bad literal at {pos}"))
    }
}

fn parse_number(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    let start = *pos;
    while *pos < b.len() && matches!(b[*pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
        *pos += 1;
    }
    std::str::from_utf8(&b[start..*pos])
        .map_err(|e| e.to_string())?
        .parse::<f64>()
        .map(Json::Num)
        .map_err(|e| e.to_string())
}

fn parse_string(b: &[u8], pos: &mut usize) -> Result<String, String> {
    // b[*pos] is the opening quote.
    *pos += 1;
    let mut out = String::new();
    loop {
        match b.get(*pos) {
            None => return Err("unterminated string".into()),
            Some(b'"') => {
                *pos += 1;
                return Ok(out);
            }
            Some(b'\\') => {
                *pos += 1;
                match b.get(*pos) {
                    Some(b'n') => out.push('\n'),
                    Some(b't') => out.push('\t'),
                    Some(b'r') => out.push('\r'),
                    Some(b'b') => out.push('\u{0008}'),
                    Some(b'f') => out.push('\u{000C}'),
                    Some(b'u') => {
                        let hex =
                            std::str::from_utf8(b.get(*pos + 1..*pos + 5).ok_or("bad \\u escape")?)
                                .map_err(|e| e.to_string())?;
                        let mut code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        *pos += 4;
                        // Surrogate pair.
                        if (0xD800..0xDC00).contains(&code)
                            && b.get(*pos + 1) == Some(&b'\\')
                            && b.get(*pos + 2) == Some(&b'u')
                        {
                            let hex2 = std::str::from_utf8(
                                b.get(*pos + 3..*pos + 7).ok_or("bad surrogate")?,
                            )
                            .map_err(|e| e.to_string())?;
                            let low = u32::from_str_radix(hex2, 16).map_err(|e| e.to_string())?;
                            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            *pos += 6;
                        }
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                    Some(&c) => out.push(c as char),
                    None => return Err("unterminated escape".into()),
                }
                *pos += 1;
            }
            Some(&first) => {
                // Copy one UTF-8 char, sized by its leading byte.
                let len = if first < 0x80 {
                    1
                } else if first >= 0xF0 {
                    4
                } else if first >= 0xE0 {
                    3
                } else {
                    2
                };
                let slice = b.get(*pos..*pos + len).ok_or("bad utf8")?;
                out.push_str(std::str::from_utf8(slice).map_err(|e| e.to_string())?);
                *pos += len;
            }
        }
    }
}

// ---------- market model ----------

#[derive(Debug, Clone)]
pub struct PolyMarket {
    pub id: String,
    pub question: String,
    pub slug: String,
    pub group_item: String,
    pub best_bid: Option<f64>,
    pub best_ask: Option<f64>,
    pub last_trade: Option<f64>,
    pub liquidity: f64,
    pub volume_24h: f64,
    pub end_date: String,
    pub neg_risk: bool,
    pub neg_risk_other: bool,
    pub closed: bool,
    /// First outcome's price from `outcomePrices`; only a resolution
    /// payoff when `closed` is true.
    pub outcome_price: Option<f64>,
    pub event_id: String,
    pub event_title: String,
}

impl PolyMarket {
    pub fn mid(&self) -> Option<f64> {
        match (self.best_bid, self.best_ask) {
            (Some(b), Some(a)) => Some((a + b) / 2.0),
            _ => self.last_trade,
        }
    }
    pub fn spread(&self) -> Option<f64> {
        match (self.best_bid, self.best_ask) {
            (Some(b), Some(a)) => Some(a - b),
            _ => None,
        }
    }
    pub fn from_json(v: &Json) -> Option<Self> {
        let event = v
            .get("events")
            .and_then(|e| e.as_arr())
            .and_then(|a| a.first());
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            question: v
                .get("question")
                .and_then(|q| q.as_str())
                .unwrap_or("")
                .to_string(),
            slug: v
                .get("slug")
                .and_then(|q| q.as_str())
                .unwrap_or("")
                .to_string(),
            group_item: v
                .get("groupItemTitle")
                .and_then(|q| q.as_str())
                .unwrap_or("")
                .to_string(),
            best_bid: v.get("bestBid").and_then(|x| x.as_f64()),
            best_ask: v.get("bestAsk").and_then(|x| x.as_f64()),
            last_trade: v.get("lastTradePrice").and_then(|x| x.as_f64()),
            liquidity: v.get("liquidity").and_then(|x| x.as_f64()).unwrap_or(0.0),
            volume_24h: v.get("volume24hr").and_then(|x| x.as_f64()).unwrap_or(0.0),
            end_date: v
                .get("endDate")
                .and_then(|q| q.as_str())
                .unwrap_or("")
                .to_string(),
            neg_risk: v.get("negRisk").map(|x| x.as_bool()).unwrap_or(false),
            neg_risk_other: v.get("negRiskOther").map(|x| x.as_bool()).unwrap_or(false),
            closed: v.get("closed").map(|x| x.as_bool()).unwrap_or(false),
            // YES payoff: find the Yes outcome by name, never assume
            // it sits at index 0.
            outcome_price: {
                let outcomes = v
                    .get("outcomes")
                    .and_then(|x| x.as_str())
                    .and_then(|t| parse_json(t).ok());
                let prices = v
                    .get("outcomePrices")
                    .and_then(|x| x.as_str())
                    .and_then(|t| parse_json(t).ok());
                match (outcomes, prices) {
                    (Some(o), Some(pr)) => {
                        let yes_idx = o.as_arr().and_then(|arr| {
                            arr.iter().position(|x| {
                                x.as_str()
                                    .map(|t| t.eq_ignore_ascii_case("yes"))
                                    .unwrap_or(false)
                            })
                        });
                        match (yes_idx, pr.as_arr()) {
                            (Some(i), Some(arr)) => arr.get(i).and_then(|x| x.as_f64()),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            },
            event_id: event
                .and_then(|e| e.get("id"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            event_title: event
                .and_then(|e| e.get("title"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }
}

pub fn parse_markets(json_text: &str) -> Result<Vec<PolyMarket>, String> {
    let value = parse_json(json_text)?;
    let arr = value.as_arr().ok_or("expected a JSON array of markets")?;
    Ok(arr.iter().filter_map(PolyMarket::from_json).collect())
}

/// Parse one neg-risk event object into all its markets, closed
/// included, for resolution grading.
pub fn parse_event_markets_all(json_text: &str) -> Result<(String, Vec<PolyMarket>), String> {
    let value = parse_json(json_text)?;
    let title = value
        .get("title")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let markets = value
        .get("markets")
        .and_then(|m| m.as_arr())
        .map(|arr| arr.iter().filter_map(PolyMarket::from_json).collect())
        .unwrap_or_default();
    Ok((title, markets))
}

/// Parse one neg-risk event object into its active markets.
pub fn parse_event_markets(json_text: &str) -> Result<(String, Vec<PolyMarket>), String> {
    let value = parse_json(json_text)?;
    let title = value
        .get("title")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let markets = value
        .get("markets")
        .and_then(|m| m.as_arr())
        .map(|arr| {
            arr.iter()
                .filter(|m| {
                    m.get("active").map(|a| a.as_bool()).unwrap_or(false)
                        && !m.get("closed").map(|c| c.as_bool()).unwrap_or(false)
                })
                .filter_map(PolyMarket::from_json)
                .collect()
        })
        .unwrap_or_default();
    Ok((title, markets))
}

// ---------- signals ----------

#[derive(Debug, Clone)]
pub struct Signal {
    pub kind: &'static str,
    pub title: String,
    pub slug: String,
    /// Neg-risk event id for set signals, empty for single markets.
    /// Without it a set signal cannot be re-fetched and graded.
    pub event_id: String,
    /// Hypothesised paper direction: `long_yes`, `short_yes`,
    /// `long_set`, `short_set`, or `observe` when the signal makes
    /// no directional claim (wide spread, stale book).
    pub direction: &'static str,
    /// Entry prices at signal time. For set signals these are sums
    /// across every leg. A journal without them cannot be graded:
    /// the detail string is for humans, not for CLV.
    pub entry_bid: Option<f64>,
    pub entry_ask: Option<f64>,
    pub entry_mid: Option<f64>,
    /// Estimated edge per unit, before fees unless stated. For bias
    /// candidates this is 0: unmeasured until fitted on resolutions.
    pub edge: f64,
    pub detail: String,
}

impl Signal {
    fn market(
        kind: &'static str,
        m: &PolyMarket,
        direction: &'static str,
        edge: f64,
        detail: String,
    ) -> Self {
        Self {
            kind,
            title: m.question.clone(),
            slug: m.slug.clone(),
            event_id: m.event_id.clone(),
            direction,
            entry_bid: m.best_bid,
            entry_ask: m.best_ask,
            entry_mid: m.mid(),
            edge,
            detail,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScanConfig {
    pub min_arb_edge: f64,
    pub min_spread: f64,
    pub min_liquidity: f64,
    pub longshot_max: f64,
    pub favorite_min: f64,
    /// Assumed taker fee per leg, charged against arb edge. Polymarket
    /// fees vary by category; a flat conservative charge beats zero.
    pub fee_per_leg: f64,
    /// Thinnest leg must carry at least this liquidity to call it arb.
    pub min_leg_liquidity: f64,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            min_arb_edge: 0.005,
            min_spread: 0.04,
            min_liquidity: 1000.0,
            longshot_max: 0.05,
            favorite_min: 0.95,
            fee_per_leg: 0.002,
            min_leg_liquidity: 500.0,
        }
    }
}

/// Neg-risk event analysis. `markets` must be the event's full active
/// leg set, or the sums mean nothing.
pub fn neg_risk_signals(
    title: &str,
    event_id: &str,
    markets: &[PolyMarket],
    config: &ScanConfig,
) -> Vec<Signal> {
    let mut out = Vec::new();
    if markets.len() < 3 {
        return out;
    }
    // An incomplete leg set cannot lock anything; refuse to sum it.
    if markets
        .iter()
        .any(|m| m.best_bid.is_none() || m.best_ask.is_none())
    {
        return out;
    }
    let sum_ask: f64 = markets.iter().map(|m| m.best_ask.unwrap_or(1.0)).sum();
    let sum_bid: f64 = markets.iter().map(|m| m.best_bid.unwrap_or(0.0)).sum();
    let fees = config.fee_per_leg * markets.len() as f64;
    let min_liquidity = markets
        .iter()
        .map(|m| m.liquidity)
        .fold(f64::INFINITY, f64::min);
    let has_other = markets
        .iter()
        .any(|m| m.neg_risk_other || m.group_item.eq_ignore_ascii_case("other"));
    let end = markets.first().map(|m| m.end_date.as_str()).unwrap_or("");
    let days_left = crate::football::date_to_days(&end[..end.len().min(10)])
        .map(|d| {
            let today = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|t| (t.as_secs() / 86400) as i64)
                .unwrap_or(0);
            (d - today).max(1) as f64
        })
        .unwrap_or(365.0);
    let annualized = |edge: f64| ((1.0 + edge).powf(365.0 / days_left) - 1.0) * 100.0;

    if sum_bid - fees > 1.0 + config.min_arb_edge && min_liquidity >= config.min_leg_liquidity {
        out.push(Signal {
            kind: "neg_risk_arb",
            title: title.to_string(),
            slug: markets[0].slug.clone(),
            event_id: event_id.to_string(),
            direction: "short_set",
            entry_bid: Some(sum_bid),
            entry_ask: Some(sum_ask),
            entry_mid: Some(markets.iter().filter_map(|m| m.mid()).sum()),
            edge: sum_bid - fees - 1.0,
            detail: format!(
                "sell all {} YES legs: bids sum {:.3}, locks {:+.1}c per set after assumed fees {:.1}c, about {:+.1}% annualized over {:.0} days locked, thinnest leg liquidity ${:.0}, ends {}",
                markets.len(),
                sum_bid,
                (sum_bid - fees - 1.0) * 100.0,
                fees * 100.0,
                annualized(sum_bid - fees - 1.0),
                days_left,
                min_liquidity,
                &end[..end.len().min(10)]
            ),
        });
    }
    if sum_ask + fees < 1.0 - config.min_arb_edge {
        if has_other && min_liquidity >= config.min_leg_liquidity {
            out.push(Signal {
                kind: "neg_risk_arb",
                title: title.to_string(),
                slug: markets[0].slug.clone(),
                event_id: event_id.to_string(),
                direction: "long_set",
                entry_bid: Some(sum_bid),
                entry_ask: Some(sum_ask),
                entry_mid: Some(markets.iter().filter_map(|m| m.mid()).sum()),
                edge: 1.0 - sum_ask - fees,
                detail: format!(
                    "buy all {} YES legs incl Other: asks sum {:.3}, locks {:+.1}c per set after assumed fees {:.1}c, about {:+.1}% annualized over {:.0} days locked, thinnest leg liquidity ${:.0}, ends {}",
                    markets.len(),
                    sum_ask,
                    (1.0 - sum_ask - fees) * 100.0,
                    fees * 100.0,
                    annualized(1.0 - sum_ask - fees),
                    days_left,
                    min_liquidity,
                    &end[..end.len().min(10)]
                ),
            });
        } else if !has_other {
            out.push(Signal {
                kind: "implied_residual",
                title: title.to_string(),
                slug: markets[0].slug.clone(),
                event_id: event_id.to_string(),
                direction: "observe",
                entry_bid: Some(sum_bid),
                entry_ask: Some(sum_ask),
                entry_mid: Some(markets.iter().filter_map(|m| m.mid()).sum()),
                edge: 0.0,
                detail: format!(
                    "{} legs, asks sum {:.3} with no Other outcome: market prices an unlisted winner at {:.1}c. Not arbitrage; a view that the field is complete would be the trade, ends {}",
                    markets.len(),
                    sum_ask,
                    (1.0 - sum_ask) * 100.0,
                    &end[..end.len().min(10)]
                ),
            });
        }
    }
    out
}

/// Per-market signals. `previous_mids` from the last scan's state file
/// enables the unchanged-price stale check.
pub fn market_signals(
    markets: &[PolyMarket],
    previous_mids: &HashMap<String, f64>,
    config: &ScanConfig,
) -> Vec<Signal> {
    let mut out = Vec::new();
    for m in markets {
        if m.liquidity < config.min_liquidity {
            continue;
        }
        if let (Some(bid), Some(ask)) = (m.best_bid, m.best_ask) {
            if bid > ask {
                continue; // crossed book: data error, not a signal
            }
        }
        if let Some(spread) = m.spread() {
            if spread >= config.min_spread && m.volume_24h > 100.0 {
                out.push(Signal::market(
                    "wide_spread",
                    m,
                    "observe",
                    0.0, // half-spread is gross, not edge; adverse selection decides
                    format!(
                        "spread {:.1}c (bid {:.3} ask {:.3}), liquidity ${:.0}, 24h volume ${:.0}: market-making candidate, half-spread {:.1}c per fill before adverse selection",
                        spread * 100.0,
                        m.best_bid.unwrap_or(0.0),
                        m.best_ask.unwrap_or(0.0),
                        m.liquidity,
                        m.volume_24h,
                        spread * 50.0
                    )));
            }
        }
        if let (Some(last), Some(bid), Some(ask)) = (m.last_trade, m.best_bid, m.best_ask) {
            if last < bid - 0.02 || last > ask + 0.02 {
                out.push(Signal::market(
                    "stale_book",
                    m,
                    "observe",
                    0.0,
                    format!(
                        "last trade {:.3} sits outside the book [{:.3}, {:.3}]: book moved without trading, or the print is stale",
                        last, bid, ask
                    )));
            }
        }
        if let (Some(mid), Some(prev)) = (m.mid(), previous_mids.get(&m.slug)) {
            if (mid - prev).abs() < 1e-9 && m.volume_24h > 5000.0 {
                out.push(Signal::market(
                    "stale_book",
                    m,
                    "observe",
                    0.0,
                    format!(
                        "mid unchanged at {:.3} since last scan despite ${:.0} 24h volume",
                        mid, m.volume_24h
                    ),
                ));
            }
        }
        // A longshot signal is a paper sale of YES: it needs a bid to
        // sell into, not just a cheap ask.
        if let (Some(ask), Some(bid)) = (m.best_ask, m.best_bid) {
            if ask <= config.longshot_max && bid >= 0.01 {
                out.push(Signal::market(
                    "longshot_bias",
                    m,
                    "observe",
                    0.0,
                    format!(
                        "YES ask {:.3}, liquidity ${:.0}, ends {}: longshot bucket, historically overpriced; observe only until bias is fitted on resolutions and passes the gate",
                        ask,
                        m.liquidity,
                        &m.end_date[..m.end_date.len().min(10)]
                    )));
            }
        }
        // A favorite signal is a paper purchase of YES: it needs an
        // ask to buy at, not just a high bid.
        if let (Some(bid), Some(ask)) = (m.best_bid, m.best_ask) {
            if bid >= config.favorite_min && ask <= 0.99 {
                out.push(Signal::market(
                    "favorite_bias",
                    m,
                    "observe",
                    0.0,
                    format!(
                        "YES bid {:.3}, liquidity ${:.0}, ends {}: heavy favorite bucket, historically underpriced; observe only until bias is fitted on resolutions and passes the gate",
                        bid,
                        m.liquidity,
                        &m.end_date[..m.end_date.len().min(10)]
                    )));
            }
        }
    }
    out
}

/// Fetch a URL with curl. Paper scanner only: GETs, no keys, no orders.
pub fn fetch(url: &str) -> Result<String, String> {
    let output = std::process::Command::new("curl")
        .args(["-sL", "--compressed", "--max-time", "60", url])
        .output()
        .map_err(|e| format!("curl failed to start: {e}"))?;
    if !output.status.success() {
        return Err(format!("curl exited with {}", output.status));
    }
    String::from_utf8(output.stdout).map_err(|e| e.to_string())
}

pub fn signals_to_csv(signals: &[Signal], timestamp: &str) -> String {
    let mut out = String::from(
        "timestamp,kind,edge,slug,event_id,direction,entry_bid,entry_ask,entry_mid,title,detail\n",
    );
    let price = |v: Option<f64>| v.map(|x| format!("{x:.4}")).unwrap_or_default();
    for s in signals {
        let clean = |t: &str| t.replace(',', ";").replace('\n', " ");
        out.push_str(&format!(
            "{},{},{:.4},{},{},{},{},{},{},{},{}\n",
            timestamp,
            s.kind,
            s.edge,
            s.slug,
            s.event_id,
            s.direction,
            price(s.entry_bid),
            price(s.entry_ask),
            price(s.entry_mid),
            clean(&s.title),
            clean(&s.detail)
        ));
    }
    out
}

/// One journaled signal, read back for grading. Title and detail are
/// dropped: grading uses only the structured entry prices.
#[derive(Debug, Clone)]
pub struct JournalSignal {
    pub timestamp: u64,
    pub kind: String,
    pub edge: f64,
    pub slug: String,
    pub event_id: String,
    pub direction: String,
    pub entry_bid: Option<f64>,
    pub entry_ask: Option<f64>,
    pub entry_mid: Option<f64>,
}

pub fn parse_signal_journal(text: &str) -> Result<Vec<JournalSignal>, String> {
    let mut lines = text.lines();
    let header = lines.next().ok_or("empty journal")?;
    if !header.starts_with("timestamp,kind,edge,slug,event_id,direction,entry_bid") {
        return Err(
            "journal has no structured entry prices (pre-grading format); \
             it cannot be CLV-graded, start a fresh journal"
                .into(),
        );
    }
    let num = |t: &str| t.parse::<f64>().ok();
    let mut out = Vec::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 9 {
            continue;
        }
        out.push(JournalSignal {
            timestamp: f[0].parse().unwrap_or(0),
            kind: f[1].to_string(),
            edge: num(f[2]).unwrap_or(0.0),
            slug: f[3].to_string(),
            event_id: f[4].to_string(),
            direction: f[5].to_string(),
            entry_bid: num(f[6]),
            entry_ask: num(f[7]),
            entry_mid: num(f[8]),
        });
    }
    Ok(out)
}

/// Keep the first sighting of each signal. Hourly scans re-journal the
/// same market; grading every repeat would count one idea many times
/// and flatter the t statistic.
pub fn dedupe_journal(entries: Vec<JournalSignal>) -> Vec<JournalSignal> {
    // First sighting per signal per 7-day window: hourly repeats are
    // one idea, but the same market in a new regime months later is a
    // new observation, not a duplicate to discard forever.
    let mut seen: Vec<(String, u64)> = Vec::new();
    let mut out = Vec::new();
    for e in entries {
        let key = if e.direction.ends_with("_set") {
            format!("{}|event:{}|{}", e.kind, e.event_id, e.direction)
        } else {
            format!("{}|{}|{}", e.kind, e.slug, e.direction)
        };
        let duplicate = seen
            .iter()
            .any(|(k, t)| *k == key && e.timestamp.saturating_sub(*t) < 7 * 24 * 3600);
        if !duplicate {
            seen.push((key, e.timestamp));
            out.push(e);
        }
    }
    out
}

/// Current reference prices for grading: per-slug mid (or resolution
/// payoff when closed) and per-event summed mids across all legs.
#[derive(Debug, Default)]
pub struct GradeReference {
    pub slug_price: HashMap<String, f64>,
    pub slug_resolved: HashMap<String, bool>,
    pub event_mid_sum: HashMap<String, f64>,
    /// Events where every leg is closed: set signals grade at payoff.
    pub event_resolved: HashMap<String, bool>,
}

#[derive(Debug, Clone)]
pub struct GradedSignal {
    pub kind: String,
    /// Per-unit gain versus entry, before fees: closing-line value
    /// while open, realised payoff once resolved. Positive means the
    /// market moved the way the signal hypothesised, after paying
    /// the entry spread.
    pub clv: f64,
    pub resolved: bool,
}

/// Grade directional signals; `observe` signals make no claim and are
/// returned as a count, not graded. Entries whose market or event
/// could not be re-fetched are counted as missing, never as zero.
pub fn grade_signals(
    entries: &[JournalSignal],
    reference: &GradeReference,
) -> (Vec<GradedSignal>, usize, usize) {
    let mut graded = Vec::new();
    let mut observe = 0usize;
    let mut missing = 0usize;
    for e in entries {
        let clv = match e.direction.as_str() {
            "long_yes" => match (e.entry_ask, reference.slug_price.get(&e.slug)) {
                (Some(ask), Some(now)) => Some(now - ask),
                _ => None,
            },
            "short_yes" => match (e.entry_bid, reference.slug_price.get(&e.slug)) {
                (Some(bid), Some(now)) => Some(bid - now),
                _ => None,
            },
            // Set signals grade mid-to-mid: the summed mid of a full
            // leg set sits above 1 by the total spread, so charging
            // entry bid/ask against it would report the spread, not
            // the move. A locked arb's payoff lands at resolution.
            // Resolved sets grade at payoff: long set pays 1 against
            // entry ask sum, short set keeps entry bid sum minus 1.
            // Open sets grade mid-to-mid, labelled mark-to-market.
            "long_set" => {
                if reference
                    .event_resolved
                    .get(&e.event_id)
                    .copied()
                    .unwrap_or(false)
                {
                    e.entry_ask.map(|ask| 1.0 - ask)
                } else {
                    match (e.entry_mid, reference.event_mid_sum.get(&e.event_id)) {
                        (Some(mid), Some(now)) => Some(now - mid),
                        _ => None,
                    }
                }
            }
            "short_set" => {
                if reference
                    .event_resolved
                    .get(&e.event_id)
                    .copied()
                    .unwrap_or(false)
                {
                    e.entry_bid.map(|bid| bid - 1.0)
                } else {
                    match (e.entry_mid, reference.event_mid_sum.get(&e.event_id)) {
                        (Some(mid), Some(now)) => Some(mid - now),
                        _ => None,
                    }
                }
            }
            _ => {
                observe += 1;
                continue;
            }
        };
        match clv {
            Some(clv) => graded.push(GradedSignal {
                kind: e.kind.clone(),
                clv,
                resolved: reference
                    .slug_resolved
                    .get(&e.slug)
                    .copied()
                    .unwrap_or(false),
            }),
            None => missing += 1,
        }
    }
    (graded, observe, missing)
}

/// Per-kind summary: (kind, n, mean CLV, t statistic, share positive,
/// resolved count). The t is the guide's section 07/09 test: a mean
/// without it is a screenshot, not evidence.
pub fn grade_summary(graded: &[GradedSignal]) -> Vec<(String, usize, f64, f64, f64, usize)> {
    let mut kinds: Vec<String> = Vec::new();
    for g in graded {
        if !kinds.contains(&g.kind) {
            kinds.push(g.kind.clone());
        }
    }
    kinds.sort();
    kinds
        .into_iter()
        .map(|kind| {
            let xs: Vec<f64> = graded
                .iter()
                .filter(|g| g.kind == kind)
                .map(|g| g.clv)
                .collect();
            let n = xs.len();
            let mean = xs.iter().sum::<f64>() / n as f64;
            let var = if n > 1 {
                xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
            } else {
                0.0
            };
            let t = if var > 0.0 {
                mean / (var.sqrt() / (n as f64).sqrt())
            } else {
                0.0
            };
            let positive = xs.iter().filter(|x| **x > 0.0).count() as f64 / n as f64;
            let resolved = graded
                .iter()
                .filter(|g| g.kind == kind && g.resolved)
                .count();
            (kind, n, mean, t, positive, resolved)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn market(slug: &str, bid: f64, ask: f64) -> PolyMarket {
        PolyMarket {
            id: slug.into(),
            question: format!("{slug}?"),
            slug: slug.into(),
            group_item: slug.into(),
            best_bid: Some(bid),
            best_ask: Some(ask),
            last_trade: Some((bid + ask) / 2.0),
            liquidity: 5000.0,
            volume_24h: 1000.0,
            end_date: "2027-01-01T00:00:00Z".into(),
            neg_risk: true,
            neg_risk_other: false,
            event_id: "1".into(),
            event_title: "Event".into(),
            closed: false,
            outcome_price: None,
        }
    }

    #[test]
    fn json_parser_handles_gamma_shapes() {
        let v = parse_json(
            r#"[{"id":"1","question":"A \"quoted\" \u00e9vent","bestBid":0.42,"negRisk":true,"events":[{"id":"9","title":"T"}],"outcomePrices":"[\"0.42\", \"0.58\"]"}]"#,
        )
        .unwrap();
        let markets = parse_markets(
            r#"[{"id":"1","question":"Q?","slug":"q","bestBid":0.42,"bestAsk":0.44,"liquidity":"1234.5","negRisk":true,"events":[{"id":"9","title":"T"}]}]"#,
        )
        .unwrap();
        assert_eq!(v.as_arr().unwrap().len(), 1);
        assert_eq!(markets[0].best_bid, Some(0.42));
        assert_eq!(markets[0].liquidity, 1234.5);
        assert_eq!(markets[0].event_title, "T");
    }

    #[test]
    fn sell_side_arb_is_real_buy_side_needs_other() {
        let config = ScanConfig::default();
        // Bids sum above 1: genuine lock.
        let legs = vec![
            market("a", 0.50, 0.52),
            market("b", 0.35, 0.37),
            market("c", 0.20, 0.22),
        ];
        let signals = neg_risk_signals("Event", "9", &legs, &config);
        assert!(signals
            .iter()
            .any(|s| s.kind == "neg_risk_arb" && s.edge > 0.04));

        // Asks sum below 1 without Other: residual, not arb.
        let legs = vec![
            market("a", 0.40, 0.42),
            market("b", 0.30, 0.32),
            market("c", 0.15, 0.17),
        ];
        let signals = neg_risk_signals("Event", "9", &legs, &config);
        assert!(signals.iter().any(|s| s.kind == "implied_residual"));
        assert!(!signals.iter().any(|s| s.kind == "neg_risk_arb"));

        // With Other present it becomes a lock.
        let mut legs = legs;
        legs[2].group_item = "Other".into();
        let signals = neg_risk_signals("Event", "9", &legs, &config);
        assert!(signals.iter().any(|s| s.kind == "neg_risk_arb"));
    }

    #[test]
    fn market_signals_flag_spread_stale_and_bias() {
        let config = ScanConfig::default();
        let mut wide = market("wide", 0.40, 0.48);
        wide.volume_24h = 500.0;
        let mut stale = market("stale", 0.60, 0.62);
        stale.last_trade = Some(0.50);
        let longshot = market("long", 0.02, 0.03);
        let signals = market_signals(&[wide, stale, longshot], &HashMap::new(), &config);
        assert!(signals.iter().any(|s| s.kind == "wide_spread"));
        assert!(signals.iter().any(|s| s.kind == "stale_book"));
        assert!(signals.iter().any(|s| s.kind == "longshot_bias"));
    }

    #[test]
    fn journal_round_trips_entry_prices_and_grades_clv() {
        let config = ScanConfig::default();
        let longshot = market("long", 0.02, 0.03);
        let signals = market_signals(&[longshot], &HashMap::new(), &config);
        let csv = signals_to_csv(&signals, "1000");
        // Same signal journaled again an hour later: dedupe keeps one.
        let csv = format!(
            "{csv}{}",
            signals_to_csv(&signals, "4600")
                .lines()
                .skip(1)
                .collect::<Vec<_>>()
                .join("\n")
        );
        let entries = dedupe_journal(parse_signal_journal(&csv).unwrap());
        assert_eq!(entries.len(), 1);
        // Bias signals are observe-only until fitted: no direction is
        // claimed, so grading counts them, never scores them.
        assert_eq!(entries[0].direction, "observe");
        assert_eq!(entries[0].entry_bid, Some(0.02));
        let mut reference = GradeReference::default();
        reference.slug_price.insert("long".into(), 0.01);
        let (graded, observe, missing) = grade_signals(&entries, &reference);
        assert_eq!((graded.len(), observe, missing), (0, 1, 0));

        // Old-format journals are refused, not silently misgraded.
        assert!(parse_signal_journal("timestamp,kind,edge,slug,title,detail\n").is_err());
    }

    #[test]
    fn set_signals_grade_against_event_mid_sum() {
        let entry = JournalSignal {
            timestamp: 1,
            kind: "neg_risk_arb".into(),
            edge: 0.01,
            slug: "a".into(),
            event_id: "9".into(),
            direction: "short_set".into(),
            entry_bid: Some(1.01),
            entry_ask: Some(1.07),
            entry_mid: Some(1.04),
        };
        let mut reference = GradeReference::default();
        reference.event_mid_sum.insert("9".into(), 1.00);
        let (graded, _, missing) = grade_signals(&[entry], &reference);
        assert_eq!(missing, 0);
        assert!((graded[0].clv - 0.04).abs() < 1e-9);
    }
}
