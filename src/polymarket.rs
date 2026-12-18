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
    /// Estimated edge per unit, before fees unless stated. For bias
    /// candidates this is 0: unmeasured until fitted on resolutions.
    pub edge: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Copy)]
pub struct ScanConfig {
    pub min_arb_edge: f64,
    pub min_spread: f64,
    pub min_liquidity: f64,
    pub longshot_max: f64,
    pub favorite_min: f64,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            min_arb_edge: 0.005,
            min_spread: 0.04,
            min_liquidity: 1000.0,
            longshot_max: 0.05,
            favorite_min: 0.95,
        }
    }
}

/// Neg-risk event analysis. `markets` must be the event's full active
/// leg set, or the sums mean nothing.
pub fn neg_risk_signals(title: &str, markets: &[PolyMarket], config: &ScanConfig) -> Vec<Signal> {
    let mut out = Vec::new();
    if markets.len() < 3 {
        return out;
    }
    let sum_ask: f64 = markets.iter().map(|m| m.best_ask.unwrap_or(1.0)).sum();
    let sum_bid: f64 = markets.iter().map(|m| m.best_bid.unwrap_or(0.0)).sum();
    let min_liquidity = markets
        .iter()
        .map(|m| m.liquidity)
        .fold(f64::INFINITY, f64::min);
    let has_other = markets
        .iter()
        .any(|m| m.neg_risk_other || m.group_item.eq_ignore_ascii_case("other"));
    let end = markets.first().map(|m| m.end_date.as_str()).unwrap_or("");

    if sum_bid > 1.0 + config.min_arb_edge {
        out.push(Signal {
            kind: "neg_risk_arb",
            title: title.to_string(),
            slug: markets[0].slug.clone(),
            edge: sum_bid - 1.0,
            detail: format!(
                "sell all {} YES legs: bids sum {:.3}, locks {:+.1}c per set before fees, thinnest leg liquidity ${:.0}, ends {}",
                markets.len(),
                sum_bid,
                (sum_bid - 1.0) * 100.0,
                min_liquidity,
                &end[..end.len().min(10)]
            ),
        });
    }
    if sum_ask < 1.0 - config.min_arb_edge {
        if has_other {
            out.push(Signal {
                kind: "neg_risk_arb",
                title: title.to_string(),
                slug: markets[0].slug.clone(),
                edge: 1.0 - sum_ask,
                detail: format!(
                    "buy all {} YES legs incl Other: asks sum {:.3}, locks {:+.1}c per set before fees, thinnest leg liquidity ${:.0}, ends {}",
                    markets.len(),
                    sum_ask,
                    (1.0 - sum_ask) * 100.0,
                    min_liquidity,
                    &end[..end.len().min(10)]
                ),
            });
        } else {
            out.push(Signal {
                kind: "implied_residual",
                title: title.to_string(),
                slug: markets[0].slug.clone(),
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
        if let Some(spread) = m.spread() {
            if spread >= config.min_spread && m.volume_24h > 100.0 {
                out.push(Signal {
                    kind: "wide_spread",
                    title: m.question.clone(),
                    slug: m.slug.clone(),
                    edge: spread / 2.0,
                    detail: format!(
                        "spread {:.1}c (bid {:.3} ask {:.3}), liquidity ${:.0}, 24h volume ${:.0}: market-making candidate, half-spread {:.1}c per fill before adverse selection",
                        spread * 100.0,
                        m.best_bid.unwrap_or(0.0),
                        m.best_ask.unwrap_or(0.0),
                        m.liquidity,
                        m.volume_24h,
                        spread * 50.0
                    ),
                });
            }
        }
        if let (Some(last), Some(bid), Some(ask)) = (m.last_trade, m.best_bid, m.best_ask) {
            if last < bid - 0.02 || last > ask + 0.02 {
                out.push(Signal {
                    kind: "stale_book",
                    title: m.question.clone(),
                    slug: m.slug.clone(),
                    edge: 0.0,
                    detail: format!(
                        "last trade {:.3} sits outside the book [{:.3}, {:.3}]: book moved without trading, or the print is stale",
                        last, bid, ask
                    ),
                });
            }
        }
        if let (Some(mid), Some(prev)) = (m.mid(), previous_mids.get(&m.slug)) {
            if (mid - prev).abs() < 1e-9 && m.volume_24h > 5000.0 {
                out.push(Signal {
                    kind: "stale_book",
                    title: m.question.clone(),
                    slug: m.slug.clone(),
                    edge: 0.0,
                    detail: format!(
                        "mid unchanged at {:.3} since last scan despite ${:.0} 24h volume",
                        mid, m.volume_24h
                    ),
                });
            }
        }
        if let Some(ask) = m.best_ask {
            if ask <= config.longshot_max && ask > 0.0 {
                out.push(Signal {
                    kind: "longshot_bias",
                    title: m.question.clone(),
                    slug: m.slug.clone(),
                    edge: 0.0,
                    detail: format!(
                        "YES ask {:.3}, liquidity ${:.0}, ends {}: longshot bucket, historically overpriced; candidate to sell NO-side only after bias is fitted on resolutions",
                        ask,
                        m.liquidity,
                        &m.end_date[..m.end_date.len().min(10)]
                    ),
                });
            }
        }
        if let Some(bid) = m.best_bid {
            if bid >= config.favorite_min && bid < 1.0 {
                out.push(Signal {
                    kind: "favorite_bias",
                    title: m.question.clone(),
                    slug: m.slug.clone(),
                    edge: 0.0,
                    detail: format!(
                        "YES bid {:.3}, liquidity ${:.0}, ends {}: heavy favorite bucket, historically underpriced; candidate only after bias is fitted on resolutions",
                        bid,
                        m.liquidity,
                        &m.end_date[..m.end_date.len().min(10)]
                    ),
                });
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
    let mut out = String::from("timestamp,kind,edge,slug,title,detail\n");
    for s in signals {
        let clean = |t: &str| t.replace(',', ";").replace('\n', " ");
        out.push_str(&format!(
            "{},{},{:.4},{},{},{}\n",
            timestamp,
            s.kind,
            s.edge,
            s.slug,
            clean(&s.title),
            clean(&s.detail)
        ));
    }
    out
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
        let signals = neg_risk_signals("Event", &legs, &config);
        assert!(signals
            .iter()
            .any(|s| s.kind == "neg_risk_arb" && s.edge > 0.04));

        // Asks sum below 1 without Other: residual, not arb.
        let legs = vec![
            market("a", 0.40, 0.42),
            market("b", 0.30, 0.32),
            market("c", 0.15, 0.17),
        ];
        let signals = neg_risk_signals("Event", &legs, &config);
        assert!(signals.iter().any(|s| s.kind == "implied_residual"));
        assert!(!signals.iter().any(|s| s.kind == "neg_risk_arb"));

        // With Other present it becomes a lock.
        let mut legs = legs;
        legs[2].group_item = "Other".into();
        let signals = neg_risk_signals("Event", &legs, &config);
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
}
