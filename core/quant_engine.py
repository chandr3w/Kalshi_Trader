#!/usr/bin/env python3
"""
Unified Quant Trading Engine — Autonomous weather market trading.

Rate-limited scanning:
  Kalshi:     1 req/200ms (5/s) — scans positions + markets every 2 min
  NWS:       1 req/300ms (3/s) — forecast cache 30 min, station obs every 2 min
  Open-Meteo: Only at model run times (06Z, 12Z, 18Z) — saves 600/day quota

Schedule (all times ET):
  Start anytime (even 10 PM the night before)

  OVERNIGHT (10 PM - 3 AM):
    Every 10m → poll NWS for fresh forecast, sleep between

  PRE-MARKET (3-4 AM):
    NWS issues new forecasts. Engine detects fresh data,
    pre-computes all probabilities, queues trades.

  FIRST TRADE WINDOW (4-7 AM):
    Markets open with stale pricing. Engine places orders
    as soon as fresh NWS data creates edge. This is BEFORE
    most bots wake up.

  MORNING (7 AM - 12 PM):
    Every 2m → quick eval (sell losers)
    Every 30m → full rescan
    6:45 AM → GFS 06Z available, full rescan

  AFTERNOON (12 PM - 5 PM):
    12:45 PM → GFS 12Z, full rescan + ensemble refresh
    3-4 PM → NWS issues afternoon forecast update
    Every 2m → station obs eval (temps near peak)

  EVENING (5 PM - 11 PM):
    Monitor + sell dead positions. Buy on fresh NWS data (18Z ~6:45 PM).

  11 PM → Stop. Positions resolve overnight.

Usage:
  python quant_engine.py --budget 30 --live          # Start anytime, runs until 11 PM
  python quant_engine.py --budget 30 --safe --live    # Safe mode (conservative)
  python quant_engine.py --budget 30                  # Dry run
"""

import argparse
import asyncio
import datetime
import glob as _glob
import json
import math
import os
import sys
import time as _time
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from common import (
    KALSHI_API, WEATHER_CITIES, REQUEST_TIMEOUT, NWS_RMSE,
    CACHE_DIR,
    fetch_kalshi, parse_prices, norm_cdf,
    get_nws_forecast, parse_daily_highs, parse_daily_lows,
    compute_bracket_probability, get_timing_signal,
)
from model import (
    compute_sigma, validate_edge, kelly_no_bet, kelly_size,
    market_consensus_adjust, smart_entry_price, correct_low_forecast,
    CalibrationTracker, CITY_PREDICTABILITY as MODEL_CITY_PRED,
    calibrate_probability,
)
from recycler import recycle_won_positions, recycle_worst_for_better
from weather_portfolio_engine import (
    get_credentials, authed_get, auth_headers, place_order, BASE_URL,
    RISK_LIMITS,
)
from risk_gate import RiskGate

try:
    from ensemble_engine import (
        fetch_ensemble_members, fetch_hrrr,
        get_station_observation, STATION_IDS,
    )
    HAS_ENSEMBLE = True
except ImportError:
    HAS_ENSEMBLE = False

# ── Timezone ─────────────────────────────────────────────────────────────────
ET = ZoneInfo("America/New_York")

LOG_DIR = Path(__file__).parent.parent / "engine_logs"
LOG_DIR.mkdir(exist_ok=True)
TRADE_LOG_DIR = Path(__file__).parent.parent / "trade_data"
TRADE_LOG_DIR.mkdir(exist_ok=True)

# ── NO price filters ─────────────────────────────────────────────────────────
# Tune from backtest
MIN_NO_PRICE = 0.65
MAX_NO_PRICE = 0.95

# ── City blacklist ───────────────────────────────────────────────────────────
CITY_BLACKLIST = set()  # No blacklist — edge filter handles risk

# ── High-conviction threshold ────────────────────────────────────────────────
HIGH_CONVICTION_EDGE = 0.30

# ── Stale resting order config ───────────────────────────────────────────────
RESTING_STALE_SECONDS = 300   # 5 minutes before first re-eval
RESTING_REEVAL_INTERVAL = 60  # Re-evaluate every 60 seconds after that
RESTING_MAX_AGE = 1800        # 30 minutes — cancel regardless of edge (unfillable price)

# ── Forecast freshness edge decay ────────────────────────────────────────────
# Edge is strongest right after a forecast update. Decay linearly to 50% over
# 90 minutes, then hold at 50% (still tradeable, just size smaller).
FRESHNESS_FULL_MINUTES = 15   # Full edge credit for first 15 min after change
FRESHNESS_DECAY_MINUTES = 90  # Linearly decay to floor over next 75 min
FRESHNESS_FLOOR = 0.50        # Never decay below 50% of raw edge
FRESHNESS_DISTANCE_BYPASS = 4.0  # Tune: skip freshness gate when forecast is far from bracket

# ── Position recycling ───────────────────────────────────────────────────────
# When budget is exhausted but a much better opportunity appears, sell the
# lowest-edge held position to free capital. Requires significant edge
# differential to justify the round-trip cost (sell slippage + buy spread).
RECYCLE_MIN_EDGE_ADVANTAGE = 0.05  # New opp must have 5%+ more edge than worst held
RECYCLE_MIN_HELD_POSITIONS = 3     # Only recycle if holding 3+ positions

# ── City weather predictability ──────────────────────────────────────────────
# Edge penalty multiplier based on NWS forecast error patterns.
# Factors: std dev of forecast error, Gulf/coastal moisture effects, frontal
# passage frequency, urban heat island, and observed station divergence rates.
# 1.0 = no penalty, >1.0 = require proportionally higher min_edge.
#
# Tier 1 — STABLE (std ≤ 7°F): maritime-dominated, minimal frontal impact
# Tier 2 — MODERATE (7-10°F): some variability but forecasts generally reliable
# Tier 3 — VARIABLE (10-13°F): frequent frontal passages or convective uncertainty
# Tier 4 — VOLATILE (>13°F): continental interior, rapid air mass changes
CITY_PREDICTABILITY = {
    # Tier 1 — STABLE: 1.0 (no penalty)
    "sfo": 1.0,   # Marine layer dominates, very narrow temp range
    "sea": 1.0,   # Pacific maritime, stable but can miss on sun/cloud
    "lax": 1.05,  # Marine layer but Santa Ana winds cause big misses

    # Tier 2 — MODERATE: 1.1-1.15
    "phx": 1.1,   # Desert = predictable highs, but monsoon season swings
    "lv":  1.1,   # Similar to Phoenix, arid and predictable most of year
    "atl": 1.15,  # SE convection adds noise, but generally forecastable
    "nol": 1.15,  # Gulf moisture makes lows unpredictable, highs OK

    # Tier 3 — VARIABLE: 1.2-1.25
    # Gulf Coast cities: sea breeze, moisture surges, NWS consistently off by 3-7F
    "mia": 1.2,   # Sea breeze battles, LOW temps wildly variable
    "hou": 1.2,   # Gulf moisture + UHI, NWS frequently misses
    "sat": 1.2,   # Similar Gulf influence to Houston
    "aus": 1.2,   # Hill Country microclimate, Gulf moisture reach
    "dal": 1.2,   # North TX frontal zone, convective uncertainty
    "bos": 1.2,   # Coastal storm track, NE'er uncertainty
    "nyc": 1.2,   # Urban heat island + coastal effects

    # Tier 4 — VOLATILE: 1.3-1.4
    "okc": 1.3,   # Southern Plains — dryline, severe convection, rapid swings
    "den": 1.35,  # Chinook winds, upslope events, 20-30F swings common
    "min": 1.35,  # Arctic air intrusions, sharp frontal passages
    "chi": 1.3,   # Lake effect + frontal zone, can swing 15F in hours
    "phi": 1.25,  # Mid-Atlantic frontal zone, coastal moderation helps slightly
    "dc":  1.25,  # Similar to Philly, Potomac basin effects
}

# ── Rate limit config ─────────────────────────────────────────────────────────
# Default (non-scalp) rate config
RATE_DEFAULT = {
    "kalshi_delay": 0.25,      # 250ms between Kalshi API calls (4/s, under 10/s limit)
    "nws_delay": 0.35,         # 350ms between NWS calls (3/s, under 5/s limit)
    "nws_cache_ttl": 600,      # 10 min cache for NWS forecasts (active hours — fresher data when trading)
    "nws_cache_ttl_overnight": 1800,  # 30 min cache overnight (less frequent updates needed)
    "station_interval": 120,   # Check station obs every 2 min
    "full_scan_interval": 1800,   # Full market rescan every 30 min
    "overnight_poll_interval": 120,  # Poll every 2 min overnight (was 10 min — too slow)
    "ensemble_hours": {6, 7, 12, 13, 15, 18, 19},  # Only fetch ensemble at model run times
    "cycle_sleep_active": 30,     # 30s between cycles — fast sell detection
    "cycle_sleep_overnight": 600, # 10 min between cycles (overnight)
    "nws_forecast_hours": {3, 4, 15, 16, 20, 21},  # Hours when NWS issues new/evening forecasts
    "gfs_available_hours": {6, 7, 13, 14, 19, 20},  # GFS 06Z ~6:45AM, 12Z ~12:45PM, 18Z ~6:45PM
    # Scalp-specific (inactive in default mode)
    "nws_poll_interval_hot": 300,     # 5 min during NWS windows (default: same as normal)
    "nws_poll_interval_normal": 600,  # 10 min outside windows
    "dislocation_threshold": 0.03,    # 3c minimum dislocation to trade
    "max_dislocation": 0.20,          # ignore >20c dislocations (model likely wrong)
    "scalp_mode": False,
}

# Scalp mode overrides — maximum speed within API limits
RATE_SCALP = {
    **RATE_DEFAULT,
    "cycle_sleep_active": 10,           # 10s between cycles — react fast
    "cycle_sleep_overnight": 120,       # 2 min overnight — keep polling
    "full_scan_interval": 900,          # 15 min full rescan (was 30)
    "overnight_poll_interval": 120,     # 2 min overnight polling (was 10)
    "station_interval": 60,             # Station obs every 60s (was 120)
    "nws_poll_interval_hot": 30,        # 30s during NWS forecast windows
    "nws_poll_interval_normal": 300,    # 5 min outside forecast windows
    "scalp_mode": True,
}

RATE = dict(RATE_DEFAULT)  # Active config — updated by --scalp flag


# ── Engine State ──────────────────────────────────────────────────────────────

class EngineState:
    def __init__(self, budget, safe_mode=False):
        self.budget = budget
        self.safe_mode = safe_mode
        self.balance = 0
        self.positions = {}
        self.daily_pnl = 0.0
        self.daily_buys = 0
        self.daily_sells = 0
        self.start_time = _time.time()
        self.scan_count = 0
        self.last_full_scan = 0
        self.last_ensemble_fetch = 0
        self.ensemble_cache = {}  # city_key -> {date -> members}
        self.station_cache = {}   # city_key -> obs dict
        self.log_file = LOG_DIR / f"engine_{datetime.datetime.now(ET).strftime('%Y%m%d_%H%M')}.log"

        self.last_nws_forecasts = {}  # city_key -> {date -> {high: X, low: X, ts: T}}
        self.fresh_data_detected = False
        self.first_trade_placed = False
        self.resting_tickers = set()  # tickers with unfilled limit orders

        # Scalp mode state (Layer 1-3 tracking)
        self.last_nws_poll = 0              # timestamp of last NWS poll
        self.last_station_poll = 0          # timestamp of last station poll
        self.station_divergences = {}       # city_key -> {divergence_f, direction, peaked}
        self.dislocation_trades = 0         # count of dislocation-triggered trades today
        self.nws_change_count = 0           # how many NWS changes detected today

        # Price snapshot tracking for adverse move detection
        self.price_snapshots = {}           # ticker -> {mid, our_value, ts}
        self.cached_prices = {}             # ticker -> parse_prices() result from last eval_and_sell
        self.stop_loss_sells = 0            # count of stop-loss triggered sells today
        self.adverse_move_threshold = 0.40  # 40% move against position triggers alert

        # Post-sell cooldown + re-buy tracking
        self.sold_tickers = {}              # ticker -> {"ts": timestamp, "reason": str}
        self.entry_edges = {}               # ticker -> float (edge at time of purchase)
        self.entry_probs = {}               # ticker -> float (model probability at entry)
        self.sell_warnings = {}             # ticker -> int (consecutive negative-edge scans)
        self._resolved_sweep_done = False   # 6:30 AM resolved-position sell (once per day)

        # Post-stop-loss cooldown per city+market_type
        self.stop_loss_cooldowns = {}       # "city_type" -> timestamp of last stop-loss

        # Per-city daily exposure tracking
        self.city_daily_exposure = defaultdict(float)  # city_key -> total $ deployed today

        # Duplicate bracket prevention — only one entry per unique bracket
        self.bought_brackets = set()  # "city_date_type_low_high" keys

        # ── Resting order tracking for stale re-evaluation ──
        # ticker -> {"ts": placement time, "edge": edge at placement,
        #            "entry": limit price, "last_reeval": timestamp}
        self.resting_order_info = {}

        # ── Forecast freshness tracking ──
        # city_key -> timestamp of last detected NWS/ensemble change
        self.last_forecast_change = {}

        # ── Risk gate (drawdown circuit breaker) ──
        self.risk_gate = RiskGate()

        # ── Structured trade log (JSONL) ──
        today_str = datetime.datetime.now(ET).strftime('%Y%m%d')
        self.trade_log_file = TRADE_LOG_DIR / f"trades_{today_str}.jsonl"
        self.calibration_file = TRADE_LOG_DIR / f"calibration_{today_str}.jsonl"

        if safe_mode:
            RISK_LIMITS["max_edge"] = 0.30
            RISK_LIMITS["min_edge_no"] = 0.03
            RISK_LIMITS["max_portfolio"] = 0.55
            RISK_LIMITS["max_single_bracket"] = 0.12
            RISK_LIMITS["max_positions"] = 25
            RISK_LIMITS["optimal_sigma"] = 2.0  # Tune from backtest

    def log(self, msg):
        ts = datetime.datetime.now(ET).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(f"  {line}")
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def log_trade(self, action, ticker, side, qty, price, edge, model_prob,
                  market_mid, city="", reason="", extra=None):
        """Write structured trade record to JSONL for analysis."""
        record = {
            "ts": datetime.datetime.now(ET).isoformat(),
            "action": action,
            "ticker": ticker,
            "side": side,
            "qty": qty,
            "price": round(price, 4),
            "edge": round(edge, 4),
            "model_prob": round(model_prob, 4),
            "market_mid": round(market_mid, 4),
            "city": city,
            "reason": reason,
            "balance": round(self.balance, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "positions_held": len(self.positions),
        }
        if extra:
            record.update(extra)
        with open(self.trade_log_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def log_calibration(self, ticker, predicted_prob, side):
        """Log prediction for calibration analysis (outcome filled at resolution)."""
        record = {
            "ts": datetime.datetime.now(ET).isoformat(),
            "ticker": ticker,
            "predicted_prob": round(predicted_prob, 4),
            "side": side,
            "outcome": None,  # filled when position resolves
        }
        with open(self.calibration_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def available_budget(self, budget_cap):
        """Calculate available budget — deploy all available cash."""
        # Use actual cash from last API call, not total portfolio value
        cash = getattr(fetch_balance, '_last_cash', self.balance * 0.3)
        effective_budget = cash
        if budget_cap > 0:
            effective_budget = min(effective_budget, budget_cap)
        kelly_mult = self.risk_gate.kelly_multiplier
        return max(0, effective_budget * kelly_mult)

    def can_recycle(self):
        """Check if position recycling is possible (enough held positions)."""
        return len(self.positions) >= RECYCLE_MIN_HELD_POSITIONS

    def record_sell_pnl(self, entry_cost, sell_proceeds, qty):
        """Track daily P&L from a completed sell."""
        pnl = (sell_proceeds - entry_cost) * qty
        self.daily_pnl += pnl
        self.risk_gate.record_trade_pnl(pnl)
        return pnl

    def reconcile_positions_on_startup(self, positions):
        """Reconstruct bought_brackets and city_daily_exposure from live positions."""
        for ticker, pos in positions.items():
            info = parse_ticker_info(ticker)
            if not info:
                continue
            bracket_key = f"{info['city_key']}_{info['date']}_{info['type']}_{info['low']}_{info['high']}"
            self.bought_brackets.add(bracket_key)
            self.city_daily_exposure[info["city_key"]] += pos.get("exposure", 0)

    def forecast_freshness(self, city_key):
        """Return edge multiplier [FRESHNESS_FLOOR..1.0] based on time since
        last forecast change for this city. Freshest data = 1.0."""
        last_change = self.last_forecast_change.get(city_key)
        if last_change is None:
            return FRESHNESS_FLOOR  # No change detected this session → conservative
        age_min = (_time.time() - last_change) / 60.0
        if age_min <= FRESHNESS_FULL_MINUTES:
            return 1.0
        decay_range = FRESHNESS_DECAY_MINUTES - FRESHNESS_FULL_MINUTES
        if decay_range <= 0:
            return FRESHNESS_FLOOR
        progress = min(1.0, (age_min - FRESHNESS_FULL_MINUTES) / decay_range)
        return max(FRESHNESS_FLOOR, 1.0 - progress * (1.0 - FRESHNESS_FLOOR))

    @staticmethod
    def is_blocked_hour():
        """Block overnight hours when data is stale and markets are thin."""
        now = datetime.datetime.now(ET)
        # Block overnight: midnight - 5 AM ET (stale NWS data, thin markets)
        if now.hour < 5:
            return True
        return False


# ── Fetch helpers with rate limiting ──────────────────────────────────────────

async def kalshi_get(client, api_key, api_secret, path, params=None):
    """Rate-limited authenticated Kalshi GET."""
    await asyncio.sleep(RATE["kalshi_delay"])
    return await authed_get(client, api_key, api_secret, path, params=params)


async def fetch_balance(client, api_key, api_secret):
    data = await kalshi_get(client, api_key, api_secret, "/trade-api/v2/portfolio/balance")
    if data.get("error"):
        return 0
    cash = data.get("balance", 0) / 100
    portfolio = data.get("portfolio_value", 0) / 100
    # Store cash on the state object if available (for available_budget)
    fetch_balance._last_cash = cash
    return cash + portfolio


async def fetch_positions(client, api_key, api_secret):
    positions = {}
    cursor = ""
    for _ in range(5):
        params = {"limit": 200}
        if cursor: params["cursor"] = cursor
        data = await kalshi_get(client, api_key, api_secret,
                                "/trade-api/v2/portfolio/positions", params=params)
        if data.get("error"): break
        for pos in data.get("market_positions", []):
            ticker = pos.get("ticker", "")
            pfp = float(pos.get("position_fp", 0))
            exp = float(pos.get("market_exposure_dollars", 0))
            if not ticker or pfp == 0: continue
            side = "yes" if pfp > 0 else "no"
            qty = int(abs(pfp))
            positions[ticker] = {"side": side, "qty": qty,
                                 "entry": exp/qty if qty > 0 else 0, "exposure": exp}
        cursor = data.get("cursor", "")
        if not cursor: break
    return positions


async def fetch_resting_orders(client, api_key, api_secret):
    """Get tickers with resting (unfilled) orders to prevent duplicates.
    Returns dict of ticker -> order_id for cancel capability."""
    resting_tickers = set()
    resting_details = {}  # ticker -> {order_id, created_time, side, price}
    data = await kalshi_get(client, api_key, api_secret,
                            "/trade-api/v2/portfolio/orders",
                            params={"limit": 100, "status": "resting"})
    if data.get("error"): return resting_tickers, resting_details
    for o in data.get("orders", []):
        if o.get("status") == "resting":
            ticker = o.get("ticker", "")
            resting_tickers.add(ticker)
            resting_details[ticker] = {
                "order_id": o.get("order_id", ""),
                "created_time": o.get("created_time", ""),
                "side": o.get("side", ""),
                "price": o.get("no_price", o.get("yes_price", 0)) / 100,
            }
    return resting_tickers, resting_details


async def reeval_stale_resting_orders(client, api_key, api_secret, state):
    """
    Re-evaluate resting orders that haven't filled in 5 minutes.
    Check every minute after that — cancel if edge has evaporated or
    fill would be adverse.
    """
    now = _time.time()
    cancelled = 0

    # Fetch current resting orders from exchange
    resting_tickers, resting_details = await fetch_resting_orders(
        client, api_key, api_secret)

    # Remove orders from tracking that are no longer resting (filled or cancelled)
    for ticker in list(state.resting_order_info.keys()):
        if ticker not in resting_tickers:
            state.resting_order_info.pop(ticker, None)

    # Register new resting orders we haven't seen
    for ticker in resting_tickers:
        if ticker not in state.resting_order_info:
            state.resting_order_info[ticker] = {
                "ts": now, "last_reeval": 0,
                "edge": state.entry_edges.get(ticker, 0),
                "entry": resting_details.get(ticker, {}).get("price", 0),
            }

    # Check each tracked resting order
    for ticker, info in list(state.resting_order_info.items()):
        age = now - info["ts"]
        if age < RESTING_STALE_SECONDS:
            continue  # Not stale yet
        if now - info.get("last_reeval", 0) < RESTING_REEVAL_INTERVAL:
            continue  # Already re-evaluated recently

        info["last_reeval"] = now
        title = ""

        # Fetch current market data
        await asyncio.sleep(RATE["kalshi_delay"])
        try:
            resp = await client.get(f"{BASE_URL}/trade-api/v2/markets/{ticker}")
            if resp.status_code != 200:
                continue
            mkt = resp.json().get("market", resp.json())
            prices = parse_prices(mkt)
            title = mkt.get("title", "")
        except Exception as e:
            state.log(f"  Stale order re-eval error {ticker}: {e}")
            continue

        ticker_info = parse_ticker_info(ticker, title)
        if not ticker_info:
            continue

        mid = prices["mid_price"]
        ck = ticker_info["city_key"]
        city = WEATHER_CITIES.get(ck)
        if not city:
            continue

        # Recompute model probability
        is_low = ticker_info["is_low"]
        days_out = (ticker_info["date"] - datetime.date.today()).days
        if days_out < 0:
            continue

        await asyncio.sleep(RATE["nws_delay"])
        nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
        if not nws:
            continue

        if is_low:
            dh = next((l for l in parse_daily_lows(nws)
                       if l["date"] == ticker_info["date"].isoformat()), None)
            ft = correct_low_forecast(dh["low_f"], days_out) if dh else None
        else:
            dh = next((h for h in parse_daily_highs(nws)
                       if h["date"] == ticker_info["date"].isoformat()), None)
            ft = dh["high_f"] if dh else None
        if ft is None:
            continue

        sigma = compute_sigma(RISK_LIMITS.get("optimal_sigma", 2.0), days_out, is_low)  # Tune from backtest
        members = state.ensemble_cache.get(ck, {}).get(
            ticker_info["date"].isoformat(), [])

        prob = compute_bracket_probability(
            ticker_info["low"], ticker_info["high"], ticker_info["type"],
            ensemble_members=members if members else None,
            nws_forecast=ft, nws_sigma=sigma,
            station_obs=state.station_cache.get(ck) if days_out == 0 else None,
            is_high=not is_low, days_out=days_out,
        )

        # Current edge (NO side)
        fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
        current_edge = mid - prob - fee_rate
        original_edge = info.get("edge", 0)
        limit_price = info.get("entry", 0)

        # Would fill be adverse? Check if NO ask has moved above our limit
        no_ask = prices["no_ask"]
        fill_adverse = no_ask > 0 and no_ask > limit_price * 1.15  # >15% worse than limit

        should_cancel = False
        cancel_reason = ""

        if age > RESTING_MAX_AGE:
            should_cancel = True
            cancel_reason = (f"max age exceeded: {age/60:.0f}min > {RESTING_MAX_AGE//60}min "
                            f"— unfillable price, freeing capital")
        elif current_edge < 0.05:
            should_cancel = True
            cancel_reason = (f"edge evaporated: {original_edge*100:+.1f}% → "
                            f"{current_edge*100:+.1f}% (below 5% floor)")
        elif fill_adverse:
            should_cancel = True
            cancel_reason = (f"fill would be adverse: ask ${no_ask:.2f} vs "
                            f"our limit ${limit_price:.2f}")
        elif current_edge < original_edge * 0.5:
            should_cancel = True
            cancel_reason = (f"edge degraded >50%: {original_edge*100:+.1f}% → "
                            f"{current_edge*100:+.1f}%")

        if should_cancel:
            order_id = resting_details.get(ticker, {}).get("order_id")
            if order_id:
                await asyncio.sleep(RATE["kalshi_delay"])
                try:
                    path = f"/trade-api/v2/portfolio/orders/{order_id}"
                    headers = auth_headers(api_key, api_secret, "DELETE", path)
                    resp = await client.delete(f"{BASE_URL}{path}", headers=headers)
                    if resp.status_code < 300:
                        cancelled += 1
                        state.resting_tickers.discard(ticker)
                        state.resting_order_info.pop(ticker, None)
                        state.log(f"  CANCELLED stale order {ticker} "
                                  f"(age {age/60:.0f}min) — {cancel_reason}")
                        state.log_trade("cancel", ticker, "no", 0, limit_price,
                                        current_edge, prob, mid,
                                        reason=cancel_reason)
                    else:
                        state.log(f"  Cancel failed {ticker}: {resp.text[:60]}")
                except Exception as e:
                    state.log(f"  Cancel error {ticker}: {e}")
        else:
            state.log(f"  Stale order {ticker} (age {age/60:.0f}min) — "
                      f"edge still good: {current_edge*100:+.1f}%, holding")

    return cancelled


async def check_for_fresh_nws(client, state):
    """
    Poll NWS for forecast changes across ALL cities.

    Returns list of changes: [{city_key, date, type, old_value, new_value}]
    Empty list = no changes detected.

    In scalp mode: checks all 20 cities, highs AND lows, today AND tomorrow.
    In default mode: checks 3 reference cities, tomorrow's high only (original behavior).
    """
    changes = []
    today_str = datetime.date.today().isoformat()
    tomorrow_str = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()

    # Check all cities (needed for freshness tracking), both today and tomorrow
    check_cities = list(WEATHER_CITIES.keys())
    check_dates = [today_str, tomorrow_str]

    for ck in check_cities:
        city = WEATHER_CITIES.get(ck)
        if not city: continue

        await asyncio.sleep(RATE["nws_delay"])
        nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=False)
        if not nws: continue

        highs = parse_daily_highs(nws)
        lows = parse_daily_lows(nws)

        # Initialize per-city forecast store
        if ck not in state.last_nws_forecasts:
            state.last_nws_forecasts[ck] = {}

        for date_str in check_dates:
            dh = next((h for h in highs if h["date"] == date_str), None)
            dl = next((l for l in lows if l["date"] == date_str), None)

            forecast_key = date_str
            prev = state.last_nws_forecasts[ck].get(forecast_key)

            new_high = dh["high_f"] if dh else None
            new_low = dl["low_f"] if dl else None

            if prev is None:
                # First check — store baseline
                state.last_nws_forecasts[ck][forecast_key] = {
                    "high": new_high, "low": new_low, "ts": _time.time()
                }
                if new_high is not None:
                    state.log(f"  NWS baseline {city['name']} {date_str}: "
                              f"high {new_high}F, low {new_low}F")
            else:
                # Check for high temp changes
                if (new_high is not None and prev.get("high") is not None
                        and abs(new_high - prev["high"]) >= 1.0):
                    state.log(f"  FRESH NWS: {city['name']} {date_str} HIGH "
                              f"{prev['high']}F → {new_high}F")
                    changes.append({
                        "city_key": ck, "date": date_str, "type": "high",
                        "old_value": prev["high"], "new_value": new_high,
                    })
                    state.last_forecast_change[ck] = _time.time()

                # Check for low temp changes
                if (new_low is not None
                        and prev.get("low") is not None
                        and abs(new_low - prev["low"]) >= 1.0):
                    state.log(f"  FRESH NWS: {city['name']} {date_str} LOW "
                              f"{prev['low']}F → {new_low}F")
                    changes.append({
                        "city_key": ck, "date": date_str, "type": "low",
                        "old_value": prev["low"], "new_value": new_low,
                    })
                    state.last_forecast_change[ck] = _time.time()

                # Update stored values
                state.last_nws_forecasts[ck][forecast_key] = {
                    "high": new_high if new_high is not None else prev.get("high"),
                    "low": new_low if new_low is not None else prev.get("low"),
                    "ts": _time.time(),
                }

    return changes


async def fetch_station_obs(client, state):
    """
    Fetch station obs for all cities (rate-limited NWS).

    In scalp mode: also detect divergences between station temps and
    NWS forecasts. Returns list of cities with significant divergences
    (significant difference for day-0 markets).

    Returns: list[dict] of divergences [{city_key, divergence_f, direction, peaked}]
    """
    divergences = []
    today_str = datetime.date.today().isoformat()

    for ck in WEATHER_CITIES:
        sid = STATION_IDS.get(ck) if HAS_ENSEMBLE else None
        if not sid: continue
        try:
            await asyncio.sleep(RATE["nws_delay"])
            obs = await get_station_observation(sid, client)
            if not obs: continue
            state.station_cache[ck] = obs

            # Scalp mode: detect divergences from forecast
            if not RATE["scalp_mode"]:
                continue

            prev_forecast = state.last_nws_forecasts.get(ck, {}).get(today_str)
            if not prev_forecast:
                continue

            # Check high temp divergence — ONLY during daytime hours
            # At night, station "today_high" is from yesterday, not today
            hour_now = datetime.datetime.now(ET).hour
            if hour_now < 8 or hour_now > 20:
                continue  # Skip divergence check at night — data is stale

            forecast_high = prev_forecast.get("high")
            station_high = obs.get("today_high_f") or obs.get("temp_f")
            peaked = obs.get("high_is_final", False)

            STATION_DIV_THRESHOLD = 3.0  # Tune: min F divergence to flag
            if forecast_high is not None and station_high is not None:
                div = station_high - forecast_high
                if abs(div) >= STATION_DIV_THRESHOLD:
                    city_name = WEATHER_CITIES[ck]["name"]
                    direction = "hotter" if div > 0 else "cooler"
                    state.log(f"  STATION DIVERGENCE: {city_name} actual {station_high:.0f}F "
                              f"vs forecast {forecast_high:.0f}F ({direction}, "
                              f"{'peaked' if peaked else 'still rising'})")
                    divergences.append({
                        "city_key": ck, "divergence_f": div,
                        "direction": direction, "peaked": peaked,
                    })
                    state.station_divergences[ck] = {
                        "divergence_f": div, "direction": direction, "peaked": peaked,
                        "station_temp": station_high, "forecast_temp": forecast_high,
                    }
        except Exception as e:
            state.log(f"  Station obs error {ck}: {e}")

    return divergences


async def fetch_ensemble_if_due(client, state):
    """Only fetch ensemble at model run hours to conserve Open-Meteo quota."""
    hour = datetime.datetime.now(ET).hour
    if hour not in RATE["ensemble_hours"]:
        return  # Not a model run hour
    if _time.time() - state.last_ensemble_fetch < 3600:
        return  # Already fetched this hour

    state.log("Fetching ensemble data (model run hour)...")
    for ck, city in WEATHER_CITIES.items():
        try:
            ens = await fetch_ensemble_members(city["lat"], city["lon"], client, use_cache=False)
            if ens: state.ensemble_cache[ck] = ens
            await asyncio.sleep(2.0)  # 429 fix — Open-Meteo rate limits
        except Exception as e:
            state.log(f"  Ensemble fetch error {ck}: {e}")

    state.last_ensemble_fetch = _time.time()
    state.log(f"Ensemble updated for {len(state.ensemble_cache)} cities")


# ── Dislocation detection (scalp mode) ────────────────────────────────────────

async def detect_dislocations(client, api_key, api_secret, state, changed_cities=None,
                               target_dates=None):
    """
    Compare model fair value to live market price for specific cities.

    When NWS data changes or station obs diverge, market prices may lag behind
    the new fair value. This function detects those dislocations and returns
    actionable trade signals.

    Args:
        changed_cities: list of city_keys to check (from NWS changes or station divergence).
                       If None, checks all cities with active positions.
        target_dates: set of dates to check. If None, uses today + tomorrow.

    Returns: list of dislocation dicts sorted by edge (highest first), same format
             as scan_opportunities() so they can be passed to execute_buys().
    """
    if not RATE["scalp_mode"]:
        return []

    sigma = RISK_LIMITS.get("optimal_sigma", 2.0)  # Tune from backtest
    max_edge = RISK_LIMITS.get("max_edge", 0.45)
    max_disl = RATE["max_dislocation"]         # 20c cap
    fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)

    if target_dates is None:
        today = datetime.date.today()
        target_dates = {today, today + datetime.timedelta(days=1)}

    # Determine which cities to scan (excluding blacklisted)
    if changed_cities:
        cities_to_check = {ck: WEATHER_CITIES[ck] for ck in changed_cities
                           if ck in WEATHER_CITIES and ck not in CITY_BLACKLIST}
    else:
        pos_cities = set()
        for ticker in state.positions:
            info = parse_ticker_info(ticker)
            if info:
                pos_cities.add(info["city_key"])
        cities_to_check = {ck: WEATHER_CITIES[ck] for ck in pos_cities
                           if ck in WEATHER_CITIES}

    if not cities_to_check:
        return []

    dislocations = []

    for ck, city in cities_to_check.items():
        nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
        if not nws: continue
        highs = parse_daily_highs(nws)
        lows = parse_daily_lows(nws)

        for st in ["high_series", "low_series"]:
            series = city.get(st)
            if not series: continue
            is_low = "low" in st

            if EngineState.is_blocked_hour():
                continue
            max_city_exposure = max(8.00, state.balance * 0.10)
            if state.city_daily_exposure[ck] >= max_city_exposure:
                continue

            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                mkts = await fetch_kalshi(series, client, use_cache=False)
            except Exception as e:
                state.log(f"  Dislocation fetch error {series}: {e}")
                continue

            for m in mkts:
                if m.get("status") not in ("active", "open", "initialized"):
                    continue
                ticker = m.get("ticker", "")
                title = m.get("title", "")
                info = parse_ticker_info(ticker, title)
                if not info or info["date"] not in target_dates:
                    continue
                if ticker in state.positions:
                    continue

                bracket_key = f"{info['city_key']}_{info['date']}_{info['type']}_{info['low']}_{info['high']}"
                if bracket_key in state.bought_brackets:
                    continue

                date_str = info["date"].isoformat()
                days_out = (info["date"] - datetime.date.today()).days
                if days_out < 0:
                    continue

                if is_low:
                    dh = next((l for l in lows if l["date"] == date_str), None)
                    ft = correct_low_forecast(dh["low_f"], days_out) if dh else None
                else:
                    dh = next((h for h in highs if h["date"] == date_str), None)
                    ft = dh["high_f"] if dh else None
                if ft is None:
                    continue

                # Forecast-boundary filter: require sufficient distance from bracket edge
                FORECAST_BRACKET_MIN_DIST = 4.0  # Tune: min F distance from bracket
                if info["type"] == "bracket":
                    dist_to_low = abs(ft - info["low"])
                    dist_to_high = abs(ft - info["high"])
                    if min(dist_to_low, dist_to_high) < FORECAST_BRACKET_MIN_DIST:
                        continue

                members = state.ensemble_cache.get(ck, {}).get(date_str, [])
                adj_sigma = compute_sigma(sigma, days_out, is_low)

                prob = compute_bracket_probability(
                    info["low"], info["high"], info["type"],
                    ensemble_members=members if members else None,
                    nws_forecast=ft, nws_sigma=adj_sigma,
                    station_obs=state.station_cache.get(ck) if days_out == 0 else None,
                    is_high=not is_low, days_out=days_out,
                )
                prob = calibrate_probability(prob)

                prices = parse_prices(m)
                mid = prices["mid_price"]
                if mid <= 0.01 or mid >= 0.99:
                    continue

                # Fee-adjusted edge with forecast freshness decay
                # Bypass freshness gate when forecast is far from bracket
                raw_edge = mid - prob
                forecast_dist = min(abs(ft - info["low"]), abs(ft - info["high"])) if info["type"] == "bracket" else abs(ft - info["low"])
                if forecast_dist >= FRESHNESS_DISTANCE_BYPASS:
                    freshness = 1.0
                else:
                    freshness = state.forecast_freshness(ck)
                no_edge = (raw_edge - fee_rate) * freshness
                no_edge = validate_edge(no_edge, is_low=is_low)  # cap: 15% LOW, 30% HIGH
                effective_min = 0.10 if is_low else 0.03  # Tune from backtest
                if days_out == 0:
                    effective_min = max(effective_min, 0.03)  # Tune from backtest
                if no_edge < effective_min:
                    continue

                no_ask = prices["no_ask"]
                base_entry = no_ask if no_ask > 0.02 else (1 - mid)

                # NO price range filter
                if base_entry > MAX_NO_PRICE or base_entry < MIN_NO_PRICE:
                    continue

                entry = max(0.02, base_entry)

                # Kelly sizing with city predictability
                city_pred = CITY_PREDICTABILITY.get(ck, 1.2)
                kelly_fraction = 0.5 / city_pred
                kelly_f = no_edge / mid if mid > 0 else 0
                kelly_sizing = min(
                    RISK_LIMITS.get("max_single_bracket", 0.15),
                    kelly_f * kelly_fraction * state.risk_gate.kelly_multiplier,
                )
                kelly_sizing = max(0.01, kelly_sizing)

                dislocations.append({
                    "ticker": ticker, "city": city["name"], "label": info["label"],
                    "entry": round(entry, 3), "edge": round(no_edge, 3),
                    "raw_edge": round(raw_edge, 3),
                    "model_prob": round(prob, 3), "market_mid": round(mid, 3),
                    "no_ask_cents": max(1, int(entry * 100)), "days_out": days_out,
                    "kelly_sizing": round(kelly_sizing, 4),
                    "high_conviction": no_edge >= HIGH_CONVICTION_EDGE,
                    "city_key": ck,
                    "trigger": "dislocation",
                })

    dislocations.sort(key=lambda o: -o["edge"])
    max_pos = RISK_LIMITS.get("max_positions", 15)
    if dislocations:
        state.log(f"  DISLOCATIONS: {len(dislocations)} found "
                  f"(top edge: {dislocations[0]['edge']*100:+.1f}% on {dislocations[0]['ticker']})")
    return dislocations[:max_pos]


# ── Market scanning ───────────────────────────────────────────────────────────

def parse_ticker_info(ticker, title=""):
    parts = ticker.split("-")
    if len(parts) < 3: return None
    series, bp = parts[0], parts[2]
    try: d = datetime.datetime.strptime(parts[1], "%y%b%d").date()
    except (ValueError, TypeError):
        try: d = datetime.datetime.strptime(parts[1], "%d%b%y").date()
        except (ValueError, TypeError): return None
    ck = None
    for k, c in WEATHER_CITIES.items():
        if series == c.get("high_series") or series == c.get("low_series"):
            ck = k; break
    if not ck: return None
    is_low = "LOWT" in series
    if bp.startswith("B"):
        try:
            mid = float(bp[1:])
            return {"city_key": ck, "date": d, "type": "bracket",
                    "low": int(mid-0.5), "high": int(mid+0.5),
                    "label": f"{int(mid-0.5)}-{int(mid+0.5)}F", "is_low": is_low}
        except (ValueError, TypeError): return None
    elif bp.startswith("T"):
        try: th = int(float(bp[1:]))
        except (ValueError, TypeError): return None
        if "<" in title: return {"city_key": ck, "date": d, "type": "below", "low": th, "high": th, "label": f"<{th}F", "is_low": is_low}
        elif ">" in title: return {"city_key": ck, "date": d, "type": "above", "low": th, "high": th, "label": f">{th}F", "is_low": is_low}
    return None


async def scan_opportunities(client, state, target_dates):
    """Full market scan with rate limiting, fee-adjusted edge, Kelly sizing,
    max NO price filter, and city predictability weighting."""
    sigma = RISK_LIMITS.get("optimal_sigma", 2.0)  # Tune from backtest
    max_edge = RISK_LIMITS.get("max_edge", 0.45)
    max_pos = RISK_LIMITS.get("max_positions", 15)
    fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)

    # Get resting orders to prevent duplicate limit orders
    resting, _ = await fetch_resting_orders(client, state._api_key, state._api_secret)
    if resting:
        state.log(f"  {len(resting)} resting orders (will skip these tickers)")

    opportunities = []

    for ck, city in WEATHER_CITIES.items():
        if ck in CITY_BLACKLIST:
            continue
        # NWS forecast (cached 30 min)
        await asyncio.sleep(RATE["nws_delay"])
        nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
        if not nws: continue
        highs = parse_daily_highs(nws)
        lows = parse_daily_lows(nws)

        for st in ["high_series", "low_series"]:
            series = city.get(st)
            if not series: continue
            is_low = "low" in st
            hour_now = datetime.datetime.now(ET).hour

            # Block 7:30-9:00 AM ET: market noise, other bots active.
            # 7:00-7:30 open for GFS 06Z reaction. Hour 9+ open.
            if EngineState.is_blocked_hour():
                continue

            # Per-city daily exposure cap: scales with bankroll (10% per city)
            max_city_exposure = max(8.00, state.balance * 0.10)
            if state.city_daily_exposure[ck] >= max_city_exposure:
                continue

            # Kalshi markets (rate-limited)
            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                mkts = await fetch_kalshi(series, client, use_cache=True)
            except Exception as e:
                state.log(f"  Fetch error {series}: {e}")
                continue

            for m in mkts:
                if m.get("status") not in ("active", "open", "initialized"): continue
                ticker = m.get("ticker", "")
                title = m.get("title", "")
                info = parse_ticker_info(ticker, title)
                if not info or info["date"] not in target_dates: continue
                if ticker in state.positions: continue
                if ticker in resting: continue

                # Prevent double-buying the same bracket
                bracket_key = f"{info['city_key']}_{info['date']}_{info['type']}_{info['low']}_{info['high']}"
                if bracket_key in state.bought_brackets:
                    continue

                date_str = info["date"].isoformat()
                days_out = (info["date"] - datetime.date.today()).days
                if days_out < 0: continue

                if is_low:
                    dh = next((l for l in lows if l["date"] == date_str), None)
                    ft = correct_low_forecast(dh["low_f"], days_out) if dh else None
                else:
                    dh = next((h for h in highs if h["date"] == date_str), None)
                    ft = dh["high_f"] if dh else None
                if ft is None: continue

                members = state.ensemble_cache.get(ck, {}).get(date_str, [])
                adj_sigma = compute_sigma(sigma, days_out, is_low)

                prob = compute_bracket_probability(
                    info["low"], info["high"], info["type"],
                    ensemble_members=members if members else None,
                    nws_forecast=ft, nws_sigma=adj_sigma,
                    station_obs=state.station_cache.get(ck) if days_out == 0 else None,
                    is_high=not is_low, days_out=days_out,
                )

                prices = parse_prices(m)
                mid = prices["mid_price"]
                if mid <= 0.01 or mid >= 0.99: continue

                # NOTE: market_consensus_adjust removed — it was killing all edges
                # by pulling model probability toward market before edge calculation.
                # The edge cap + MAX_NO_PRICE + spread cap already prevent moonshots.

                # Fee-adjusted edge with forecast freshness decay
                raw_edge = mid - prob
                forecast_dist = min(abs(ft - info["low"]), abs(ft - info["high"])) if info["type"] == "bracket" else abs(ft - info["low"])
                if forecast_dist >= FRESHNESS_DISTANCE_BYPASS:
                    freshness = 1.0
                else:
                    freshness = state.forecast_freshness(ck)
                no_edge = (raw_edge - fee_rate) * freshness
                no_edge = validate_edge(no_edge, is_low=is_low)

                effective_min = 0.10 if is_low else 0.03  # Tune from backtest
                if days_out == 0:
                    effective_min = max(effective_min, 0.03)  # Tune from backtest
                if no_edge < effective_min: continue

                no_ask = prices["no_ask"]
                base_entry = no_ask if no_ask > 0.02 else (1 - mid)

                if base_entry > MAX_NO_PRICE or base_entry < MIN_NO_PRICE:
                    continue

                # Smart entry: taker for high-edge, maker for moderate-edge
                spread = prices.get("yes_ask", 0) - prices.get("yes_bid", 0) if prices.get("yes_bid", 0) > 0 else 0.05
                entry = smart_entry_price(base_entry, no_edge, spread)

                # Kelly sizing via model.py (correct binary market formula)
                ct, kelly_sizing = kelly_size(
                    edge=no_edge, entry_price=entry, balance=state.balance,
                    city_key=ck, risk_multiplier=state.risk_gate.kelly_multiplier,
                    max_fraction=RISK_LIMITS.get("max_single_bracket", 0.20),
                    model_prob=prob, market_mid=mid,
                    market_volume=prices.get("volume", 0),
                )

                if ct == 0:
                    continue

                opportunities.append({
                    "ticker": ticker, "city": city["name"], "label": info["label"],
                    "entry": round(entry, 3), "edge": round(no_edge, 3),
                    "raw_edge": round(raw_edge, 3),
                    "model_prob": round(prob, 3), "market_mid": round(mid, 3),
                    "no_ask_cents": max(1, int(entry * 100)), "days_out": days_out,
                    "kelly_sizing": round(kelly_sizing, 4),
                    "high_conviction": no_edge >= HIGH_CONVICTION_EDGE,
                    "city_key": ck,
                    "volume": prices.get("volume", 0),
                })

    opportunities.sort(key=lambda o: -o["edge"])
    return opportunities[:max_pos]


# ── Position eval + sell ──────────────────────────────────────────────────────

async def eval_and_sell(client, api_key, api_secret, state, sell_resolved=False):
    """Check positions, sell losers at bid. With sell_resolved=True, also
    sells positions where our side bid >= $0.95 (effectively won)."""
    freed = 0
    positions = await fetch_positions(client, api_key, api_secret)
    # Preserve entry_ts and other metadata from state.positions
    for ticker, pos in positions.items():
        if ticker in state.positions:
            old = state.positions[ticker]
            if "entry_ts" in old:
                pos["entry_ts"] = old["entry_ts"]
            if "entry_edge" in old:
                pos["entry_edge"] = old["entry_edge"]
    # Replace state positions (removes positions no longer in API)
    state.positions = positions

    state.cached_prices = {}  # Reset cache each eval cycle
    _sold_this_cycle = set()  # Prevent double-sell within same eval cycle
    for ticker, pos in list(positions.items()):
        # Double-sell guard: skip tickers already sold this cycle or very recently
        if ticker in _sold_this_cycle:
            continue
        if ticker in state.sold_tickers:
            sold_ago = _time.time() - state.sold_tickers[ticker].get("ts", 0)
            if sold_ago < 120:  # sold within last 2 min — skip
                continue
        await asyncio.sleep(RATE["kalshi_delay"])
        try:
            resp = await client.get(f"{BASE_URL}/trade-api/v2/markets/{ticker}")
            if resp.status_code != 200: continue
            mkt = resp.json().get("market", resp.json())
            prices = parse_prices(mkt)
            title = mkt.get("title", "")
        except Exception as e:
            state.log(f"  Market fetch error {ticker}: {e}")
            continue

        state.cached_prices[ticker] = prices  # Cache for recycling

        info = parse_ticker_info(ticker, title)
        if not info: continue

        side = pos["side"]
        entry = pos["entry"]
        qty = pos["qty"]
        our_bid = prices["yes_bid"] if side == "yes" else prices["no_bid"]
        has_bid = our_bid >= 0.01
        mid = prices["mid_price"]

        # ── Resolved position sell (consolidated from 6:30 AM sweep) ──
        if sell_resolved and our_bid >= 0.95:
            should_sell = True
            reason = f"Resolved — {side} bid ${our_bid:.2f} >= $0.95"
            # Skip the rest of the analysis, go straight to sell
            path = "/trade-api/v2/portfolio/orders"
            headers = auth_headers(api_key, api_secret, "POST", path)
            body = {"ticker": ticker, "action": "sell", "side": side, "count": qty, "type": "limit"}
            body["yes_price" if side == "yes" else "no_price"] = max(1, int(our_bid * 100) - 1)

            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                resp2 = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
                if resp2.status_code < 300:
                    proceeds = our_bid * qty
                    freed += proceeds
                    state.daily_sells += 1
                    pnl = state.record_sell_pnl(entry, our_bid, qty)
                    state.log(f"RESOLVED SELL {side.upper()} {qty}x {ticker} @${our_bid:.2f} "
                              f"P&L: ${pnl:+.2f} — {reason}")
                    state.log_trade("sell", ticker, side, qty, our_bid, 0, 0, mid,
                                    reason=reason, extra={"pnl": round(pnl, 2)})
                    if ticker in state.positions: del state.positions[ticker]
                    _sold_this_cycle.add(ticker)
                    state.entry_probs.pop(ticker, None)
                    state.entry_edges.pop(ticker, None)
                    state.sell_warnings.pop(ticker, None)
                else:
                    state.log(f"  Resolved sell failed {ticker}: {resp2.text[:40]}")
            except Exception as e:
                state.log(f"  Resolved sell error {ticker}: {e}")
            continue

        # ── Position value tracking ──
        if side == "yes":
            our_value = mid
        else:
            our_value = 1 - mid

        prev_snap = state.price_snapshots.get(ticker)
        adverse_move = 0.0
        if prev_snap and prev_snap["our_value"] > 0.01:
            adverse_move = (our_value - prev_snap["our_value"]) / prev_snap["our_value"]

        state.price_snapshots[ticker] = {
            "mid": mid, "our_value": our_value, "ts": _time.time()
        }

        # ── Take-profit ──
        TAKE_PROFIT_PCT = 0.40  # Tune from paper trading P&L analysis
        unrealized_pnl_pct = (our_value - entry) / entry if entry > 0 else 0
        if unrealized_pnl_pct >= TAKE_PROFIT_PCT and has_bid:
            # Sell as MAKER at mid-price for better fill (Whelan 2025: makers +1.12%)
            our_ask = prices.get("no_ask", our_bid) if side == "no" else prices.get("yes_ask", our_bid)
            maker_price = max(our_bid, int(((our_bid + our_ask) / 2) * 100) / 100)
            path = "/trade-api/v2/portfolio/orders"
            headers = auth_headers(api_key, api_secret, "POST", path)
            body = {"ticker": ticker, "action": "sell", "side": side, "count": qty, "type": "limit"}
            body["yes_price" if side == "yes" else "no_price"] = max(1, int(maker_price * 100))

            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
                if resp.status_code < 300:
                    proceeds = maker_price * qty
                    freed += proceeds
                    state.daily_sells += 1
                    pnl = state.record_sell_pnl(entry, maker_price, qty)
                    state.log(f"TAKE PROFIT {side.upper()} {qty}x {ticker} @${maker_price:.2f} "
                              f"(+{unrealized_pnl_pct*100:.0f}%) P&L: ${pnl:+.2f}")
                    state.log_trade("sell", ticker, side, qty, maker_price, edge if 'edge' in dir() else 0,
                                    0, mid, reason="take_profit_40pct",
                                    extra={"pnl": round(pnl, 2), "unrealized_pct": round(unrealized_pnl_pct, 3)})
                    if ticker in state.positions: del state.positions[ticker]
                    _sold_this_cycle.add(ticker)
                    state.sold_tickers[ticker] = {"ts": _time.time(), "reason": "take_profit"}
                    state.entry_probs.pop(ticker, None)
                    state.entry_edges.pop(ticker, None)
                    state.sell_warnings.pop(ticker, None)
                else:
                    state.log(f"  Take-profit sell failed {ticker}: {resp.text[:40]}")
            except Exception as e:
                state.log(f"  Take-profit error {ticker}: {e}")
            continue

        # Adverse move logging (no sell — H8 conditional exit removed after backtest showed it hurts combined with TP)
        if adverse_move < -0.40 and prev_snap:
            pct = adverse_move * 100
            elapsed = (_time.time() - prev_snap["ts"]) / 60
            state.log(f"  ADVERSE MOVE {ticker}: {pct:.1f}% in {elapsed:.0f}min "
                      f"(${prev_snap['our_value']:.2f}→${our_value:.2f}) — holding")

        # Quick prob check
        days_out = (info["date"] - datetime.date.today()).days
        sigma = compute_sigma(RISK_LIMITS.get("optimal_sigma", 2.0), days_out, info["is_low"])  # Tune from backtest

        await asyncio.sleep(RATE["nws_delay"])
        nws = await get_nws_forecast(
            WEATHER_CITIES[info["city_key"]]["lat"],
            WEATHER_CITIES[info["city_key"]]["lon"],
            client, use_cache=True)
        if not nws: continue

        if info["is_low"]:
            dh = next((l for l in parse_daily_lows(nws) if l["date"] == info["date"].isoformat()), None)
            ft = dh["low_f"] if dh else None  # No bias correction in eval — use raw forecast
        else:
            dh = next((h for h in parse_daily_highs(nws) if h["date"] == info["date"].isoformat()), None)
            ft = dh["high_f"] if dh else None

        obs = state.station_cache.get(info["city_key"]) if days_out == 0 else None
        if ft is None and obs:
            if not info["is_low"]:
                ft = obs.get("today_high_f", obs.get("temp_f"))
            else:
                ft = obs.get("today_low_f", obs.get("temp_f"))
        if ft is None: continue

        # LOW temps: blend forecast with station trajectory
        if info["is_low"] and days_out == 0 and obs:
            current_temp = obs.get("temp_f", ft)
            obs_low = obs.get("today_low_f", current_temp)
            hour_utc = obs.get("utc_hour", 12)
            hour_et = (hour_utc - 4) % 24
            # Tune LOW temp forecast blending from station vs NWS accuracy analysis
            if hour_et >= 19 or hour_et < 23:
                ft = ft * 0.5 + min(current_temp, ft + 3) * 0.5
                sigma = 2.0  # Tune from backtest
            elif hour_et >= 23 or hour_et < 3:
                ft = ft * 0.5 + min(current_temp, obs_low + 2) * 0.5
                sigma = 2.0  # Tune from backtest
            elif 3 <= hour_et < 7:
                ft = ft * 0.5 + obs_low * 0.5
                sigma = 2.0  # Tune from backtest
            else:
                sigma = 2.0  # Tune from backtest
        elif info["is_low"] and days_out == 0:
            sigma = 3.5

        members = state.ensemble_cache.get(info["city_key"], {}).get(info["date"].isoformat(), [])
        prob = compute_bracket_probability(
            info["low"], info["high"], info["type"],
            ensemble_members=members if members else None,
            nws_forecast=ft, nws_sigma=sigma,
            station_obs=obs if not info["is_low"] else None,
            is_high=not info["is_low"], days_out=days_out,
        )

        mid = prices["mid_price"]
        if side == "yes": raw_edge = prob - mid
        else: raw_edge = mid - prob

        edge = max(-1.0, min(0.40, raw_edge))

        if mid >= 0.98 or mid <= 0.02:
            edge = 0

        # ── NEW: Continuous Kelly re-evaluation (Browne & Whitt 1996) ──
        # If current Kelly fraction is zero (edge evaporated), exit to free capital.
        fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
        if side == "no":
            current_kelly_edge = mid - prob - fee_rate
        else:
            current_kelly_edge = prob - mid - fee_rate

        entry_edge_val = state.entry_edges.get(ticker, 0.10)
        if current_kelly_edge <= 0 and has_bid and entry_edge_val > 0:
            # Edge has fully evaporated — Kelly says hold zero
            # But only sell if we've held long enough (avoid selling on transient noise)
            entry_ts_kelly = pos.get("entry_ts", pos.get("ts"))
            hours_held_kelly = 999  # default: assume old positions have been held long enough
            if entry_ts_kelly:
                if isinstance(entry_ts_kelly, (int, float)):
                    hours_held_kelly = (_time.time() - entry_ts_kelly) / 3600
                else:
                    try:
                        hours_held_kelly = (_time.time() - datetime.datetime.fromisoformat(
                            str(entry_ts_kelly)).timestamp()) / 3600
                    except Exception:
                        pass

            KELLY_EXIT_MIN_HOURS = 4  # Tune: too short = noise, too long = capital lock
            if hours_held_kelly >= KELLY_EXIT_MIN_HOURS:
                # Sell as maker at mid for better fill
                our_ask = prices.get("no_ask", our_bid) if side == "no" else prices.get("yes_ask", our_bid)
                maker_price = max(our_bid, int(((our_bid + our_ask) / 2) * 100) / 100)
                path = "/trade-api/v2/portfolio/orders"
                headers = auth_headers(api_key, api_secret, "POST", path)
                body = {"ticker": ticker, "action": "sell", "side": side, "count": qty, "type": "limit"}
                body["yes_price" if side == "yes" else "no_price"] = max(1, int(maker_price * 100))

                await asyncio.sleep(RATE["kalshi_delay"])
                try:
                    resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
                    if resp.status_code < 300:
                        proceeds = maker_price * qty
                        freed += proceeds
                        state.daily_sells += 1
                        pnl = state.record_sell_pnl(entry, maker_price, qty)
                        state.log(f"KELLY EXIT {side.upper()} {qty}x {ticker} @${maker_price:.2f} "
                                  f"edge {current_kelly_edge*100:+.1f}% (was {entry_edge_val*100:+.1f}%) "
                                  f"P&L: ${pnl:+.2f}")
                        state.log_trade("sell", ticker, side, qty, maker_price, current_kelly_edge,
                                        prob, mid, reason="kelly_exit_zero_edge",
                                        extra={"pnl": round(pnl, 2),
                                               "entry_edge": round(entry_edge_val, 3),
                                               "current_edge": round(current_kelly_edge, 3)})
                        if ticker in state.positions: del state.positions[ticker]
                        _sold_this_cycle.add(ticker)
                        state.sold_tickers[ticker] = {"ts": _time.time(), "reason": "kelly_exit"}
                        state.entry_probs.pop(ticker, None)
                        state.entry_edges.pop(ticker, None)
                        state.sell_warnings.pop(ticker, None)
                    else:
                        state.log(f"  Kelly exit failed {ticker}: {resp.text[:40]}")
                except Exception as e:
                    state.log(f"  Kelly exit error {ticker}: {e}")
                continue

        # ── Sell decision ──
        # Only sell on physics-based certainty, not market noise.
        should_sell = False
        reason = ""

        # Rule 1: Model says near-zero probability — certain loser
        if side == "yes" and prob < 0.02 and has_bid:
            should_sell = True; reason = f"Model prob {prob*100:.1f}% ≈ 0 — certain loser"
        elif side == "no" and prob > 0.98 and has_bid:
            should_sell = True; reason = f"Model prob {prob*100:.1f}% ≈ 100 — NO loses"

        # Rule 2: Station divergence override
        elif days_out == 0 and has_bid:
            station_div = state.station_divergences.get(info["city_key"])
            STATION_DIV_SELL_THRESHOLD = 5.0  # Tune: min F divergence to trigger sell
            if station_div and abs(station_div["divergence_f"]) >= STATION_DIV_SELL_THRESHOLD:
                div_f = station_div["divergence_f"]
                should_sell = True
                reason = (f"Station divergence {div_f:+.0f}F "
                          f"(actual {station_div.get('station_temp', '?')}F vs "
                          f"forecast {station_div.get('forecast_temp', '?')}F) — model stale")

        # Rule 3: Station obs override (physics is deterministic)
        elif obs and not info["is_low"] and days_out == 0 and has_bid:
            oh = obs.get("today_high_f") or obs.get("temp_f", 0)
            peaked = obs.get("high_is_final", False)
            if info["type"] == "bracket" and side == "no" and info["low"] <= oh <= info["high"] and peaked:
                should_sell = True; reason = f"Station {oh:.0f}F IN bracket, peaked — NO loses"
            elif info["type"] == "bracket" and side == "yes" and peaked and not (info["low"] <= oh <= info["high"]):
                should_sell = True; reason = f"Station {oh:.0f}F NOT in bracket {info['label']}, peaked — YES loses"
            elif info["type"] == "below" and side == "no" and oh < info["low"] and peaked:
                should_sell = True; reason = f"Station {oh:.0f}F < {info['low']}F, peaked — below YES wins, NO loses"
            elif info["type"] == "above" and side == "yes" and oh < info["low"] and peaked:
                should_sell = True; reason = f"Station {oh:.0f}F < {info['low']}F, peaked — above YES loses"

        # Rule 4: Information-based stop — station approaching bracket
        # Exit early when station data shows danger.
        # Triggers when ALL true:
        #   - Day-0 NO position on a bracket market
        #   - Station observed high is within threshold of bracket AND still rising
        #   - After 1 PM ET (station data is meaningful)
        #   - Current model edge below floor
        elif obs and not info["is_low"] and days_out == 0 and has_bid and side == "no":
            oh = obs.get("today_high_f") or obs.get("temp_f", 0)
            peaked = obs.get("high_is_final", False)
            hour_et = (obs.get("utc_hour", 12) - 4) % 24

            if info["type"] == "bracket" and not peaked and hour_et >= 13:
                dist_to_bracket = min(abs(oh - info["low"]), abs(oh - info["high"]))
                fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
                current_edge = mid - prob - fee_rate

                INFO_STOP_DIST = 3.0  # Tune: max F distance from bracket to trigger stop
                if dist_to_bracket <= INFO_STOP_DIST and current_edge < 0.05:
                    should_sell = True
                    reason = (f"INFO STOP: station {oh:.1f}F within {dist_to_bracket:.1f}F of bracket "
                              f"{info['label']}, rising, edge {current_edge*100:+.1f}% < 5%")

        if should_sell and has_bid:
            # Use maker pricing (mid) for non-urgent exits, bid-1c for urgent (physics-certain)
            is_urgent = "certain" in reason or "peaked" in reason or "Station" in reason
            if is_urgent:
                sell_price = max(0.01, our_bid - 0.01)  # taker: fast fill
            else:
                our_ask_sell = prices.get("no_ask", our_bid) if side == "no" else prices.get("yes_ask", our_bid)
                sell_price = max(our_bid, (our_bid + our_ask_sell) / 2)  # maker: mid price

            path = "/trade-api/v2/portfolio/orders"
            headers = auth_headers(api_key, api_secret, "POST", path)
            body = {"ticker": ticker, "action": "sell", "side": side, "count": qty, "type": "limit"}
            body["yes_price" if side == "yes" else "no_price"] = max(1, int(sell_price * 100))

            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
                if resp.status_code < 300:
                    proceeds = sell_price * qty
                    freed += proceeds
                    state.daily_sells += 1
                    pnl = state.record_sell_pnl(entry, sell_price, qty)
                    state.log(f"SOLD {side.upper()} {qty}x {ticker} @${sell_price:.2f} "
                              f"({'TAKER' if is_urgent else 'MAKER'}) "
                              f"P&L: ${pnl:+.2f} — {reason}")
                    state.log_trade("sell", ticker, side, qty, sell_price, edge, prob, mid,
                                    reason=reason, extra={"pnl": round(pnl, 2)})
                    if ticker in state.positions: del state.positions[ticker]
                    _sold_this_cycle.add(ticker)
                    state.sold_tickers[ticker] = {"ts": _time.time(), "reason": reason}
                    state.entry_probs.pop(ticker, None)
                    state.entry_edges.pop(ticker, None)
                    state.sell_warnings.pop(ticker, None)
                else:
                    state.log(f"  Sell failed {ticker}: {resp.text[:40]}")
            except Exception as e:
                state.log(f"  Sell error: {e}")

    return freed


async def recycle_worst_position(client, api_key, api_secret, state, new_edge):
    """Sell the lowest-edge held position to free capital for a better opportunity.
    Only recycles if: (1) we hold >= RECYCLE_MIN_HELD_POSITIONS,
    (2) new opp edge exceeds worst position edge by RECYCLE_MIN_EDGE_ADVANTAGE."""
    if len(state.positions) < RECYCLE_MIN_HELD_POSITIONS:
        return 0

    # Find the worst-edge position using cached prices from eval_and_sell
    # and live model re-evaluation (not stale entry_edges)
    worst_ticker = None
    worst_edge = float("inf")
    worst_prices = None
    for ticker in state.positions:
        pos = state.positions[ticker]

        # Use cached prices from most recent eval_and_sell cycle
        prices = state.cached_prices.get(ticker)
        if prices is None:
            # No cached prices — fetch live (fallback)
            await asyncio.sleep(RATE["kalshi_delay"])
            try:
                resp = await client.get(f"{BASE_URL}/trade-api/v2/markets/{ticker}")
                if resp.status_code != 200:
                    continue
                mkt = resp.json().get("market", resp.json())
                prices = parse_prices(mkt)
            except Exception:
                continue

        # Re-run model for true live edge (like resting order re-eval)
        ticker_info = parse_ticker_info(ticker)
        if ticker_info is None:
            continue
        ck = ticker_info["city_key"]
        city = WEATHER_CITIES.get(ck)
        if not city:
            continue

        days_out = (ticker_info["date"] - datetime.date.today()).days
        if days_out < 0:
            cur_edge = -1.0  # Expired — definitely worst
        else:
            nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
            if not nws:
                # Can't evaluate — protect this position
                cur_edge = float("inf")
            else:
                is_low = ticker_info["is_low"]
                if is_low:
                    dh = next((l for l in parse_daily_lows(nws) if l["date"] == ticker_info["date"].isoformat()), None)
                    ft = dh["low_f"] if dh else None  # No bias correction when evaluating held positions
                else:
                    dh = next((h for h in parse_daily_highs(nws) if h["date"] == ticker_info["date"].isoformat()), None)
                    ft = dh["high_f"] if dh else None

                if ft is None:
                    cur_edge = float("inf")  # Can't evaluate — protect
                else:
                    sigma = compute_sigma(RISK_LIMITS.get("optimal_sigma", 2.0), days_out, is_low)  # Tune from backtest
                    members = state.ensemble_cache.get(ck, {}).get(
                        ticker_info["date"].isoformat(), [])
                    obs = state.station_cache.get(ck) if days_out == 0 else None

                    prob = compute_bracket_probability(
                        ticker_info["low"], ticker_info["high"], ticker_info["type"],
                        ensemble_members=members if members else None,
                        nws_forecast=ft, nws_sigma=sigma,
                        station_obs=obs, is_high=not is_low, days_out=days_out,
                    )
                    fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
                    mid = prices["mid_price"]
                    cur_edge = mid - prob - fee_rate  # NO edge

        if cur_edge < worst_edge:
            worst_edge = cur_edge
            worst_ticker = ticker
            worst_prices = prices

    if worst_ticker is None:
        return 0

    # Only recycle if the new opportunity has significantly more edge
    if new_edge - worst_edge < RECYCLE_MIN_EDGE_ADVANTAGE:
        return 0

    # Only recycle positions with negative or near-zero current edge
    if worst_edge > 0.02:
        state.log(f"  Recycle skip: worst position {worst_ticker} still has {worst_edge*100:.1f}% edge")
        return 0

    pos = state.positions[worst_ticker]
    side = pos["side"]
    qty = pos["qty"]
    entry = pos["entry"]
    prices = worst_prices

    our_bid = prices["yes_bid"] if side == "yes" else prices["no_bid"]
    if our_bid < 0.01:
        return 0

    # Sell at bid
    path = "/trade-api/v2/portfolio/orders"
    headers = auth_headers(api_key, api_secret, "POST", path)
    body = {"ticker": worst_ticker, "action": "sell", "side": side, "count": qty, "type": "limit"}
    body["yes_price" if side == "yes" else "no_price"] = max(1, int(our_bid * 100) - 1)

    await asyncio.sleep(RATE["kalshi_delay"])
    try:
        resp2 = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
        if resp2.status_code < 300:
            proceeds = our_bid * qty
            pnl = state.record_sell_pnl(entry, our_bid, qty)
            state.daily_sells += 1
            state.log(f"RECYCLED {side.upper()} {qty}x {worst_ticker} @${our_bid:.2f} "
                      f"P&L: ${pnl:+.2f} — edge {worst_edge*100:.1f}% → freeing for {new_edge*100:.1f}%")
            state.log_trade("sell", worst_ticker, side, qty, our_bid, worst_edge, 0,
                            prices["mid_price"], reason="recycled_for_better_edge",
                            extra={"pnl": round(pnl, 2), "new_edge": round(new_edge, 3)})
            del state.positions[worst_ticker]
            state.sold_tickers[worst_ticker] = {"ts": _time.time(), "reason": "recycled"}
            state.entry_probs.pop(worst_ticker, None)
            state.entry_edges.pop(worst_ticker, None)
            state.sell_warnings.pop(worst_ticker, None)
            return proceeds
        else:
            state.log(f"  Recycle sell failed {worst_ticker}: {resp2.text[:40]}")
    except Exception as e:
        state.log(f"  Recycle sell error: {e}")

    return 0


async def execute_buys(client, api_key, api_secret, state, opps, budget):
    spent = 0

    # Always prioritize highest-edge trades first
    opps = sorted(opps, key=lambda o: -o.get("edge", 0))

    now = _time.time()
    REBUY_COOLDOWN = 600  # 10 minutes

    for opp in opps:
        if spent >= budget:
            # Recycle: sell worst position to free capital for better opportunity
            recycled = await recycle_worst_for_better(
                client, api_key, api_secret, state, opp["edge"])
            if recycled > 0:
                budget += recycled
                state.balance = await fetch_balance(client, api_key, api_secret)
            else:
                break
        if opp["ticker"] in state.positions: continue
        if opp["ticker"] in state.resting_tickers: continue

        # Re-buy cooldown
        sold_info = state.sold_tickers.get(opp["ticker"])
        if sold_info and (now - sold_info["ts"]) < REBUY_COOLDOWN:
            continue
        if sold_info and (now - sold_info["ts"]) >= REBUY_COOLDOWN:
            state.log(f"  RE-BUY eligible: {opp['ticker']} "
                      f"(sold {(now - sold_info['ts'])/60:.0f}min ago, edge {opp['edge']*100:+.1f}%)")

        # ── Risk gate pre-trade check ──
        # Use entry-cost-based exposure (what we paid) not mark-to-market.
        # Bankroll = max(live balance, cash + entry costs) to avoid the
        # double-count bug where losing positions shrink portfolio_value
        # below entry cost, making exposure/bankroll > 100% even with cash.
        exposure = sum(p["exposure"] for p in state.positions.values())
        cash_available = getattr(fetch_balance, '_last_cash', state.balance - exposure)
        effective_bankroll = max(state.balance, exposure + max(0, cash_available))
        city_key = opp.get("city_key", "")
        city_exp = state.city_daily_exposure.get(city_key, 0)
        passed, reasons = state.risk_gate.check_trade(
            side="no",
            edge_pct=opp["edge"] * 100,
            cost=opp["entry"],
            bankroll=effective_bankroll,
            city_exposure=city_exp,
            total_exposure=exposure,
            open_positions=len(state.positions),
        )
        if not passed:
            state.log(f"  RISK GATE blocked {opp['ticker']}: {reasons[0]}")
            continue

        # ── Kelly sizing (correct binary prediction market formula) ──
        ct, kelly_pct = kelly_size(
            edge=opp["edge"],
            entry_price=opp["entry"],
            balance=state.balance,
            city_key=opp.get("city_key", "nyc"),
            risk_multiplier=state.risk_gate.kelly_multiplier,
            max_fraction=RISK_LIMITS.get("max_single_bracket", 0.20),
            model_prob=opp.get("model_prob"),
            market_mid=opp.get("market_mid"),
            market_volume=opp.get("volume", 0),
        )
        if ct == 0:
            continue

        remaining = budget - spent
        cost = opp["entry"] * ct
        if cost > remaining:
            ct = max(1, int(remaining / opp["entry"]))
            cost = opp["entry"] * ct

        # ── Order type: high-conviction → actual ask, else limit with discount ──
        price_cents = opp["no_ask_cents"]
        order_tag = ""
        if opp.get("high_conviction"):
            order_tag = " [MARKET-FILL]"

        await asyncio.sleep(RATE["kalshi_delay"])
        result = await place_order(client, api_key, api_secret,
            ticker=opp["ticker"], side="no", count=ct, price_cents=price_cents)

        if result.get("error"):
            d = result.get("detail","")[:40]
            if "closed" not in d.lower() and "not_found" not in d.lower():
                state.log(f"  Buy fail {opp['ticker']}: {d}")
        else:
            spent += cost; state.daily_buys += 1
            state.positions[opp["ticker"]] = {"side":"no","qty":ct,"entry":opp["entry"],"exposure":cost,"entry_ts":_time.time()}
            state.resting_tickers.add(opp["ticker"])
            state.entry_edges[opp["ticker"]] = opp["edge"]
            state.entry_probs[opp["ticker"]] = opp["model_prob"]

            # Track resting order info for stale re-evaluation
            state.resting_order_info[opp["ticker"]] = {
                "ts": _time.time(), "last_reeval": 0,
                "edge": opp["edge"], "entry": opp["entry"],
            }

            # Track per-city exposure and bracket dedup
            opp_info = parse_ticker_info(opp["ticker"])
            if opp_info:
                state.city_daily_exposure[opp_info["city_key"]] += cost
                bracket_key = f"{opp_info['city_key']}_{opp_info['date']}_{opp_info['type']}_{opp_info['low']}_{opp_info['high']}"
                state.bought_brackets.add(bracket_key)

            # Structured trade log + calibration
            state.log_trade("buy", opp["ticker"], "no", ct, opp["entry"],
                            opp["edge"], opp["model_prob"], opp["market_mid"],
                            city=opp.get("city", ""),
                            extra={"kelly_pct": kelly_pct,
                                   "high_conviction": opp.get("high_conviction", False)})
            state.log_calibration(opp["ticker"], opp["model_prob"], "no")

            state.log(f"BUY NO {ct}x {opp['ticker']} @${opp['entry']:.2f} "
                      f"edge:{opp['edge']*100:+.1f}% kelly:{kelly_pct*100:.0f}%{order_tag}")

    return spent


# ── Main Loop ─────────────────────────────────────────────────────────────────

async def run(budget, safe_mode=False, live=True):
    api_key, api_secret = get_credentials()
    state = EngineState(budget, safe_mode)
    today = datetime.date.today()
    targets = {today + datetime.timedelta(days=i) for i in range(3)}

    state._api_key = api_key
    state._api_secret = api_secret
    state.log(f"ENGINE START — {'SAFE' if safe_mode else 'STANDARD'} | ${budget} budget | live={live}")

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        state.balance = await fetch_balance(client, api_key, api_secret)
        state.positions = await fetch_positions(client, api_key, api_secret)
        state.resting_tickers, _ = await fetch_resting_orders(client, api_key, api_secret)

        # Reconcile state from live positions on startup
        state.reconcile_positions_on_startup(state.positions)
        state.log(f"Reconciled: {len(state.bought_brackets)} brackets, "
                  f"{len(state.city_daily_exposure)} cities from {len(state.positions)} positions")

        # Initialize risk gate with current equity
        state.risk_gate.update_equity(state.balance)

        if budget <= 0:
            budget = state.balance
            state.budget = budget
            state.log(f"Budget: using full balance ${budget:.2f}")

        state.log(f"Balance: ${state.balance:.2f} | Budget: ${budget:.2f} | "
                  f"Positions: {len(state.positions)} | "
                  f"Risk: {state.risk_gate.kelly_multiplier:.0%} Kelly mult")

        cycle = 0
        while True:
            now = datetime.datetime.now(ET)
            hour = now.hour
            cycle += 1

            # ── Determine current phase ──
            if hour >= 23 and now.day == today.day:
                phase = "LATE_NIGHT"
            elif hour < 3:
                phase = "OVERNIGHT"
            elif hour < 5:
                phase = "PRE_MARKET"
            elif hour < 17:
                phase = "ACTIVE"
            elif hour < 23:
                phase = "EVENING"
            else:
                state.log("Day complete. Positions resolve overnight.")
                break

            # ── Drawdown circuit breaker ──
            if state.risk_gate.heat_level >= 3:
                state.log(f"DRAWDOWN HALT — {state.risk_gate.drawdown_pct:.1f}% drawdown. "
                          f"Trading suspended. Monitoring only.")
                if live and state.positions:
                    freed = await eval_and_sell(client, api_key, api_secret, state)
                    if freed > 0:
                        state.balance = await fetch_balance(client, api_key, api_secret)
                await asyncio.sleep(RATE["cycle_sleep_active"])
                continue

            # Update target dates at midnight
            new_today = datetime.date.today()
            if new_today != today:
                today = new_today
                targets = {today + datetime.timedelta(days=i) for i in range(3)}
                state.daily_buys = 0
                state.daily_sells = 0
                state.daily_pnl = 0.0
                state.fresh_data_detected = False
                state.first_trade_placed = False
                state.dislocation_trades = 0
                state.nws_change_count = 0
                state.station_divergences = {}
                state.stop_loss_sells = 0
                state.price_snapshots = {}
                state.cached_prices = {}
                state.sold_tickers = {}
                state.entry_edges = {}
                state.entry_probs = {}
                state.sell_warnings = {}
                state.resting_order_info = {}
                state._resolved_sweep_done = False
                # Update trade log files for new day
                today_str = now.strftime('%Y%m%d')
                state.trade_log_file = TRADE_LOG_DIR / f"trades_{today_str}.jsonl"
                state.calibration_file = TRADE_LOG_DIR / f"calibration_{today_str}.jsonl"
                state.log(f"NEW DAY: {today} — targets updated, counters reset")

            signal, _ = get_timing_signal()
            scalp_tag = f" | {state.dislocation_trades}D {state.nws_change_count}NWS" if RATE["scalp_mode"] else ""
            sl_tag = f" {state.stop_loss_sells}SL" if state.stop_loss_sells > 0 else ""
            pnl_tag = f" P&L:${state.daily_pnl:+.2f}"
            heat_tag = f" HEAT:{state.risk_gate.heat_level}" if state.risk_gate.heat_level > 0 else ""
            state.log(f"--- Cycle {cycle} ({now.strftime('%H:%M')}) | {phase} | {signal} | "
                      f"${state.balance:.2f} | {len(state.positions)} pos | "
                      f"{state.daily_buys}B {state.daily_sells}S{pnl_tag}{heat_tag}{sl_tag}{scalp_tag} ---")

            # ── Re-evaluate stale resting orders (every cycle) ──
            if live and state.resting_order_info:
                cancelled = await reeval_stale_resting_orders(
                    client, api_key, api_secret, state)
                if cancelled > 0:
                    state.log(f"  Cancelled {cancelled} stale resting order(s)")

            # ── OVERNIGHT (10 PM - 3 AM) ──
            if phase in ("OVERNIGHT", "LATE_NIGHT"):
                # Clear NWS cache for fresh data
                for f in _glob.glob(str(CACHE_DIR / "nws_forecast_*")):
                    try: os.remove(f)
                    except Exception: pass

                if live and state.positions:
                    if HAS_ENSEMBLE:
                        await fetch_station_obs(client, state)
                    freed = await eval_and_sell(client, api_key, api_secret, state)
                    if freed > 0:
                        state.balance = await fetch_balance(client, api_key, api_secret)
                        state.log(f"Overnight sell: recovered ${freed:.2f}")

                state.log("Overnight — checking NWS for fresh forecasts...")
                changes = await check_for_fresh_nws(client, state)
                state.last_nws_poll = _time.time()
                if changes:
                    state.fresh_data_detected = True
                    state.nws_change_count += len(changes)
                    state.log(f"*** FRESH NWS DATA: {len(changes)} change(s) ***")

                OVERNIGHT_DEPLOY_PCT = 0.70

                state.balance = await fetch_balance(client, api_key, api_secret)
                state.risk_gate.update_equity(state.balance)
                if live and state.balance > 1.0:
                    do_scan = (
                        cycle == 1 or
                        _time.time() - state.last_full_scan > RATE["full_scan_interval"] or
                        state.fresh_data_detected
                    )
                    if do_scan:
                        state.last_full_scan = _time.time()
                        state.scan_count += 1
                        opps = await scan_opportunities(client, state, targets)
                        overnight_opps = [o for o in opps if o["edge"] > 0.15]
                        if overnight_opps:
                            state.log(f"Overnight scan: {len(overnight_opps)} high-edge opportunities (>15%)")
                            exposure = sum(p["exposure"] for p in state.positions.values())
                            overnight_budget = state.balance * OVERNIGHT_DEPLOY_PCT
                            avail = max(0, overnight_budget - exposure)
                            reserved = state.balance - overnight_budget
                            state.log(f"  Overnight budget: ${overnight_budget:.2f} (70%) | "
                                      f"Reserved: ${reserved:.2f} (30%)")
                            if avail > 0.10 or state.can_recycle():
                                spent = await execute_buys(client, api_key, api_secret, state, overnight_opps, avail)
                                state.balance = await fetch_balance(client, api_key, api_secret)
                                if spent > 0:
                                    state.first_trade_placed = True
                                    state.log(f"OVERNIGHT BUY: ${spent:.2f} deployed")
                            else:
                                state.log(f"  Overnight budget exhausted")
                        elif opps:
                            state.log(f"Overnight: {len(opps)} opps found but none >15% edge")

                await asyncio.sleep(RATE["overnight_poll_interval"])
                continue

            # ── PRE-MARKET (3-5 AM) ──
            if phase == "PRE_MARKET":
                poll_interval = RATE["nws_poll_interval_hot"] if RATE["scalp_mode"] else 300
                state.log(f"Pre-market — NWS forecast window, polling every {poll_interval}s...")
                changes = await check_for_fresh_nws(client, state)
                state.last_nws_poll = _time.time()
                if changes:
                    state.fresh_data_detected = True
                    state.nws_change_count += len(changes)
                    state.log(f"*** FRESH FORECAST: {len(changes)} change(s) — scanning NOW ***")

                    if RATE["scalp_mode"]:
                        changed_cks = list(set(c["city_key"] for c in changes))
                        dislocations = await detect_dislocations(
                            client, api_key, api_secret, state,
                            changed_cities=changed_cks)
                        if dislocations and live:
                            avail = state.available_budget(budget)
                            if avail > 0.10 or state.can_recycle():
                                spent = await execute_buys(client, api_key, api_secret, state, dislocations, avail)
                                state.balance = await fetch_balance(client, api_key, api_secret)
                                if spent > 0:
                                    state.dislocation_trades += len(dislocations)
                                    state.first_trade_placed = True
                                    state.log(f"PRE-MARKET DISLOCATION: ${spent:.2f} deployed")
                        elif dislocations and not live:
                            for d in dislocations[:5]:
                                state.log(f"  [DRY-DISL] {d['ticker']} @${d['entry']:.2f} "
                                          f"edge:{d['edge']*100:+.1f}%")

                    if not state.first_trade_placed:
                        state.last_full_scan = _time.time()
                        state.scan_count += 1
                        opps = await scan_opportunities(client, state, targets)
                        state.log(f"Pre-market scan: {len(opps)} opportunities")

                        if opps and live:
                            avail = state.available_budget(budget)
                            if avail > 0.10 or state.can_recycle():
                                spent = await execute_buys(client, api_key, api_secret, state, opps, avail)
                                state.balance = await fetch_balance(client, api_key, api_secret)
                                if spent > 0:
                                    state.first_trade_placed = True
                                    state.log(f"FIRST TRADES: ${spent:.2f} deployed on fresh data")
                        elif opps and not live:
                            for o in opps[:5]:
                                state.log(f"  [DRY] {o['ticker']} @${o['entry']:.2f} edge:{o['edge']*100:+.1f}%")

                await asyncio.sleep(poll_interval)
                continue

            # ── 6:30 AM: Sell resolved positions (now consolidated into eval_and_sell) ──
            if phase == "ACTIVE" and hour == 6 and now.minute <= 35 and live and not state._resolved_sweep_done:
                state._resolved_sweep_done = True
                state.log("6:30 AM SWEEP — selling resolved positions to free capital for GFS 06Z")
                freed = await eval_and_sell(client, api_key, api_secret, state, sell_resolved=True)
                if freed > 0:
                    state.balance = await fetch_balance(client, api_key, api_secret)
                    state.log(f"6:30 AM SWEEP: freed ${freed:.2f} for GFS 06Z trading")
                else:
                    state.log(f"6:30 AM sweep: no resolved positions to sell")

            # ── ACTIVE (5 AM - 5 PM) ──
            if phase == "ACTIVE":
                now_ts = _time.time()

                # Recycle won positions: sell at bid to free cash + city exposure
                if state.cached_prices and live:
                    won_proceeds = await recycle_won_positions(
                        client, api_key, api_secret, state)
                    if won_proceeds > 0:
                        state.balance = await fetch_balance(client, api_key, api_secret)
                        state.log(f"  Recycled won positions: ${won_proceeds:.2f} freed")

                # Layer 3: Station obs with divergence detection
                if HAS_ENSEMBLE and now_ts - state.last_station_poll > RATE["station_interval"]:
                    divergences = await fetch_station_obs(client, state)
                    state.last_station_poll = now_ts

                    if divergences and RATE["scalp_mode"]:
                        state.log(f"  Layer 3: {len(divergences)} station divergence(s)")
                        dislocations = await detect_dislocations(
                            client, api_key, api_secret, state,
                            changed_cities=[d["city_key"] for d in divergences])
                        if dislocations and live:
                            avail = state.available_budget(budget)
                            if avail > 0.10 or state.can_recycle():
                                spent = await execute_buys(client, api_key, api_secret, state, dislocations, avail)
                                if spent > 0:
                                    state.balance = await fetch_balance(client, api_key, api_secret)
                                    state.dislocation_trades += len(dislocations)
                                    state.first_trade_placed = True
                                    state.log(f"  DISLOCATION TRADE: ${spent:.2f} on station divergence")
                        elif dislocations and not live:
                            for d in dislocations[:3]:
                                state.log(f"  [DRY-DISL] {d['ticker']} @${d['entry']:.2f} "
                                          f"edge:{d['edge']*100:+.1f}%")

                # Layer 1: NWS forecast polling
                nws_interval = (RATE["nws_poll_interval_hot"]
                                if hour in RATE["nws_forecast_hours"]
                                else RATE["nws_poll_interval_normal"])
                if now_ts - state.last_nws_poll > nws_interval:
                    changes = await check_for_fresh_nws(client, state)
                    state.last_nws_poll = _time.time()

                    if changes:
                        state.fresh_data_detected = True
                        state.nws_change_count += len(changes)
                        state.log(f"  Layer 1: {len(changes)} NWS forecast change(s) — scanning NOW")

                        if RATE["scalp_mode"]:
                            changed_cks = list(set(c["city_key"] for c in changes))
                            dislocations = await detect_dislocations(
                                client, api_key, api_secret, state,
                                changed_cities=changed_cks)
                            if dislocations and live:
                                avail = state.available_budget(budget)
                                if avail > 0.10 or state.can_recycle():
                                    spent = await execute_buys(client, api_key, api_secret, state, dislocations, avail)
                                    if spent > 0:
                                        state.balance = await fetch_balance(client, api_key, api_secret)
                                        state.dislocation_trades += len(dislocations)
                                        state.first_trade_placed = True
                                        state.log(f"  DISLOCATION TRADE: ${spent:.2f} on NWS change")
                            elif dislocations and not live:
                                for d in dislocations[:3]:
                                    state.log(f"  [DRY-DISL] {d['ticker']} @${d['entry']:.2f} "
                                              f"edge:{d['edge']*100:+.1f}%")
                        else:
                            # Default mode: immediate full scan on NWS change
                            state.last_full_scan = _time.time()
                            state.scan_count += 1
                            for f in _glob.glob(str(CACHE_DIR / "nws_forecast_*")):
                                try: os.remove(f)
                                except Exception: pass
                            opps = await scan_opportunities(client, state, targets)
                            if opps:
                                state.log(f"  NWS-triggered scan: {len(opps)} opportunities")
                                if live:
                                    avail = state.available_budget(budget)
                                    if avail > 0.10 or state.can_recycle():
                                        spent = await execute_buys(client, api_key, api_secret, state, opps, avail)
                                        state.balance = await fetch_balance(client, api_key, api_secret)
                                        if spent > 0:
                                            state.first_trade_placed = True
                                            state.log(f"  NWS-TRIGGERED BUY: ${spent:.2f} deployed")
                                else:
                                    for o in opps[:3]:
                                        state.log(f"  [DRY-NWS] {o['ticker']} @${o['entry']:.2f} "
                                                  f"edge:{o['edge']*100:+.1f}%")

                # Layer 2: Ensemble (at model run hours)
                if HAS_ENSEMBLE:
                    await fetch_ensemble_if_due(client, state)

                # Eval + sell (every cycle)
                if live:
                    freed = await eval_and_sell(client, api_key, api_secret, state)
                    if freed > 0:
                        state.balance = await fetch_balance(client, api_key, api_secret)
                        state.log(f"Recovered ${freed:.2f}")

                # Full scan + buy (periodic)
                do_scan = (
                    _time.time() - state.last_full_scan > RATE["full_scan_interval"] or
                    (state.fresh_data_detected and not state.first_trade_placed) or
                    (hour in RATE["gfs_available_hours"] and
                     _time.time() - state.last_full_scan > 300)
                )

                if do_scan:
                    state.last_full_scan = _time.time()
                    state.scan_count += 1

                    # Force fresh NWS data at forecast hours
                    if hour in RATE["nws_forecast_hours"] or hour in RATE["gfs_available_hours"]:
                        for f in _glob.glob(str(CACHE_DIR / "nws_forecast_*")):
                            try: os.remove(f)
                            except Exception: pass
                        state.log("Cleared NWS cache — fetching fresh forecasts")

                    opps = await scan_opportunities(client, state, targets)
                    state.log(f"Scan: {len(opps)} opportunities")

                    if opps and live:
                        avail = state.available_budget(budget)
                        if avail > 0.10 or state.can_recycle():
                            spent = await execute_buys(client, api_key, api_secret, state, opps, avail)
                            state.balance = await fetch_balance(client, api_key, api_secret)
                            if spent > 0:
                                state.first_trade_placed = True
                    elif opps and not live:
                        for o in opps[:3]:
                            state.log(f"  [DRY] {o['ticker']} @${o['entry']:.2f} edge:{o['edge']*100:+.1f}%")

                # Update risk gate equity tracking
                state.risk_gate.update_equity(state.balance)

                await asyncio.sleep(RATE["cycle_sleep_active"])
                continue

            # ── EVENING (5 PM - 11 PM): Monitor + buy on fresh data ──
            if phase == "EVENING":
                if HAS_ENSEMBLE:
                    await fetch_station_obs(client, state)

                if live:
                    freed = await eval_and_sell(client, api_key, api_secret, state)
                    if freed > 0:
                        state.balance = await fetch_balance(client, api_key, api_secret)
                        state.log(f"Recovered ${freed:.2f}")

                    # Recycle won positions in evening too
                    if state.cached_prices:
                        won_proceeds = await recycle_won_positions(
                            client, api_key, api_secret, state)
                        if won_proceeds > 0:
                            state.balance = await fetch_balance(client, api_key, api_secret)
                            state.log(f"  Recycled won positions: ${won_proceeds:.2f} freed")

                # Evening scan: first cycle + periodic + on NWS changes
                now_ts = _time.time()
                do_evening_scan = (
                    cycle == 1 or
                    now_ts - state.last_full_scan > RATE["full_scan_interval"]
                )

                # Evening NWS polling — 18Z/evening forecasts arrive ~6:45 PM
                nws_interval = (RATE["nws_poll_interval_hot"]
                                if hour in RATE["nws_forecast_hours"]
                                else RATE["nws_poll_interval_normal"])
                if now_ts - state.last_nws_poll > nws_interval:
                    changes = await check_for_fresh_nws(client, state)
                    state.last_nws_poll = _time.time()

                    if changes:
                        state.fresh_data_detected = True
                        state.nws_change_count += len(changes)
                        state.log(f"  EVENING FRESH DATA: {len(changes)} NWS change(s) — scanning NOW")
                        do_evening_scan = True

                if do_evening_scan:
                    for f in _glob.glob(str(CACHE_DIR / "nws_forecast_*")):
                        try: os.remove(f)
                        except Exception: pass
                    state.last_full_scan = _time.time()
                    state.scan_count += 1
                    opps = await scan_opportunities(client, state, targets)
                    if opps:
                        state.log(f"  Evening scan: {len(opps)} opportunities")
                        if live:
                            avail = state.available_budget(budget)
                            if avail > 0.10 or state.can_recycle():
                                spent = await execute_buys(client, api_key, api_secret, state, opps, avail)
                                state.balance = await fetch_balance(client, api_key, api_secret)
                                if spent > 0:
                                    state.first_trade_placed = True
                                    state.log(f"  EVENING BUY: ${spent:.2f} deployed")
                        else:
                            for o in opps[:3]:
                                state.log(f"  [DRY-EVE] {o['ticker']} @${o['entry']:.2f} "
                                          f"edge:{o['edge']*100:+.1f}%")
                    elif cycle == 1:
                        state.log("Evening scan: no opportunities found")

                state.risk_gate.update_equity(state.balance)
                await asyncio.sleep(RATE["cycle_sleep_active"])
                continue

    state.log(f"\nDAY SUMMARY: {state.daily_buys} buys, {state.daily_sells} sells | "
              f"P&L: ${state.daily_pnl:+.2f} | "
              f"${state.balance:.2f} balance, {len(state.positions)} positions held")
    if RATE["scalp_mode"]:
        state.log(f"SCALP STATS: {state.dislocation_trades} dislocation trades, "
                  f"{state.nws_change_count} NWS changes detected, "
                  f"{len(state.station_divergences)} station divergences")
    state.risk_gate.print_status()
    state.log(f"Log: {state.log_file}")
    state.log(f"Trades: {state.trade_log_file}")


def main():
    parser = argparse.ArgumentParser(description="Quant Trading Engine")
    parser.add_argument("--budget", type=float, default=0,
                        help="Max $ budget (0 = use full account balance)")
    parser.add_argument("--safe", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--scalp", action="store_true",
                        help="Enable scalp mode: faster polling (10s cycles, 30s NWS hot), "
                             "dislocation detection, and event-driven trading on all 20 cities")
    args = parser.parse_args()

    if args.scalp:
        RATE.update(RATE_SCALP)

    mode = "SCALP" if args.scalp else ("SAFE" if args.safe else "STANDARD")
    print(f"{'='*60}")
    print(f"  QUANT ENGINE v5 — {mode}")
    print(f"  Budget: ${args.budget} | Live: {args.live}")
    print(f"  Rates: Kalshi {RATE['kalshi_delay']*1000:.0f}ms, NWS {RATE['nws_delay']*1000:.0f}ms")
    print(f"  Scan: every {RATE['full_scan_interval']//60}min | Cycle: every {RATE['cycle_sleep_active']}s")
    print(f"  Max NO price: ${MAX_NO_PRICE:.2f} | High-conviction: >{HIGH_CONVICTION_EDGE*100:.0f}% edge")
    print(f"  Stale order re-eval: {RESTING_STALE_SECONDS//60}min timeout, {RESTING_REEVAL_INTERVAL}s interval")
    if args.scalp:
        print(f"  Scalp: NWS hot={RATE['nws_poll_interval_hot']}s, "
              f"station={RATE['station_interval']}s, "
              f"dislocation threshold={RATE['dislocation_threshold']*100:.0f}c")
    print(f"  Ensemble: hours {sorted(RATE['ensemble_hours'])}")
    print(f"  Risk gate: drawdown halt at 20%, daily loss limit $50")
    print(f"  Ctrl+C to stop")
    print(f"{'='*60}")

    try:
        asyncio.run(run(args.budget, args.safe, args.live))
    except KeyboardInterrupt:
        print("\n  Stopped.")

if __name__ == "__main__":
    main()
