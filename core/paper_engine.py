#!/usr/bin/env python3
"""
Paper Trading Engine — makes every +EV theoretical trade and tracks results.

Scans ALL weather markets (highs, lows, rain) with NO hour restrictions.
Simulates realistic fills using ask prices + liquidity checks.
Logs hourly snapshots of all positions with current market prices.

Usage:
    python core/paper_engine.py                   # Run paper trader
    python core/paper_engine.py --budget 1000     # Custom starting balance
    python core/paper_engine.py --min-edge 0.03   # Lower edge threshold
"""

import argparse
import asyncio
import datetime
import json
import os
import sys
import time as _time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import httpx

from common import (
    KALSHI_API, WEATHER_CITIES, NWS_RMSE, REQUEST_TIMEOUT,
    fetch_kalshi, parse_prices, compute_bracket_probability,
    get_nws_forecast, parse_daily_highs, parse_daily_lows,
    get_hourly_temps, assess_liquidity, norm_cdf,
)
from ensemble_engine import (
    fetch_ensemble_members, fetch_ensemble_lows,
    get_station_observation, STATION_IDS,
)

# ── Configuration ────────────────────────────────────────────────────────────

LOG_DIR = Path(__file__).parent.parent / "engine_logs"
PAPER_LOG_DIR = Path(__file__).parent.parent / "paper_logs"
PAPER_LOG_DIR.mkdir(parents=True, exist_ok=True)

KALSHI_DELAY = 0.25
NWS_DELAY = 0.35
SCAN_INTERVAL = 900       # Full rescan every 15 min
SNAPSHOT_INTERVAL = 3600   # Hourly snapshot
CYCLE_SLEEP = 60           # 60s between cycles

# Paper trading limits — WIDE OPEN for maximum data collection
PAPER_BANKROLL = 10000.0   # Unlimited effectively
MIN_EDGE = 0.01            # 1% minimum — capture everything
MAX_EDGE = 0.55            # 55% cap
FEE_RATE = 0.02            # 2% Kalshi fee
MIN_LIQUIDITY_SCORE = 5    # Very permissive
MAX_CONTRACTS_PER_TRADE = 10
PAPER_BET_SIZE = 5.0       # $5 per trade (flat sizing for uniform data)

# All series to scan — highs, lows, AND rain
ALL_HIGH_SERIES = [
    "KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN",
    "KXHIGHLAX", "KXHIGHTMIN", "KXHIGHPHIL", "KXHIGHTBOS", "KXHIGHTPHX",
    "KXHIGHTATL", "KXHIGHTSEA", "KXHIGHTLV", "KXHIGHTDC", "KXHIGHTDAL",
    "KXHIGHTOKC", "KXHIGHTHOU", "KXHIGHTSATX", "KXHIGHTSFO", "KXHIGHTNOLA",
]
ALL_LOW_SERIES = [
    "KXLOWTNYC", "KXLOWTCHI", "KXLOWTMIA", "KXLOWTAUS", "KXLOWTDEN",
    "KXLOWTLAX", "KXLOWTPHIL",
]
RAIN_SERIES = ["KXRAINNYC", "KXRAINSEA", "KXRAINSFOM"]

# Alt strategy data collection — non-weather Kalshi series
# These use a different model (no NWS) but we track market prices for analysis
ALT_SERIES = [
    # Crypto
    "KXBTCD", "KXETHD", "KXSOLD", "KXXRPD",
    # Commodities
    "KXGOLDD", "KXSILVERD", "KXBRENTD",
    # Treasury
    "KXTNOTED",
    # Forex
    "KXUSDJPY", "KXEURUSD",
    # Equities
    "KXINXU",
    # Gas
    "KXAAAGASM",
]


# ── Paper State ──────────────────────────────────────────────────────────────

class PaperState:
    def __init__(self, bankroll):
        self.bankroll = bankroll
        self.balance = bankroll
        self.positions = {}          # ticker -> {side, qty, entry, cost, edge, model_prob, market_mid, ts, city, label, series}
        self.closed = []             # list of closed position dicts with realized P&L
        self.snapshots = []          # hourly snapshots
        self.trade_count = 0
        self.total_deployed = 0.0
        self.rejected_this_scan = []  # capped at 50, reset each scan

        # NWS + ensemble caches
        self.nws_cache = {}          # city_key -> {date_str -> forecast_temp}
        self.ensemble_cache = {}     # city_key -> {date_str -> [members]}
        self.station_cache = {}      # city_key -> obs dict
        self.nws_timestamps = {}     # city_key -> last fetch timestamp

        # Logging
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        self.log_path = PAPER_LOG_DIR / f"paper_{ts}.log"
        self.trades_path = PAPER_LOG_DIR / f"paper_trades_{ts}.jsonl"
        self.snapshot_path = PAPER_LOG_DIR / f"paper_snapshots_{ts}.jsonl"

    def log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def log_trade(self, trade_dict):
        trade_dict["timestamp"] = datetime.datetime.now().isoformat()
        with open(self.trades_path, "a") as f:
            f.write(json.dumps(trade_dict) + "\n")

    def log_snapshot(self, snapshot):
        with open(self.snapshot_path, "a") as f:
            f.write(json.dumps(snapshot, default=str) + "\n")


# ── NWS + Ensemble Fetching ──────────────────────────────────────────────────

async def fetch_forecasts(state, client):
    """Fetch NWS forecasts and ensemble for all cities."""
    for ck, city in WEATHER_CITIES.items():
        try:
            fc = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
            if not fc:
                continue

            highs = parse_daily_highs(fc)
            lows = parse_daily_lows(fc)

            state.nws_timestamps[ck] = _time.time()
            for h in highs:
                key = f"{ck}_high_{h['date']}"
                state.nws_cache[key] = h["high_f"]
            for l in lows:
                key = f"{ck}_low_{l['date']}"
                state.nws_cache[key] = l["low_f"]

            # Ensemble
            try:
                ens = await fetch_ensemble_members(city["lat"], city["lon"], client, use_cache=True)
                if ens:
                    for date_str, members in ens.items():
                        state.ensemble_cache[f"{ck}_high_{date_str}"] = members
            except Exception:
                pass

            # Ensemble lows
            try:
                ens_low = await fetch_ensemble_lows(city["lat"], city["lon"], client, use_cache=True)
                if ens_low:
                    for date_str, members in ens_low.items():
                        state.ensemble_cache[f"{ck}_low_{date_str}"] = members
            except Exception:
                pass

        except Exception as e:
            state.log(f"  NWS error for {ck}: {e}")
        await asyncio.sleep(NWS_DELAY)


async def fetch_stations(state, client):
    """Fetch station observations for today's markets."""
    for ck, sid in STATION_IDS.items():
        try:
            obs = await get_station_observation(sid, client)
            if obs:
                state.station_cache[ck] = obs
        except Exception:
            pass
        await asyncio.sleep(0.2)


# ── Opportunity Scanner ──────────────────────────────────────────────────────

def parse_ticker_info(ticker):
    """Parse ticker into city_key, date, bracket info."""
    parts = ticker.split("-")
    if len(parts) < 3:
        return None

    series = parts[0]
    try:
        date = datetime.datetime.strptime(parts[1], "%y%b%d").date()
    except (ValueError, IndexError):
        return None

    bp = parts[2]
    city_key = None
    is_low = False
    is_rain = False

    for ck, city in WEATHER_CITIES.items():
        if city.get("high_series") == series:
            city_key = ck
            break
        if city.get("low_series") == series:
            city_key = ck
            is_low = True
            break

    if not city_key:
        # Check rain
        for ck in ["nyc", "sea", "sfo"]:
            rain_series = {"nyc": "KXRAINNYC", "sea": "KXRAINSEA", "sfo": "KXRAINSFOM"}.get(ck)
            if rain_series == series:
                city_key = ck
                is_rain = True
                break

    if not city_key:
        return None

    result = {
        "city_key": city_key,
        "date": date,
        "series": series,
        "is_low": is_low,
        "is_rain": is_rain,
    }

    if bp.startswith("B"):
        try:
            mid = float(bp[1:])
            result["type"] = "bracket"
            result["low"] = mid - 0.5
            result["high"] = mid + 0.5
            result["label"] = f"{int(mid-0.5)}-{int(mid+0.5)}F"
        except ValueError:
            return None
    elif bp.startswith("T"):
        try:
            threshold = float(bp[1:])
            result["threshold"] = threshold
            result["type"] = "threshold"
            result["label"] = f"T{threshold}F"
        except ValueError:
            return None
    else:
        return None

    return result


async def scan_all_opportunities(state, client):
    """Scan ALL weather markets and find every +EV opportunity."""
    opportunities = []
    today = datetime.date.today()
    target_dates = {today, today + datetime.timedelta(days=1), today + datetime.timedelta(days=2)}

    all_series = ALL_HIGH_SERIES + ALL_LOW_SERIES + RAIN_SERIES + ALT_SERIES

    for series in all_series:
        try:
            markets = await fetch_kalshi(series, client, use_cache=True)
        except Exception:
            continue

        if not markets:
            continue

        for m in markets:
            status = m.get("status", "")
            if status not in ("active", "open"):
                continue

            ticker = m.get("ticker", "")
            info = parse_ticker_info(ticker)
            if not info:
                continue
            if info["date"] not in target_dates:
                continue
            if info["date"] < today:
                continue

            # Already holding
            if ticker in state.positions:
                continue

            prices = parse_prices(m)
            mid = prices["mid_price"]
            if mid <= 0.01 or mid >= 0.99:
                continue

            # Liquidity check
            liq = assess_liquidity(m)
            if liq["score"] < MIN_LIQUIDITY_SCORE:
                continue

            ck = info["city_key"]
            days_out = (info["date"] - today).days
            is_low = info.get("is_low", False)
            is_rain = info.get("is_rain", False)

            # Get forecast
            fc_key = f"{ck}_{'low' if is_low else 'high'}_{info['date'].isoformat()}"
            forecast_temp = state.nws_cache.get(fc_key)

            # GFS bias correction for overnight lows
            if forecast_temp is not None and is_low:
                from model import correct_low_forecast
                forecast_temp = correct_low_forecast(forecast_temp, days_out)

            if is_rain:
                # Rain markets: use NWS precipitation probability
                # For now, skip rain (need precip-specific logic)
                continue

            if forecast_temp is None:
                continue

            # Compute probability
            sigma_hz = {0: 0.8, 1: 1.0, 2: 1.4}.get(days_out, 1.8)
            low_adj = 0.8 if is_low else 1.0
            sigma = 2.0 * sigma_hz * low_adj  # Tune base sigma from calibration

            ensemble_key = f"{ck}_{'low' if is_low else 'high'}_{info['date'].isoformat()}"
            members = state.ensemble_cache.get(ensemble_key)
            station = state.station_cache.get(ck) if days_out == 0 else None

            if info["type"] == "bracket":
                prob = compute_bracket_probability(
                    info["low"], info["high"], "bracket",
                    ensemble_members=members, nws_forecast=forecast_temp,
                    nws_sigma=sigma, station_obs=station,
                    is_high=not is_low, days_out=days_out,
                )
            elif info["type"] == "threshold":
                # Determine direction from title
                title = m.get("title", "") or ""
                rules = m.get("rules_primary", "") or ""
                full = title + rules
                if any(k in full.lower() for k in ["above", "or more", "higher", "greater", ">"]):
                    prob = compute_bracket_probability(
                        info["threshold"], 999, "above",
                        ensemble_members=members, nws_forecast=forecast_temp,
                        nws_sigma=sigma, station_obs=station,
                        is_high=not is_low, days_out=days_out,
                    )
                elif any(k in full.lower() for k in ["below", "or fewer", "lower", "under", "<"]):
                    prob = compute_bracket_probability(
                        -999, info["threshold"], "below",
                        ensemble_members=members, nws_forecast=forecast_temp,
                        nws_sigma=sigma, station_obs=station,
                        is_high=not is_low, days_out=days_out,
                    )
                else:
                    continue
            else:
                continue

            # NO-only strategy
            no_ask = prices["no_ask"]
            if no_ask <= 0:
                continue

            no_edge = mid - prob - FEE_RATE
            entry = no_ask
            side = "no"
            edge = no_edge
            spread = liq["spread"]

            # Check filters — log rejections
            reject_reason = None
            if no_edge < MIN_EDGE:
                reject_reason = f"below_min_edge:{no_edge*100:.1f}%"
            elif no_edge > MAX_EDGE:
                reject_reason = f"above_max_edge:{no_edge*100:.1f}%"
            elif entry > 0.95:
                reject_reason = f"above_max_entry:{entry:.2f}"
            elif spread > 0.10:
                reject_reason = f"spread_too_wide:{spread*100:.0f}c"

            if reject_reason:
                if len(state.rejected_this_scan) < 50:  # cap at 50 per scan
                    state.rejected_this_scan.append({
                        "action": "REJECTED", "reason": reject_reason,
                        "ticker": ticker, "city": city_name, "label": info.get("label", ""),
                        "entry": round(entry, 4), "edge": round(edge, 4),
                        "model_prob": round(prob, 6), "market_mid": round(mid, 4),
                        "spread": round(spread, 4), "days_out": days_out,
                        "is_low": is_low, "forecast": forecast_temp,
                    })
                continue

            if spread > 0.10:
                continue

            city_name = WEATHER_CITIES.get(ck, {}).get("name", ck)

            # ── Rich data fields for strategy research ──
            import statistics as _stats

            # Bracket geometry
            if info["type"] == "bracket":
                bracket_mid = (info["low"] + info["high"]) / 2
            else:
                bracket_mid = info.get("threshold", 0)
            forecast_distance = abs(forecast_temp - bracket_mid)
            sigma_distance = forecast_distance / sigma if sigma > 0 else 0
            bracket_pos = "above" if forecast_temp > bracket_mid else "below" if forecast_temp < bracket_mid else "at"

            # Ensemble stats
            ens_std = round(_stats.stdev(members), 2) if members and len(members) >= 2 else None
            ens_count = 0
            if members:
                if info["type"] == "bracket":
                    ens_count = sum(1 for em in members if info["low"] <= em <= info["high"])
                elif info["type"] == "threshold":
                    ens_count = sum(1 for em in members if em > bracket_mid)
            ens_total = len(members) if members else 0

            # Station state (day-0 only)
            stn = state.station_cache.get(ck) if days_out == 0 else None
            stn_temp = stn.get("temp_f") if stn else None
            stn_high = stn.get("today_high_f") if stn else None
            stn_peaked = stn.get("high_is_final", False) if stn else None
            stn_dist = abs(stn_temp - bracket_mid) if stn_temp is not None else None

            # Hours to resolution (markets resolve ~11pm ET on their date)
            import zoneinfo
            et = zoneinfo.ZoneInfo("America/New_York")
            resolve_time = datetime.datetime.combine(info["date"], datetime.time(23, 0), tzinfo=et)
            now_et = datetime.datetime.now(et)
            hours_to_resolve = max(0, (resolve_time - now_et).total_seconds() / 3600)

            # NWS forecast freshness
            fc_ts = state.nws_timestamps.get(ck, 0)
            nws_age_min = round((_time.time() - fc_ts) / 60) if fc_ts > 0 else None

            is_threshold = info["type"] == "threshold"

            opp = {
                "ticker": ticker, "series": series,
                "city": city_name, "city_key": ck,
                "label": info.get("label", ticker),
                "date": info["date"].isoformat(),
                "days_out": days_out,
                "side": side,
                "entry": round(entry, 4),
                "edge": round(edge, 4),
                "model_prob": round(prob, 6),
                "market_mid": round(mid, 4),
                "no_ask": round(no_ask, 4),
                "yes_ask": round(prices["yes_ask"], 4),
                "spread": round(spread, 4),
                "volume": prices["volume"],
                "liq_score": liq["score"],
                "is_low": is_low,
                "is_threshold": is_threshold,
                "forecast": forecast_temp,
                # Bracket geometry
                "forecast_distance_f": round(forecast_distance, 1),
                "sigma_distance": round(sigma_distance, 2),
                "sigma": round(sigma, 2),
                "bracket_position": bracket_pos,
                # Ensemble
                "ensemble_std": ens_std,
                "ensemble_count": ens_count,
                "ensemble_total": ens_total,
                # Station (day-0)
                "station_temp": stn_temp,
                "station_high": stn_high,
                "station_peaked": stn_peaked,
                "station_dist": stn_dist,
                # Market
                "hours_to_resolve": round(hours_to_resolve, 1),
                # Forecast freshness
                "nws_age_min": nws_age_min,
            }
            opportunities.append(opp)

        await asyncio.sleep(KALSHI_DELAY)

    opportunities.sort(key=lambda o: -o["edge"])
    return opportunities


# ── Paper Trade Execution ────────────────────────────────────────────────────

def execute_paper_trades(state, opportunities):
    """Paper-fill every +EV opportunity with realistic execution."""
    filled = 0

    for opp in opportunities:
        ticker = opp["ticker"]
        if ticker in state.positions:
            continue

        # Realistic fill simulation:
        # - Use ASK price (worst case for buyer)
        # - Assume fill at ask + 1 cent (slippage on thin books)
        entry = opp["entry"]
        if opp["liq_score"] < 30:
            entry += 0.01  # 1 cent slippage on thin markets

        # Fixed position size for data collection — unlimited paper money
        qty = max(1, int(PAPER_BET_SIZE / entry))
        cost = entry * qty

        state.balance -= cost  # can go negative, that's fine for paper
        state.total_deployed += cost
        state.trade_count += 1

        state.positions[ticker] = {
            "side": opp["side"],
            "qty": qty,
            "entry": round(entry, 4),
            "cost": round(cost, 4),
            "edge": opp["edge"],
            "model_prob": opp["model_prob"],
            "market_mid_at_entry": opp["market_mid"],
            "forecast_at_entry": opp["forecast"],
            "city": opp["city"],
            "city_key": opp["city_key"],
            "label": opp["label"],
            "series": opp["series"],
            "date": opp["date"],
            "days_out": opp["days_out"],
            "is_low": opp["is_low"],
            "bought_at": datetime.datetime.now().isoformat(),
            "liq_score": opp["liq_score"],
            "spread_at_entry": opp["spread"],
        }

        state.log(f"  PAPER BUY {opp['side'].upper()} {qty}x {ticker} @${entry:.2f} "
                  f"edge:{opp['edge']*100:+.1f}% model:{opp['model_prob']*100:.0f}% "
                  f"mkt:{opp['market_mid']*100:.0f}% liq:{opp['liq_score']:.0f} "
                  f"fc:{opp['forecast']}F | {opp['city']} {opp['label']}")

        state.log_trade({
            "action": "BUY",
            "ticker": ticker,
            **opp,
            "fill_price": entry,
            "fill_qty": qty,
            "fill_cost": round(cost, 4),
        })

        filled += 1

    return filled


# ── Position Monitoring & Resolution ─────────────────────────────────────────

async def update_positions(state, client):
    """Check current market prices for all positions, detect resolutions."""
    resolved = []

    # Batch fetch by series
    series_set = set(p["series"] for p in state.positions.values())
    market_prices = {}

    for series in series_set:
        try:
            markets = await fetch_kalshi(series, client, use_cache=False)
            for m in markets:
                p = parse_prices(m)
                market_prices[m["ticker"]] = {
                    "mid": p["mid_price"],
                    "yes_bid": p["yes_bid"],
                    "no_bid": p["no_bid"],
                    "status": m.get("status", ""),
                    "result": m.get("result", ""),
                }
        except Exception:
            pass
        await asyncio.sleep(KALSHI_DELAY)

    for ticker, pos in list(state.positions.items()):
        mp = market_prices.get(ticker)
        if not mp:
            continue

        # Update current value
        if pos["side"] == "no":
            current_value = mp["no_bid"] if mp["no_bid"] > 0 else (1 - mp["mid"])
        else:
            current_value = mp["yes_bid"] if mp["yes_bid"] > 0 else mp["mid"]

        prev_mid = pos.get("current_mid", pos.get("market_mid_at_entry", 0))
        pos["current_mid"] = mp["mid"]
        pos["current_value"] = round(current_value, 4)
        pos["unrealized_pnl"] = round((current_value - pos["entry"]) * pos["qty"], 4)
        pos["last_updated"] = datetime.datetime.now().isoformat()
        pos["yes_bid"] = mp["yes_bid"]
        pos["no_bid"] = mp["no_bid"]

        # Enriched price update
        bought_at = pos.get("bought_at", "")
        hours_held = 0
        if bought_at:
            try:
                bt = datetime.datetime.fromisoformat(bought_at)
                hours_held = (_time.time() - bt.timestamp()) / 3600
            except: pass

        state.log_trade({
            "action": "PRICE_UPDATE",
            "ticker": ticker,
            "current_mid": mp["mid"],
            "current_value": round(current_value, 4),
            "unrealized_pnl": pos["unrealized_pnl"],
            "entry": pos["entry"],
            "side": pos["side"],
            "qty": pos["qty"],
            "edge": pos["edge"],
            "city": pos["city"],
            "label": pos["label"],
            "mid_move": round(mp["mid"] - prev_mid, 4) if prev_mid > 0 else 0,
            "hours_held": round(hours_held, 1),
        })

        # Check if resolved (official or quasi-resolved at 98%+)
        result = mp.get("result", "")
        status = mp.get("status", "")

        # Quasi-resolve: if mid >= 0.98 or <= 0.02, treat as resolved
        if not result and mp["mid"] >= 0.98:
            result = "yes"
        elif not result and mp["mid"] <= 0.02:
            result = "no"

        if result in ("yes", "no") or status in ("settled", "finalized"):
            # Market resolved
            if pos["side"] == "no":
                payout = 1.0 if result == "no" else 0.0
            else:
                payout = 1.0 if result == "yes" else 0.0

            realized = round((payout - pos["entry"]) * pos["qty"], 4)
            state.balance += payout * pos["qty"]

            closed = {
                **pos,
                "exit_value": payout,
                "realized_pnl": realized,
                "result": result,
                "resolved_at": datetime.datetime.now().isoformat(),
                "won": (pos["side"] == result),
            }
            state.closed.append(closed)
            resolved.append(ticker)

            state.log(f"  RESOLVED {ticker}: {result.upper()} | "
                     f"{'WIN' if closed['won'] else 'LOSS'} | "
                     f"P&L: ${realized:+.2f} | "
                     f"edge was {pos['edge']*100:+.1f}% | {pos['city']} {pos['label']}")

            # Enriched resolution log — includes all entry data
            hours_held = 0
            if pos.get("bought_at"):
                try:
                    bt = datetime.datetime.fromisoformat(pos["bought_at"])
                    hours_held = (_time.time() - bt.timestamp()) / 3600
                except: pass

            state.log_trade({
                "action": "RESOLVED",
                "ticker": ticker,
                "result": result,
                "won": closed["won"],
                "payout": payout,
                "realized_pnl": realized,
                "net_after_fees": round(realized - pos["entry"] * pos["qty"] * FEE_RATE, 4),
                "hours_held": round(hours_held, 1),
                "final_mid": mp["mid"],
                # Replay entry data
                "entry": pos["entry"],
                "edge": pos["edge"],
                "model_prob": pos.get("model_prob", 0),
                "market_mid_at_entry": pos.get("market_mid_at_entry", 0),
                "city": pos["city"],
                "label": pos["label"],
                "days_out": pos.get("days_out", 0),
                "is_low": pos.get("is_low", False),
                "forecast_at_entry": pos.get("forecast_at_entry", 0),
                "forecast_distance_f": pos.get("forecast_distance_f", 0),
                "sigma_distance": pos.get("sigma_distance", 0),
                "ensemble_std": pos.get("ensemble_std"),
                "ensemble_count": pos.get("ensemble_count", 0),
                "spread_at_entry": pos.get("spread_at_entry", 0),
                "station_temp_at_entry": pos.get("station_temp", None),
            })

    for t in resolved:
        del state.positions[t]

    return len(resolved)


def take_snapshot(state):
    """Record hourly snapshot of all positions."""
    now = datetime.datetime.now()
    wins = sum(1 for c in state.closed if c.get("won"))
    losses = sum(1 for c in state.closed if not c.get("won"))
    realized = sum(c["realized_pnl"] for c in state.closed)
    unrealized = sum(p.get("unrealized_pnl", 0) for p in state.positions.values())

    snapshot = {
        "timestamp": now.isoformat(),
        "balance": round(state.balance, 2),
        "open_positions": len(state.positions),
        "total_trades": state.trade_count,
        "total_deployed": round(state.total_deployed, 2),
        "realized_pnl": round(realized, 2),
        "unrealized_pnl": round(unrealized, 2),
        "total_pnl": round(realized + unrealized, 2),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / (wins + losses) * 100, 1) if (wins + losses) > 0 else 0,
        "closed_count": len(state.closed),
        "positions": {
            t: {
                "side": p["side"], "qty": p["qty"], "entry": p["entry"],
                "current_value": p.get("current_value", 0),
                "unrealized_pnl": p.get("unrealized_pnl", 0),
                "edge": p["edge"], "model_prob": p["model_prob"],
                "city": p["city"], "label": p["label"], "date": p["date"],
                "is_low": p["is_low"],
            }
            for t, p in state.positions.items()
        },
    }

    state.snapshots.append(snapshot)
    state.log_snapshot(snapshot)

    state.log(f"  SNAPSHOT: ${state.balance:.2f} bal | {len(state.positions)} open | "
             f"{state.trade_count} trades | ${realized:+.2f} realized | "
             f"${unrealized:+.2f} unrealized | {wins}W/{losses}L "
             f"({snapshot['win_rate']}%)")

    return snapshot


# ── Main Loop ────────────────────────────────────────────────────────────────

async def run(bankroll, min_edge):
    global MIN_EDGE
    MIN_EDGE = min_edge

    state = PaperState(bankroll)
    state.log(f"PAPER ENGINE START — ${bankroll} bankroll, {min_edge*100:.0f}% min edge")
    total = len(ALL_HIGH_SERIES) + len(ALL_LOW_SERIES) + len(RAIN_SERIES) + len(ALT_SERIES)
    state.log(f"  Scanning: {len(ALL_HIGH_SERIES)} high + {len(ALL_LOW_SERIES)} low + "
             f"{len(RAIN_SERIES)} rain + {len(ALT_SERIES)} alt = {total} series")
    state.log(f"  Log: {state.log_path}")
    state.log(f"  Trades: {state.trades_path}")

    last_scan = 0
    last_snapshot = 0
    last_price_update = 0
    PRICE_UPDATE_INTERVAL = 300  # 5 min (was every cycle = 60s)
    cycle = 0

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        while True:
            try:
                cycle += 1
                now = _time.time()
                hour = datetime.datetime.now().hour

                state.log(f"--- Cycle {cycle} ({datetime.datetime.now().strftime('%H:%M')}) | "
                         f"${state.balance:.2f} | {len(state.positions)} pos | "
                         f"{state.trade_count} trades ---")

                # Update positions every 5 min (not every cycle)
                if state.positions and now - last_price_update >= PRICE_UPDATE_INTERVAL:
                    resolved = await update_positions(state, client)
                    if resolved:
                        state.log(f"  {resolved} positions resolved")
                    unrealized = sum(p.get("unrealized_pnl", 0) for p in state.positions.values())
                    realized = sum(c["realized_pnl"] for c in state.closed)
                    state.log(f"  P&L: ${realized:+.2f} realized | ${unrealized:+.2f} unrealized | "
                             f"${realized + unrealized:+.2f} total")
                    last_price_update = now

                # Full scan every SCAN_INTERVAL
                if now - last_scan >= SCAN_INTERVAL:
                    state.log("  Fetching forecasts...")
                    await fetch_forecasts(state, client)
                    await fetch_stations(state, client)

                    state.log("  Scanning all markets...")
                    state.rejected_this_scan = []  # reset rejections
                    opps = await scan_all_opportunities(state, client)
                    new_opps = [o for o in opps if o["ticker"] not in state.positions]

                    state.log(f"  Found {len(opps)} +EV opportunities ({len(new_opps)} new) | "
                             f"{len(state.rejected_this_scan)} rejected")

                    # Log rejections
                    for rej in state.rejected_this_scan:
                        state.log_trade(rej)

                    if new_opps:
                        filled = execute_paper_trades(state, new_opps)
                        state.log(f"  Paper-filled {filled} trades")

                    last_scan = now

                # Hourly snapshot
                if now - last_snapshot >= SNAPSHOT_INTERVAL:
                    take_snapshot(state)
                    last_snapshot = now

                await asyncio.sleep(CYCLE_SLEEP)

            except KeyboardInterrupt:
                state.log("PAPER ENGINE STOPPED (Ctrl+C)")
                take_snapshot(state)
                break
            except Exception as e:
                state.log(f"ERROR: {e}")
                await asyncio.sleep(30)


def main():
    parser = argparse.ArgumentParser(description="Paper Trading Engine")
    parser.add_argument("--budget", type=float, default=PAPER_BANKROLL, help="Starting bankroll")
    parser.add_argument("--min-edge", type=float, default=0.02, help="Minimum edge threshold")
    args = parser.parse_args()

    print("=" * 60)
    print("  PAPER TRADING ENGINE")
    print(f"  Budget: ${args.budget} | Min Edge: {args.min_edge*100:.0f}%")
    print(f"  NO hour restrictions — trades 24/7")
    print(f"  Scanning highs + lows + rain")
    print("=" * 60)

    asyncio.run(run(args.budget, args.min_edge))


if __name__ == "__main__":
    main()
