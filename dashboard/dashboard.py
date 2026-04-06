#!/usr/bin/env python3
"""
Live Trading Dashboard — Botzy-style dark theme.

  python dashboard.py              # http://localhost:8050
  python dashboard.py --port 8080  # Custom port

Serves immediately with loading animation, then populates with live data.
Auto-refreshes via JavaScript fetch (no page reload flicker).
"""

import argparse
import asyncio
import datetime
import json
import math
import sys
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
import threading
import time as _time

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))

import httpx

from common import (
    WEATHER_CITIES, REQUEST_TIMEOUT,
    parse_prices, norm_cdf,
    get_nws_forecast, parse_daily_highs, parse_daily_lows,
    compute_bracket_probability, get_timing_signal,
)
from weather_portfolio_engine import (
    get_credentials, authed_get, BASE_URL,
)

try:
    from ensemble_engine import get_station_observation, STATION_IDS
    HAS_ENSEMBLE = True
except ImportError:
    HAS_ENSEMBLE = False
    STATION_IDS = {}

LOG_DIR = Path(__file__).parent.parent / "engine_logs"
TRADE_LOG_DIR = Path(__file__).parent.parent / "trade_logs"


def _load_trade_timestamps():
    """Load trade timestamps from engine JSONL trade logs."""
    timestamps = {}  # ticker -> ISO timestamp string
    for log_dir in [TRADE_LOG_DIR, LOG_DIR]:
        if not log_dir.exists():
            continue
        for f in sorted(log_dir.glob("*.jsonl")):
            try:
                for line in f.read_text().strip().split("\n"):
                    if not line.strip():
                        continue
                    t = json.loads(line)
                    if t.get("action") == "buy" and t.get("ticker"):
                        timestamps[t["ticker"]] = t.get("ts", "")
            except Exception:
                pass
    return timestamps
DAILY_STATS_FILE = Path(__file__).parent.parent / ".cache" / "dashboard_daily_stats.json"
DATA_CACHE = {"json": "{}", "ready": False}

# Price snapshots for adverse move detection between dashboard refreshes
# Persists across refresh cycles to detect rapid price changes
PRICE_SNAPSHOTS = {}  # ticker -> {mid, our_value, ts}

# ── Daily closed/sold position tracking ──────────────────────────────────────
# Tracks positions that disappear between refreshes (= sold/resolved)
PREV_POSITIONS = {}   # ticker -> {side, qty, entry, mid, pnl, edge, action, city, label}
DAILY_CLOSED = []     # list of closed position dicts with realized P&L
DAILY_STATS = {
    "date": datetime.date.today().isoformat(),
    "realized_pnl": 0.0,
    "wins": 0,
    "losses": 0,
    "stop_losses": 0,
    "total_closed": 0,
}
STARTING_TOTAL = None  # captured from first Kalshi API fetch of the day
START_TOTAL_FILE = Path(__file__).parent.parent / ".cache" / "dashboard_start_total.json"


def _load_or_save_starting_total(current_total):
    """Persist start-of-day total to disk so dashboard restarts don't lose it."""
    global STARTING_TOTAL
    today = datetime.date.today().isoformat()

    # Try loading from disk first
    if START_TOTAL_FILE.exists():
        try:
            data = json.loads(START_TOTAL_FILE.read_text())
            if data.get("date") == today:
                STARTING_TOTAL = data["total"]
                return
        except Exception:
            pass

    # First fetch of the day — save to disk
    STARTING_TOTAL = current_total
    try:
        START_TOTAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        START_TOTAL_FILE.write_text(json.dumps({"date": today, "total": current_total}))
    except Exception:
        pass


def _reset_daily_if_needed():
    """Reset daily tracking at midnight."""
    global DAILY_CLOSED, DAILY_STATS, STARTING_TOTAL
    today = datetime.date.today().isoformat()
    if DAILY_STATS["date"] != today:
        STARTING_TOTAL = None  # recapture on first fetch of new day
        # Delete stale start total file so new day gets fresh capture
        try: START_TOTAL_FILE.unlink(missing_ok=True)
        except: pass
        try: DAILY_STATS_FILE.unlink(missing_ok=True)
        except: pass
        DAILY_CLOSED = []
        DAILY_STATS = {
            "date": today,
            "realized_pnl": 0.0,
            "wins": 0,
            "losses": 0,
            "stop_losses": 0,
            "total_closed": 0,
        }


def _save_daily_stats():
    """Persist daily stats and closed trades to disk."""
    try:
        DAILY_STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "date": DAILY_STATS["date"],
            "stats": {k: v for k, v in DAILY_STATS.items() if k != "_backfilled"},
            "closed": DAILY_CLOSED,
        }
        DAILY_STATS_FILE.write_text(json.dumps(payload))
    except Exception:
        pass


def _load_daily_stats():
    """Load persisted daily stats from disk if they match today."""
    global DAILY_CLOSED, DAILY_STATS
    today = datetime.date.today().isoformat()
    if not DAILY_STATS_FILE.exists():
        return False
    try:
        data = json.loads(DAILY_STATS_FILE.read_text())
        if data.get("date") == today:
            DAILY_STATS.update(data["stats"])
            DAILY_CLOSED = data.get("closed", [])
            return True
    except Exception:
        pass
    return False


def _backfill_from_engine_log():
    """Parse engine logs for BUY/SOLD lines from today's date to backfill trades
    that happened before the dashboard started. Checks ALL recent logs (including
    overnight logs from yesterday that ran into today). Only runs once per session."""
    global DAILY_CLOSED, DAILY_STATS
    if DAILY_STATS.get("_backfilled"):
        return
    DAILY_STATS["_backfilled"] = True

    # Try loading persisted stats first
    if _load_daily_stats():
        DAILY_STATS["_backfilled"] = True
        return

    import re
    today = datetime.date.today()
    today_str = today.strftime("%Y%m%d")
    yesterday_str = (today - datetime.timedelta(days=1)).strftime("%Y%m%d")

    buy_pattern = re.compile(
        r'\[\d{2}:\d{2}:\d{2}\]\s+BUY\s+(YES|NO)\s+(\d+)x\s+(\S+)\s+@\$(\d+\.?\d*)'
    )
    sell_pattern = re.compile(
        r'\[(\d{2}:\d{2}:\d{2})\]\s+(STOP LOSS SOLD|SOLD)\s+(YES|NO)\s+(\d+)x\s+(\S+)\s+@\$(\d+\.?\d*)'
    )

    # Include today's logs AND yesterday's logs that were modified today (overnight runs)
    log_files = sorted(LOG_DIR.glob("*.log"))  # oldest first
    relevant_logs = []
    for lf in log_files:
        if today_str in lf.name:
            relevant_logs.append(lf)
        elif yesterday_str in lf.name:
            # Include yesterday's log if it was modified today (ran overnight)
            try:
                mtime = datetime.date.fromtimestamp(lf.stat().st_mtime)
                if mtime >= today:
                    relevant_logs.append(lf)
            except Exception:
                pass

    # For overnight logs, we need to figure out which lines are from today.
    # Lines after midnight (00:xx) in a log that started yesterday are today's trades.
    # We track the "current date" by detecting when timestamps wrap from 23:xx to 00:xx.
    buys = {}  # ticker -> {total_cost, total_qty, side}

    for lf in relevant_logs:
        is_overnight = yesterday_str in lf.name
        try:
            text = lf.read_text()
        except Exception:
            continue

        lines = text.split("\n")
        passed_midnight = not is_overnight  # today-named logs: all lines are today
        prev_hour = 23 if is_overnight else 0

        for line in lines:
            # Detect midnight crossing in overnight logs
            time_match = re.match(r'\[(\d{2}):', line)
            if time_match:
                cur_hour = int(time_match.group(1))
                if is_overnight and prev_hour >= 22 and cur_hour < 6:
                    passed_midnight = True
                prev_hour = cur_hour

            if not passed_midnight:
                # Still yesterday's lines in an overnight log — parse buys for entry prices
                # but don't count sells as today's
                m = buy_pattern.search(line)
                if m:
                    side, qty_str, ticker, price_str = m.groups()
                    qty = int(qty_str)
                    price = float(price_str)
                    if ticker not in buys:
                        buys[ticker] = {"total_cost": 0, "total_qty": 0, "side": side}
                    buys[ticker]["total_cost"] += price * qty
                    buys[ticker]["total_qty"] += qty
                continue

            # Today's lines — parse both buys and sells
            m = buy_pattern.search(line)
            if m:
                side, qty_str, ticker, price_str = m.groups()
                qty = int(qty_str)
                price = float(price_str)
                if ticker not in buys:
                    buys[ticker] = {"total_cost": 0, "total_qty": 0, "side": side}
                buys[ticker]["total_cost"] += price * qty
                buys[ticker]["total_qty"] += qty

            m = sell_pattern.search(line)
            if m:
                already = {c["ticker"] + c.get("closed_at", "") for c in DAILY_CLOSED}
                time_str, action_type, side, qty_str, ticker, price_str = m.groups()
                key = ticker + time_str
                if key in already:
                    continue
                exit_price = float(price_str)
                qty = int(qty_str)
                info = parse_ticker_info(ticker)
                city = "?"
                label = "?"
                if info:
                    city = WEATHER_CITIES.get(info["city_key"], {}).get("name", "?")
                    label = info.get("label", "?")

                entry = 0
                pnl = 0
                buy_info = buys.get(ticker)
                if buy_info and buy_info["total_qty"] > 0:
                    entry = round(buy_info["total_cost"] / buy_info["total_qty"], 3)
                    pnl = round((exit_price - entry) * qty, 2)

                action = "STOP LOSS" if "STOP LOSS" in action_type else "SELL"
                closed = {
                    "ticker": ticker, "side": side, "qty": qty,
                    "entry": entry, "exit_mid": exit_price, "pnl": pnl,
                    "edge": 0, "action": action, "city": city,
                    "label": label, "closed_at": time_str, "from_log": True,
                }
                DAILY_CLOSED.append(closed)
                DAILY_STATS["total_closed"] += 1
                DAILY_STATS["realized_pnl"] += pnl
                if pnl >= 0:
                    DAILY_STATS["wins"] += 1
                else:
                    DAILY_STATS["losses"] += 1
                if action == "STOP LOSS":
                    DAILY_STATS["stop_losses"] += 1

    _save_daily_stats()


def _detect_closed_positions(current_tickers):
    """Detect positions that disappeared since last refresh and log them."""
    global PREV_POSITIONS
    for ticker, prev in PREV_POSITIONS.items():
        if ticker not in current_tickers:
            # Position was sold/resolved since last refresh
            closed = {
                "ticker": ticker,
                "side": prev["side"],
                "qty": prev["qty"],
                "entry": prev["entry"],
                "exit_mid": prev["mid"],
                "pnl": prev["pnl"],
                "edge": prev["edge"],
                "action": prev["action"],
                "city": prev.get("city", "?"),
                "label": prev.get("label", "?"),
                "closed_at": datetime.datetime.now().strftime("%H:%M:%S"),
            }
            # Check if this ticker was backfilled from engine log — replace with better data
            replaced = False
            for i, existing in enumerate(DAILY_CLOSED):
                if existing["ticker"] == ticker and existing.get("from_log"):
                    DAILY_CLOSED[i] = closed
                    replaced = True
                    break
            if not replaced:
                DAILY_CLOSED.append(closed)
                DAILY_STATS["total_closed"] += 1
            DAILY_STATS["realized_pnl"] += prev["pnl"]
            if prev["pnl"] >= 0:
                DAILY_STATS["wins"] += 1
            else:
                DAILY_STATS["losses"] += 1
            if prev["action"] == "STOP LOSS":
                DAILY_STATS["stop_losses"] += 1
            _save_daily_stats()


# ── Data fetching ─────────────────────────────────────────────────────────────

def parse_ticker_info(ticker, title=""):
    parts = ticker.split("-")
    if len(parts) < 3: return None
    series, bp = parts[0], parts[2]
    try: d = datetime.datetime.strptime(parts[1], "%y%b%d").date()
    except:
        try: d = datetime.datetime.strptime(parts[1], "%d%b%y").date()
        except: return None
    ck = None
    for k, c in WEATHER_CITIES.items():
        if series == c.get("high_series") or series == c.get("low_series"):
            ck = k; break
    if not ck: return None
    is_low = "LOWT" in series
    if bp.startswith("B"):
        try:
            mid = float(bp[1:])
            return {"city_key": ck, "date": d.isoformat(), "type": "bracket",
                    "low": int(mid-0.5), "high": int(mid+0.5),
                    "label": f"{int(mid-0.5)}-{int(mid+0.5)}F", "is_low": is_low}
        except: return None
    elif bp.startswith("T"):
        try: th = int(float(bp[1:]))
        except: return None
        if "<" in title: return {"city_key": ck, "date": d.isoformat(), "type": "below", "low": th, "high": th, "label": f"<{th}F", "is_low": is_low}
        elif ">" in title: return {"city_key": ck, "date": d.isoformat(), "type": "above", "low": th, "high": th, "label": f">{th}F", "is_low": is_low}
    return None


async def fetch_data():
    """Fetch all live data and return as JSON-serializable dict."""
    api_key, api_secret = get_credentials()
    now = datetime.datetime.now()
    today = datetime.date.today()
    signal_name, _ = get_timing_signal()

    _reset_daily_if_needed()
    _backfill_from_engine_log()

    result = {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "signal": signal_name,
        "cash": 0, "portfolio": 0, "total": 0,
        "unrealized": 0, "ev": 0,
        "positions": [], "stations": [], "log": [],
        "n_hold": 0, "n_sell": 0, "n_watch": 0,
        "daily_closed": [], "daily_stats": {},
    }

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True) as client:
        # Balance
        bal = await authed_get(client, api_key, api_secret, "/trade-api/v2/portfolio/balance")
        result["cash"] = round(bal.get("balance", 0) / 100, 2)
        result["portfolio"] = round(bal.get("portfolio_value", 0) / 100, 2)
        result["total"] = round(result["cash"] + result["portfolio"], 2)

        # Track starting balance for day P&L
        # Persists to disk so dashboard restarts don't reset it
        global STARTING_TOTAL
        if STARTING_TOTAL is None:
            _load_or_save_starting_total(result["total"])

        # Positions
        pdata = await authed_get(client, api_key, api_secret,
            "/trade-api/v2/portfolio/positions", params={"limit": 200})

        trade_times = _load_trade_timestamps()

        positions = []
        for p in pdata.get("market_positions", []):
            tk = p.get("ticker", "")
            pfp = float(p.get("position_fp", 0))
            exp = float(p.get("market_exposure_dollars", 0))
            if not tk or pfp == 0: continue
            side = "YES" if pfp > 0 else "NO"
            qty = int(abs(pfp))
            entry = exp / qty if qty > 0 else 0
            positions.append({"ticker": tk, "side": side, "qty": qty, "entry": entry,
                              "created_time": trade_times.get(tk, "")})

        total_unr = 0
        total_ev = 0

        n_tp = 0  # take-profit count
        n_kelly = 0  # kelly exit count

        for pos in positions:
            row = {"ticker": pos["ticker"], "side": pos["side"], "qty": pos["qty"],
                   "entry": round(pos["entry"], 4), "city": "?", "label": "?",
                   "mid": 0, "bid": 0, "pnl": 0, "edge": 0, "prob": 0, "action": "?",
                   "forecast": "?", "sigma": 0, "move_pct": 0,
                   "fmv": 0, "model_pct": 0, "market_pct": 0, "ev": 0,
                   "bought_at": pos.get("created_time", ""),
                   "resolves": "?"}

            try:
                resp = await client.get(f"{BASE_URL}/trade-api/v2/markets/{pos['ticker']}")
                if resp.status_code == 200:
                    mkt = resp.json().get("market", resp.json())
                    prices = parse_prices(mkt)
                    title = mkt.get("title", "")
                    mid = prices["mid_price"]
                    row["mid"] = round(mid, 3)
                    row["bid"] = round(prices["yes_bid"] if pos["side"] == "YES" else prices["no_bid"], 3)

                    # Adverse move detection: track price change between refreshes
                    if pos["side"] == "YES":
                        our_value = mid
                    else:
                        our_value = 1 - mid
                    prev = PRICE_SNAPSHOTS.get(pos["ticker"])
                    if prev and prev["our_value"] > 0.01:
                        move_pct = (our_value - prev["our_value"]) / prev["our_value"]
                        row["move_pct"] = round(move_pct, 4)
                    PRICE_SNAPSHOTS[pos["ticker"]] = {
                        "mid": mid, "our_value": our_value, "ts": _time.time()
                    }

                    info = parse_ticker_info(pos["ticker"], title)
                    if info:
                        row["city"] = WEATHER_CITIES.get(info["city_key"], {}).get("name", "?")
                        row["label"] = info["label"]
                        row["resolves"] = info["date"].strftime("%b %d") if hasattr(info.get("date",""), "strftime") else str(info.get("date","?"))

                        # Current market value of our position (what we'd get selling now)
                        if pos["side"] == "NO":
                            row["fmv"] = round(prices.get("no_bid", 1 - mid), 4)
                        else:
                            row["fmv"] = round(prices.get("yes_bid", mid), 4)

                        # P&L
                        if pos["side"] == "YES":
                            row["pnl"] = round((mid - pos["entry"]) * pos["qty"], 2)
                        else:
                            row["pnl"] = round(((1 - mid) - pos["entry"]) * pos["qty"], 2)
                        total_unr += row["pnl"]

                        # Probability — multiple data sources
                        try:
                            days_out = max(0, (datetime.date.fromisoformat(info["date"]) - today).days)
                            ft = None

                            # Source 1: NWS forecast
                            nws = await get_nws_forecast(
                                WEATHER_CITIES[info["city_key"]]["lat"],
                                WEATHER_CITIES[info["city_key"]]["lon"],
                                client, use_cache=True)
                            if nws:
                                if info["is_low"]:
                                    dh = next((l for l in parse_daily_lows(nws) if l["date"] == info["date"]), None)
                                    ft = dh["low_f"] if dh else None
                                else:
                                    dh = next((h for h in parse_daily_highs(nws) if h["date"] == info["date"]), None)
                                    ft = dh["high_f"] if dh else None

                            # Source 2: Station obs (for day-0 when NWS daytime forecast expired)
                            station_obs = None
                            if days_out == 0 and HAS_ENSEMBLE:
                                sid = STATION_IDS.get(info["city_key"])
                                if sid:
                                    try:
                                        station_obs = await get_station_observation(sid, client)
                                    except: pass

                            # If no NWS forecast (evening — daytime period expired),
                            # use station observed high as the "forecast" for HIGH markets
                            if ft is None and station_obs and not info["is_low"]:
                                ft = station_obs.get("today_high_f", station_obs.get("temp_f"))

                            # If no NWS forecast for LOW and we have station data
                            if ft is None and station_obs and info["is_low"]:
                                ft = station_obs.get("today_low_f", station_obs.get("temp_f"))

                            if ft is not None:
                                # Use model.py's compute_sigma — same as the live engine
                                from model import compute_sigma as _compute_sigma
                                sigma = _compute_sigma(2.0, days_out, info["is_low"])

                                # LOW temp blending — mirrors engine's day-0 LOW logic
                                if info["is_low"] and days_out == 0 and station_obs:
                                    current_temp = station_obs.get("temp_f", ft)
                                    obs_low = station_obs.get("today_low_f", current_temp)
                                    hour_utc = station_obs.get("utc_hour", 12)
                                    hour_et = (hour_utc - 4) % 24
                                    if hour_et >= 19 or hour_et < 23:
                                        ft = ft * 0.5 + min(current_temp, ft + 3) * 0.5
                                        sigma = 3.0
                                    elif hour_et >= 23 or hour_et < 3:
                                        ft = ft * 0.3 + min(current_temp, obs_low + 2) * 0.7
                                        sigma = 2.5
                                    elif 3 <= hour_et < 7:
                                        ft = ft * 0.2 + obs_low * 0.8
                                        sigma = 1.5
                                    else:
                                        sigma = 3.5
                                elif info["is_low"] and days_out == 0:
                                    sigma = 3.5

                                row["forecast"] = f"{ft:.0f}F"
                                row["sigma"] = round(sigma, 1)
                                if station_obs:
                                    row["forecast"] += f" (stn:{station_obs.get('temp_f',0):.0f}F)"

                                # Use common.py's compute_bracket_probability — same as the live engine
                                prob = compute_bracket_probability(
                                    info["low"], info["high"], info["type"],
                                    nws_forecast=ft, nws_sigma=sigma,
                                    station_obs=station_obs if not info["is_low"] else None,
                                    is_high=not info["is_low"], days_out=days_out)
                                row["prob"] = prob  # full precision, no rounding
                                raw_edge = (prob - mid) if pos["side"] == "YES" else (mid - prob)

                                # Raw edge capped at [-1.0, 0.40]
                                edge = max(-1.0, min(0.40, raw_edge))

                                if mid >= 0.98 or mid <= 0.02:
                                    edge = 0

                                row["edge"] = edge  # full precision

                                # Model says YES prob, market says mid
                                row["model_pct"] = prob * 100       # model's YES probability %
                                row["market_pct"] = mid * 100       # market YES probability %

                                # EV based on model fair value
                                if pos["side"] == "NO":
                                    model_no_value = 1.0 - prob
                                    row["ev"] = round((model_no_value - pos["entry"]) * pos["qty"], 2)
                                else:
                                    row["ev"] = round((prob - pos["entry"]) * pos["qty"], 2)

                                total_ev += row["ev"]

                                # Action logic — mirrors live engine eval_and_sell() exactly
                                side_lc = pos["side"].lower()
                                has_bid = row["bid"] >= 0.01

                                # Resolved / Won detection
                                if mid >= 0.98 and side_lc == "no":
                                    row["action"] = "RESOLVED"
                                elif mid <= 0.02 and side_lc == "yes":
                                    row["action"] = "RESOLVED"
                                elif mid >= 0.98 and side_lc == "yes":
                                    row["action"] = "WON"
                                elif mid <= 0.02 and side_lc == "no":
                                    row["action"] = "WON"

                                # Take-profit at +40%
                                elif has_bid:
                                    our_val = (1 - mid) if side_lc == "no" else mid
                                    entry_price = pos["entry"]
                                    unrealized_pnl_pct = (our_val - entry_price) / entry_price if entry_price > 0 else 0
                                    if unrealized_pnl_pct >= 0.40:
                                        row["action"] = f"TAKE PROFIT (+{unrealized_pnl_pct*100:.0f}%)"
                                        n_tp += 1

                                    # Kelly re-evaluation: edge evaporated → sell
                                    else:
                                        fee_rate = 0.02
                                        if side_lc == "no":
                                            kelly_edge = mid - prob - fee_rate
                                        else:
                                            kelly_edge = prob - mid - fee_rate
                                        if kelly_edge <= 0:
                                            # Check hours held (need 4h minimum)
                                            entry_ts_str = pos.get("created_time", "")
                                            hours_held = 999
                                            if entry_ts_str:
                                                try:
                                                    entry_dt = datetime.datetime.fromisoformat(entry_ts_str)
                                                    hours_held = (datetime.datetime.now(entry_dt.tzinfo or None) - entry_dt).total_seconds() / 3600
                                                except: pass
                                            if hours_held >= 4:
                                                row["action"] = f"KELLY EXIT ({kelly_edge*100:+.1f}%)"
                                                n_kelly += 1
                                            else:
                                                row["action"] = f"WATCH (Kelly {kelly_edge*100:+.1f}%, {hours_held:.0f}h)"

                                        # Physics-based sell rules
                                        elif side_lc == "yes" and prob < 0.02:
                                            row["action"] = "SELL (prob~0)"
                                        elif side_lc == "no" and prob > 0.98:
                                            row["action"] = "SELL (prob~100)"

                                        # Recycle won: NO bet where mid <= 0.05 (bracket won't hit)
                                        elif side_lc == "no" and mid <= 0.05:
                                            row["action"] = "RECYCLE WON"
                                        elif side_lc == "yes" and mid >= 0.95:
                                            row["action"] = "RECYCLE WON"

                                        # Station-based rules (day-0 only)
                                        elif days_out == 0 and station_obs and not info["is_low"]:
                                            oh = station_obs.get("today_high_f") or station_obs.get("temp_f", 0)
                                            peaked = station_obs.get("high_is_final", False)
                                            if info["type"] == "bracket" and side_lc == "no" and info["low"] <= oh <= info["high"] and peaked:
                                                row["action"] = "SELL (stn IN bracket)"
                                            elif info["type"] == "bracket" and side_lc == "yes" and peaked and not (info["low"] <= oh <= info["high"]):
                                                row["action"] = "SELL (stn OUT bracket)"
                                            elif edge > 0.03:
                                                row["action"] = "HOLD"
                                            elif edge > -0.03:
                                                row["action"] = "WATCH"
                                            else:
                                                row["action"] = "HOLD"  # engine holds — no stop loss
                                        elif edge > 0.03:
                                            row["action"] = "HOLD"
                                        elif edge > -0.03:
                                            row["action"] = "WATCH"
                                        else:
                                            row["action"] = "HOLD"  # engine holds — no stop loss

                                else:
                                    row["action"] = "NO BID"
                        except Exception as _prob_err:
                            row["action"] = f"ERR:{_prob_err}"[:20]
            except: pass

            act = row["action"]
            if act in ("HOLD", "WON") or act.startswith("HOLD"): result["n_hold"] += 1
            elif ("SELL" in act or "TAKE PROFIT" in act or "KELLY EXIT" in act or
                  "RECYCLE" in act or "NO BID" in act or act == "RESOLVED"): result["n_sell"] += 1
            elif "WATCH" in act: result["n_watch"] += 1

            result["positions"].append(row)
            await asyncio.sleep(0.12)

        # Sort: stop-loss and sells first
        def _action_sort_key(r):
            a = r["action"]
            if "TAKE PROFIT" in a: return (0, -abs(r["edge"]))
            if "KELLY EXIT" in a: return (1, -abs(r["edge"]))
            if "RECYCLE" in a: return (2, -abs(r["edge"]))
            if "SELL" in a: return (3, -abs(r["edge"]))
            if a == "NO BID": return (4, -abs(r["edge"]))
            if "WATCH" in a: return (5, -abs(r["edge"]))
            if a in ("HOLD", "WON") or a.startswith("HOLD"): return (6, -abs(r["edge"]))
            if a == "RESOLVED": return (3, -abs(r["edge"]))
            return (7, -abs(r["edge"]))
        result["positions"].sort(key=_action_sort_key)

        result["unrealized"] = round(total_unr, 2)
        result["ev"] = round(total_ev, 2)
        result["n_tp"] = n_tp
        result["n_kelly"] = n_kelly
        result["starting_total"] = round(STARTING_TOTAL, 2) if STARTING_TOTAL else result["total"]
        result["day_pnl"] = round(result["total"] - (STARTING_TOTAL or result["total"]), 2)
        result["expected_total"] = round(result["total"] + total_ev, 2)

        # ── Detect closed positions (disappeared since last refresh) ──
        current_tickers = {p["ticker"] for p in result["positions"]}
        _detect_closed_positions(current_tickers)

        # Snapshot current positions for next refresh comparison
        global PREV_POSITIONS
        PREV_POSITIONS = {}
        for p in result["positions"]:
            PREV_POSITIONS[p["ticker"]] = {
                "side": p["side"], "qty": p["qty"], "entry": p["entry"],
                "mid": p["mid"], "pnl": p["pnl"], "edge": p["edge"],
                "action": p["action"], "city": p.get("city", "?"),
                "label": p.get("label", "?"),
            }

        # Attach daily closed data to result
        result["daily_closed"] = list(reversed(DAILY_CLOSED))  # newest first
        result["daily_stats"] = dict(DAILY_STATS)

        # Stations — only cities with held positions, in position table order
        if HAS_ENSEMBLE:
            # Get unique city keys from positions in display order
            seen_cities = []
            for p in result["positions"]:
                ck = None
                for k, city in WEATHER_CITIES.items():
                    if city.get("name") == p.get("city"):
                        ck = k
                        break
                if ck and ck not in seen_cities:
                    seen_cities.append(ck)

            for ck in seen_cities:
                sid = STATION_IDS.get(ck)
                if not sid: continue
                try:
                    obs = await get_station_observation(sid, client)
                    if obs:
                        result["stations"].append({
                            "city": WEATHER_CITIES[ck]["name"],
                            "temp": round(obs["temp_f"], 1),
                            "high": obs.get("today_high_f", "?"),
                            "low": obs.get("today_low_f", "?"),
                            "peaked": obs.get("high_is_final", False),
                        })
                except: pass
                await asyncio.sleep(0.12)

        # Log — sort by modification time so we always show the actively-written log
        log_files = sorted(LOG_DIR.glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True)
        if log_files:
            try: result["log"] = log_files[0].read_text().strip().split("\n")[-25:]
            except: pass

    return result


# ── HTML shell (served immediately, JS fetches data) ──────────────────────────

SHELL_HTML = r"""<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8"><title>Quant Engine</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{--bg:#000;--card:#0a0a0a;--card-hover:#111;--border:#1a1a1a;--border-l:#262626;
--text:#e5e5e5;--text-dim:#737373;--text-muted:#525252;
--green:#22c55e;--red:#dc2626;--amber:#d97706;--cyan:#06b6d4;--blue:#3b82f6;
--green-bg:#22c55e15;--red-bg:#dc262615;--amber-bg:#d9770615}
body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;padding:20px;min-height:100vh}
.mono{font-family:'JetBrains Mono',monospace}
.header{display:flex;justify-content:space-between;align-items:center;margin-bottom:20px;padding-bottom:16px;border-bottom:1px solid var(--border)}
.header h1{font-size:18px;font-weight:700;letter-spacing:-0.02em}
.live-dot{width:8px;height:8px;border-radius:50%;background:var(--green);display:inline-block;margin-right:6px;animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
.badge{display:inline-flex;align-items:center;padding:4px 10px;border-radius:6px;font-size:11px;font-weight:600;letter-spacing:0.05em}
.badge-green{background:var(--green-bg);color:var(--green);border:1px solid #22c55e30}
.badge-amber{background:var(--amber-bg);color:var(--amber);border:1px solid #d9770630}
.badge-red{background:var(--red-bg);color:var(--red);border:1px solid #dc262630}
.stats{display:grid;grid-template-columns:repeat(7,1fr);gap:12px;margin-bottom:20px}
.stat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px 18px}
.stat:hover{background:var(--card-hover);border-color:var(--border-l)}
.stat-label{font-size:11px;color:var(--text-dim);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px}
.stat-value{font-size:26px;font-weight:700;font-family:'JetBrains Mono',monospace;letter-spacing:-0.02em}
.stat-sub{font-size:11px;margin-top:4px}
.panels{display:grid;grid-template-columns:5fr 2fr;gap:16px}
.panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px}
.panel-title{font-size:12px;color:var(--text-dim);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center}
.panel-title .count{color:var(--text-muted);font-family:'JetBrains Mono',monospace}
table{width:100%;border-collapse:collapse}
th{font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;text-align:left;padding:8px 6px;border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--card)}
td{padding:7px 6px;border-bottom:1px solid #0f0f0f;font-size:12px}
tr:hover td{background:#0f0f1a}
.ticker{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--text-dim)}
.side-yes{color:var(--green);font-weight:600}
.side-no{color:var(--cyan);font-weight:600}
.action-hold{color:var(--green);font-weight:600}
.action-won{color:#fff;font-weight:700;background:#22c55e;padding:2px 6px;border-radius:4px;text-shadow:0 0 4px #22c55e}
.action-sell{color:var(--red);font-weight:600;text-shadow:0 0 8px #dc262660}
.action-stoploss{color:#fff;font-weight:700;background:#dc2626;padding:2px 6px;border-radius:4px;animation:flash-sl 0.8s ease-in-out infinite;text-shadow:0 0 4px #dc2626}
@keyframes flash-sl{0%,100%{opacity:1}50%{opacity:0.6}}
.action-watch{color:var(--amber);font-weight:600}
.move-pos{color:var(--green)}
.move-neg{color:var(--red)}
.move-danger{color:#fff;background:#dc2626;padding:1px 4px;border-radius:3px;font-weight:600}
.pnl-pos{color:var(--green)}
.pnl-neg{color:var(--red)}
.edge-pos{color:var(--green)}
.edge-neg{color:var(--red)}
.edge-neutral{color:var(--amber)}
.log-box{background:#050510;border:1px solid var(--border);border-radius:8px;padding:10px;max-height:280px;overflow-y:auto;font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--text-dim);line-height:1.6}
.station-temp{font-family:'JetBrains Mono',monospace;font-weight:600;font-size:14px}
.peaked{color:var(--green)}
.rising{color:var(--amber)}
.loading{text-align:center;padding:60px;color:var(--text-dim)}
.loading-spinner{width:24px;height:24px;border:2px solid var(--border);border-top-color:var(--green);border-radius:50%;animation:spin 0.8s linear infinite;margin:0 auto 12px}
@keyframes spin{to{transform:rotate(360deg)}}
.right-panels>*+*{margin-top:16px}
::-webkit-scrollbar{width:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border-l);border-radius:3px}
</style></head><body>

<div class="header">
  <h1><span class="live-dot"></span>Quant Engine</h1>
  <div>
    <span id="signal" class="badge badge-amber">LOADING</span>
    <span id="timestamp" style="color:var(--text-muted);font-size:11px;margin-left:10px;font-family:'JetBrains Mono',monospace"></span>
  </div>
</div>

<div class="stats">
  <div class="stat"><div class="stat-label">Cash</div><div class="stat-value mono" id="cash">$—</div></div>
  <div class="stat"><div class="stat-label">Portfolio</div><div class="stat-value mono" id="port">$—</div><div class="stat-sub" id="n-pos" style="color:var(--text-dim)"></div></div>
  <div class="stat"><div class="stat-label">Total</div><div class="stat-value mono" id="total">$—</div><div class="stat-sub" id="unrealized"></div></div>
  <div class="stat"><div class="stat-label">Day P&L</div><div class="stat-value mono" id="day-pnl">$—</div><div class="stat-sub" id="day-pnl-detail" style="color:var(--text-dim)"></div></div>
  <div class="stat"><div class="stat-label">Model EV</div><div class="stat-value mono" id="ev">$—</div><div class="stat-sub" id="actions"></div></div>
  <div class="stat"><div class="stat-label">Win Rate</div><div class="stat-value mono" style="color:var(--green)" id="winrate">—</div><div class="stat-sub" style="color:var(--text-dim)">Backtest: 97%</div></div>
  <div class="stat"><div class="stat-label">Today Realized</div><div class="stat-value mono" id="realized">$—</div><div class="stat-sub" id="daily-wl" style="color:var(--text-dim)"></div></div>
</div>

<div class="panels">
  <div class="panel">
    <div class="panel-title">Positions <span class="count" id="pos-count"></span></div>
    <div style="max-height:520px;overflow-y:auto" id="pos-table">
      <div class="loading"><div class="loading-spinner"></div>Fetching positions...</div>
    </div>
  </div>
  <div class="right-panels">
    <div class="panel">
      <div class="panel-title">Station Observations <span class="count" id="stn-count"></span></div>
      <div id="stn-table"><div class="loading"><div class="loading-spinner"></div>Fetching...</div></div>
    </div>
    <div class="panel">
      <div class="panel-title">Today's Trades <span class="count" id="closed-count">0</span></div>
      <div style="max-height:260px;overflow-y:auto" id="closed-table">
        <div style="color:var(--text-dim);font-size:11px;padding:12px;text-align:center">No closed trades today</div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-title">Engine Log</div>
      <div class="log-box" id="log-box">Waiting for data...</div>
    </div>
  </div>
</div>

<script>
async function refresh() {
  try {
    const r = await fetch('/api/data');
    const d = await r.json();
    if (!d.timestamp) return;

    // Stats
    document.getElementById('cash').textContent = '$' + d.cash.toFixed(2);
    document.getElementById('port').textContent = '$' + d.portfolio.toFixed(2);
    document.getElementById('n-pos').textContent = d.positions.length + ' positions';
    document.getElementById('total').textContent = '$' + d.total.toFixed(2);

    const unr = d.unrealized;
    const unrEl = document.getElementById('unrealized');
    unrEl.textContent = 'Unrealized: $' + (unr >= 0 ? '+' : '') + unr.toFixed(2);
    unrEl.style.color = unr >= 0 ? 'var(--green)' : 'var(--red)';

    // Day P&L: current total vs starting total
    const dayPnl = d.day_pnl || 0;
    const dayPnlEl = document.getElementById('day-pnl');
    dayPnlEl.textContent = '$' + (dayPnl >= 0 ? '+' : '') + dayPnl.toFixed(2);
    dayPnlEl.style.color = dayPnl >= 0 ? 'var(--green)' : 'var(--red)';
    const startT = d.starting_total || d.total;
    const expT = d.expected_total || d.total;
    document.getElementById('day-pnl-detail').innerHTML =
      '<span style="color:var(--text-muted)">Start $' + startT.toFixed(2) + '</span>' +
      ' → <span style="color:var(--cyan)">Exp $' + expT.toFixed(2) + '</span>';

    const evEl = document.getElementById('ev');
    evEl.textContent = '$' + (d.ev >= 0 ? '+' : '') + d.ev.toFixed(2);
    evEl.style.color = d.ev >= 0 ? 'var(--green)' : 'var(--red)';

    const tpTag = (d.n_tp || 0) > 0 ? ' / <span style="color:#fff;background:#22c55e;padding:1px 5px;border-radius:3px;font-weight:700">' + d.n_tp + ' TP</span>' : '';
    const kellyTag = (d.n_kelly || 0) > 0 ? ' / <span style="color:#fff;background:#d97706;padding:1px 5px;border-radius:3px;font-weight:700">' + d.n_kelly + ' KELLY</span>' : '';
    document.getElementById('actions').innerHTML =
      '<span style="color:var(--green)">' + d.n_hold + ' hold</span> / ' +
      '<span style="color:var(--red)">' + d.n_sell + ' sell</span> / ' +
      '<span style="color:var(--amber)">' + d.n_watch + ' watch</span>' + tpTag + kellyTag;

    const ds = d.daily_stats || {};
    const totalClosed = (ds.wins || 0) + (ds.losses || 0);
    const wr = totalClosed > 0 ? Math.round(ds.wins / totalClosed * 100) : 0;
    document.getElementById('winrate').textContent = totalClosed > 0 ? wr + '%' : '—';

    // Signal badge
    const sig = document.getElementById('signal');
    sig.textContent = d.signal;
    sig.className = 'badge ' + (
      d.signal.includes('HIGH') || d.signal.includes('OPTIMAL') ? 'badge-green' :
      d.signal.includes('LOW') ? 'badge-red' : 'badge-amber');

    document.getElementById('timestamp').textContent = d.timestamp;
    document.getElementById('pos-count').textContent = d.positions.length;

    // Positions table
    let html = '<table><thead><tr>';
    ['Time','City','Bracket','Side','Qty','Entry','Mkt Val','P&L','EV','Model%','Mkt%','Edge','Resolves','Action'].forEach(h => {
      html += '<th>' + h + '</th>';
    });
    html += '</tr></thead><tbody>';

    d.positions.forEach(p => {
      const sideClass = p.side === 'YES' ? 'side-yes' : 'side-no';
      const pnlClass = p.pnl >= 0 ? 'pnl-pos' : 'pnl-neg';
      const evClass = (p.ev || 0) >= 0 ? 'pnl-pos' : 'pnl-neg';
      const edgeClass = p.edge > 0.03 ? 'edge-pos' : p.edge < -0.03 ? 'edge-neg' : 'edge-neutral';
      const actClass = p.action === 'WON' ? 'action-won' :
        p.action.startsWith('HOLD') ? 'action-hold' :
        p.action.includes('TAKE PROFIT') ? 'action-won' :
        p.action.includes('KELLY EXIT') ? 'action-sell' :
        p.action.includes('RECYCLE') ? 'action-hold' :
        p.action.includes('SELL') || p.action === 'NO BID' || p.action === 'RESOLVED' ? 'action-sell' : 'action-watch';

      // Model and market with full precision
      const modelPct = (p.model_pct || p.prob * 100).toFixed(1);
      const mktPct = (p.market_pct || p.mid * 100).toFixed(1);
      const diverge = Math.abs(parseFloat(modelPct) - parseFloat(mktPct)) > 20 ? ' style="color:var(--red)"' : '';

      // Time: extract HH:MM from bought_at ISO string (format: 2026-03-31T07:54:10-04:00)
      let timeStr = '—';
      if (p.bought_at && p.bought_at.length >= 16) {
        timeStr = p.bought_at.substring(11, 16);
      }

      html += '<tr>' +
        '<td class="mono" style="font-size:10px;color:var(--text-dim)">' + timeStr + '</td>' +
        '<td>' + p.city + '</td>' +
        '<td>' + p.label + '</td>' +
        '<td class="' + sideClass + '">' + p.side + '</td>' +
        '<td class="mono">' + p.qty + '</td>' +
        '<td class="mono">$' + p.entry.toFixed(3) + '</td>' +
        '<td class="mono">$' + (p.fmv || 0).toFixed(3) + '</td>' +
        '<td class="mono ' + pnlClass + '">$' + (p.pnl >= 0 ? '+' : '') + p.pnl.toFixed(2) + '</td>' +
        '<td class="mono ' + evClass + '">$' + ((p.ev || 0) >= 0 ? '+' : '') + (p.ev || 0).toFixed(2) + '</td>' +
        '<td class="mono"' + diverge + '>' + modelPct + '%</td>' +
        '<td class="mono">' + mktPct + '%</td>' +
        '<td class="mono ' + edgeClass + '">' + (p.edge >= 0 ? '+' : '') + (p.edge * 100).toFixed(1) + '%</td>' +
        '<td class="mono" style="font-size:10px;color:var(--text-dim)">' + (p.resolves || '?') + '</td>' +
        '<td class="' + actClass + '">' + p.action + '</td>' +
        '</tr>';
    });
    html += '</tbody></table>';
    document.getElementById('pos-table').innerHTML = html;

    // Stations
    let shtml = '<table><thead><tr><th>City</th><th>Temp</th><th>High</th><th>Low</th><th>Status</th></tr></thead><tbody>';
    d.stations.forEach(s => {
      const sc = s.peaked ? 'peaked' : 'rising';
      shtml += '<tr><td>' + s.city + '</td>' +
        '<td class="station-temp">' + s.temp + 'F</td>' +
        '<td class="mono">' + s.high + 'F</td>' +
        '<td class="mono">' + s.low + 'F</td>' +
        '<td class="' + sc + '">' + (s.peaked ? '&#9660; Peaked' : '&#9650; Rising') + '</td></tr>';
    });
    shtml += '</tbody></table>';
    document.getElementById('stn-table').innerHTML = shtml;
    document.getElementById('stn-count').textContent = d.stations.length;

    // Daily realized P&L
    if (d.daily_stats) {
      const ds = d.daily_stats;
      const realEl = document.getElementById('realized');
      realEl.textContent = '$' + (ds.realized_pnl >= 0 ? '+' : '') + ds.realized_pnl.toFixed(2);
      realEl.style.color = ds.realized_pnl >= 0 ? 'var(--green)' : 'var(--red)';
      const wlEl = document.getElementById('daily-wl');
      const slTag = ds.stop_losses > 0 ? ' / <span style="color:var(--red)">' + ds.stop_losses + ' SL</span>' : '';
      wlEl.innerHTML = '<span style="color:var(--green)">' + ds.wins + 'W</span> / <span style="color:var(--red)">' + ds.losses + 'L</span>' + slTag + ' (' + ds.total_closed + ' closed)';
    }

    // Closed positions table
    document.getElementById('closed-count').textContent = (d.daily_closed || []).length;
    if (d.daily_closed && d.daily_closed.length > 0) {
      let chtml = '<table><thead><tr><th>Time</th><th>City</th><th>Bracket</th><th>Side</th><th>Qty</th><th>Entry</th><th>Exit</th><th>P&L</th><th>Reason</th></tr></thead><tbody>';
      d.daily_closed.forEach(c => {
        const pnlC = c.pnl >= 0 ? 'pnl-pos' : 'pnl-neg';
        const reasonC = c.action === 'STOP LOSS' ? 'action-stoploss' :
          c.action === 'WON' ? 'action-won' :
          c.pnl >= 0 ? 'action-hold' : 'action-sell';
        chtml += '<tr>' +
          '<td class="mono" style="font-size:10px;color:var(--text-dim)">' + c.closed_at + '</td>' +
          '<td>' + c.city + '</td>' +
          '<td>' + c.label + '</td>' +
          '<td class="' + (c.side === 'YES' ? 'side-yes' : 'side-no') + '">' + c.side + '</td>' +
          '<td class="mono">' + c.qty + '</td>' +
          '<td class="mono">$' + c.entry.toFixed(2) + '</td>' +
          '<td class="mono">$' + c.exit_mid.toFixed(2) + '</td>' +
          '<td class="mono ' + pnlC + '">$' + (c.pnl >= 0 ? '+' : '') + c.pnl.toFixed(2) + '</td>' +
          '<td class="' + reasonC + '" style="font-size:10px">' + c.action + '</td>' +
          '</tr>';
      });
      chtml += '</tbody></table>';
      document.getElementById('closed-table').innerHTML = chtml;
    } else {
      document.getElementById('closed-table').innerHTML = '<div style="color:var(--text-dim);font-size:11px;padding:12px;text-align:center">No closed trades today</div>';
    }

    // Log
    if (d.log && d.log.length > 0) {
      document.getElementById('log-box').innerHTML = d.log.map(l =>
        '<div>' + l.replace(/\[/g, '<span style="color:#525252">[').replace(/\]/g, ']</span>') + '</div>'
      ).join('');
      const lb = document.getElementById('log-box');
      lb.scrollTop = lb.scrollHeight;
    }
  } catch(e) {
    console.error('Refresh error:', e);
  }
}

refresh();
setInterval(refresh, 15000);
</script>
</body></html>"""


# ── HTTP Server ───────────────────────────────────────────────────────────────

class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(SHELL_HTML.encode())
        elif self.path == "/api/data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(DATA_CACHE["json"].encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


async def update_loop(interval=30):
    while True:
        try:
            data = await fetch_data()
            DATA_CACHE["json"] = json.dumps(data, default=str)
            DATA_CACHE["ready"] = True
            print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] Updated: "
                  f"${data['total']:.2f} | {len(data['positions'])} pos | "
                  f"{data['n_hold']}H {data['n_sell']}S {data['n_watch']}W")
        except Exception as e:
            print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] Error: {e}")
            DATA_CACHE["json"] = json.dumps({"error": str(e)})
        await asyncio.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Live Dashboard")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()

    server = HTTPServer(("0.0.0.0", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"  {'='*50}")
    print(f"  Dashboard: http://localhost:{args.port}")
    print(f"  Refresh: {args.interval}s | Ctrl+C to stop")
    print(f"  {'='*50}")

    try:
        asyncio.run(update_loop(args.interval))
    except KeyboardInterrupt:
        print("\n  Stopped.")


if __name__ == "__main__":
    main()
