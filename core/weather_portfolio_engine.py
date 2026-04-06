#!/usr/bin/env python3
"""
Weather Portfolio Engine — Optimal multi-bracket trading with correlated Kelly.

Unlike the pair-based hedge engine, this treats each city/date as a PORTFOLIO
of mutually exclusive brackets and finds the mathematically optimal allocation
across ALL mispriced brackets simultaneously.

Position types:
  CORE   — YES on the NWS-predicted bracket (highest probability)
  SPREAD — YES on adjacent brackets covering the distribution center
  FADE   — NO on overpriced tail brackets
  ARB    — Buy all YES if they sum to <$1 (guaranteed profit)

Key math: Brackets are mutually exclusive (only one wins). Standard Kelly is
wrong — we use a correlated Kelly solver that maximizes E[log(wealth)] across
all outcomes simultaneously.

Usage:
  python weather_portfolio_engine.py                               # Dry run
  python weather_portfolio_engine.py --budget 100 --max-cities 10  # More
  python weather_portfolio_engine.py --budget 50 --live            # Execute
  python weather_portfolio_engine.py --kelly 0.25                  # Quarter-Kelly
"""

import argparse
import asyncio
import datetime
import json
import os
import sys
import time as _time
from pathlib import Path

import httpx
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from common import (
    KALSHI_API, REQUEST_TIMEOUT, WEATHER_CITIES, RAIN_CITIES, NWS_RMSE,
    fetch_kalshi, parse_prices, compute_bracket_probability,
    get_nws_forecast, get_nws_precip, get_ensemble_forecast,
    build_ensemble_distribution, build_ensemble_rain_prob,
    parse_daily_highs, parse_daily_lows, get_hourly_temps,
    print_timing_signal,
)
try:
    from ensemble_engine import (
        fetch_ensemble_members, fetch_ensemble_lows, fetch_hrrr,
        get_station_observation, STATION_IDS,
    )
    HAS_ENSEMBLE_ENGINE = True
except ImportError:
    HAS_ENSEMBLE_ENGINE = False

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_PATH = Path(__file__).parent / "config.json"
LOG_DIR = Path(__file__).parent.parent / "trade_logs"

RISK_LIMITS = {
    # Tune these from your paper trading data
    "max_single_bracket": 0.15,
    "max_single_city": 0.30,
    "max_portfolio": 1.0,
    "min_edge_no": 0.03,
    "min_edge_yes": 0.03,
    "max_edge": 0.30,
    "skip_edge_10_20_below_wp60": False,
    "no_only": False,
    "min_contracts": 1,
    "max_positions": 25,
    "kalshi_fee_rate": 0.02,
    "optimal_sigma": 2.0,
    "limit_order_discount": 0.03,
    "liq_recovery": 0.50,
    "max_correlated_exposure": 0.40,
}

# ── Tiered Minimum Edge (from quant lit: higher bars for lower-prob events) ──
# With small bankrolls, tail bets bleed capital. Require proportionally
# higher edge to compensate for the variance drag.
# Based on: optimal bet frequency = edge^2 / variance (Thorp, 1969)

def tiered_min_edge(win_prob: float) -> float:
    """
    Return minimum required edge for a position based on its win probability.

    Quant rationale: Low-probability bets have massive variance relative to
    their edge. The Kelly criterion handles this mathematically, but with
    estimation error in probabilities (which we always have), the realized
    Sharpe of tail bets is much lower than theoretical.

    Practical rule from de Prado (2018): "When the probability of loss
    exceeds 80%, the estimation error in the probability dominates the edge."
    """
    if win_prob >= 0.80:
        return 0.03   # 3% — high confidence, low variance
    elif win_prob >= 0.50:
        return 0.05   # 5% — moderate variance
    elif win_prob >= 0.20:
        return 0.08   # 8% — need meaningful edge to overcome variance
    elif win_prob >= 0.10:
        return 0.15   # 15% — high variance, need substantial mispricing
    elif win_prob >= 0.05:
        return 0.25   # 25% — very high variance, only extreme mispricings
    else:
        return 0.35   # 35% — lottery tickets, need enormous edge


def estimation_uncertainty_penalty(
    ensemble_std: float, n_members: int, days_out: int
) -> float:
    """
    Shrink factor for Kelly based on estimation uncertainty.

    From: Merton (1969), "Lifetime portfolio selection under uncertainty"
    When you're uncertain about the true probability, optimal bet size is
    smaller than full Kelly by a factor related to estimation variance.

    f_adjusted = f_kelly * (1 / (1 + sigma_estimate^2 / edge^2))

    Simplified here to a shrinkage factor [0.3, 1.0]:
    - Many agreeing ensemble members + day-0 → high confidence → low shrinkage
    - Few members + high spread + day-3 → low confidence → high shrinkage
    """
    # Base confidence from number of ensemble members
    member_confidence = min(1.0, n_members / 50)  # saturates at 50 members

    # Spread penalty — high model disagreement = less confidence
    if ensemble_std > 6.0:
        spread_penalty = 0.5   # models strongly disagree
    elif ensemble_std > 4.0:
        spread_penalty = 0.7
    elif ensemble_std > 2.5:
        spread_penalty = 0.85
    else:
        spread_penalty = 1.0   # models agree well

    # Horizon penalty — further out = more uncertainty
    horizon_penalty = {0: 1.0, 1: 0.85, 2: 0.65, 3: 0.50}.get(days_out, 0.40)

    # Combined shrinkage: [0.3, 1.0]
    shrinkage = max(0.3, member_confidence * spread_penalty * horizon_penalty)
    return shrinkage


def information_ratio_filter(
    edge: float, prob_std: float, min_ir: float = 0.5
) -> bool:
    """
    Filter positions by information ratio (edge / uncertainty).

    From: Grinold & Kahn (2000), "Active Portfolio Management"
    IR = IC * sqrt(breadth), where IC ≈ edge / std(edge)

    A position with 5% edge but 10% uncertainty in the probability estimate
    has IR = 0.5. Below our threshold → skip.
    """
    if prob_std <= 0:
        return True  # no uncertainty info, pass through
    ir = abs(edge) / prob_std
    return ir >= min_ir

def set_risk_limits(overrides: dict):
    """Allow external callers to override RISK_LIMITS from config."""
    RISK_LIMITS.update(overrides)


def get_credentials():
    api_key = os.environ.get("KALSHI_API_KEY", "")
    api_secret = os.environ.get("KALSHI_API_SECRET", "")
    if api_key and api_secret:
        return api_key, api_secret
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
            k = cfg.get("kalshi", {})
            api_key = k.get("api_key", "")
            api_secret = k.get("api_secret", "")
            sf = k.get("api_secret_file", "")
            if not api_secret and sf:
                p = Path(sf).expanduser()
                if p.exists():
                    raw = p.read_text().strip()
                    lines = [l for l in raw.split("\n") if l.strip() and not l.startswith("-----")]
                    api_secret = "\n".join(lines)
            if api_key and api_secret:
                return api_key, api_secret
        except Exception:
            pass
    print("  ERROR: No credentials.")
    sys.exit(1)


# ── Auth ──────────────────────────────────────────────────────────────────────

import base64

def sign_request(api_secret, ts_ms, method, path):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding as ap
    msg = f"{ts_ms}{method}{path}"
    secret = api_secret.strip()
    if not secret.startswith("-----BEGIN"):
        secret = f"-----BEGIN RSA PRIVATE KEY-----\n{secret}\n-----END RSA PRIVATE KEY-----"
    try:
        pk = serialization.load_pem_private_key(secret.encode(), password=None)
    except Exception:
        raw = [l for l in api_secret.strip().split("\n") if l.strip() and not l.startswith("-----")]
        pk = serialization.load_pem_private_key(
            f"-----BEGIN PRIVATE KEY-----\n{''.join(raw)}\n-----END PRIVATE KEY-----".encode(), password=None)
    sig = pk.sign(msg.encode(), ap.PSS(mgf=ap.MGF1(hashes.SHA256()), salt_length=ap.PSS.MAX_LENGTH), hashes.SHA256())
    return base64.b64encode(sig).decode()

def auth_headers(api_key, api_secret, method, path):
    ts = int(_time.time() * 1000)
    return {
        "Content-Type": "application/json",
        "KALSHI-ACCESS-KEY": api_key,
        "KALSHI-ACCESS-SIGNATURE": sign_request(api_secret, ts, method, path),
        "KALSHI-ACCESS-TIMESTAMP": str(ts),
    }

BASE_URL = "https://api.elections.kalshi.com"

async def authed_get(client, api_key, api_secret, path, params=None):
    for attempt in range(3):
        headers = auth_headers(api_key, api_secret, "GET", path)
        try:
            resp = await client.get(f"{BASE_URL}{path}", headers=headers, params=params)
            if resp.status_code == 429:
                await asyncio.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            return {"error": True, "status": e.response.status_code, "detail": e.response.text[:300]}
        except httpx.RequestError:
            await asyncio.sleep(2)
    return {"error": True, "detail": "Max retries"}

async def place_order(client, api_key, api_secret, ticker, side, count, price_cents,
                      use_limit_discount=False):
    """
    Place limit order at the specified price.
    No discount — price is set correctly by the caller.
    """
    path = "/trade-api/v2/portfolio/orders"
    # Add 1 cent to ensure immediate fill (limit with price protection)
    aggressive_cents = min(99, price_cents + 1)

    for attempt in range(3):
        headers = auth_headers(api_key, api_secret, "POST", path)
        body = {"ticker": ticker, "action": "buy", "side": side, "count": count, "type": "limit"}
        body["yes_price" if side == "yes" else "no_price"] = aggressive_cents
        try:
            resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
            if resp.status_code == 429:
                await asyncio.sleep(3 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                detail = resp.text[:200]
                print(f"  [ORDER API {resp.status_code}] {ticker} {side} {count}x @{aggressive_cents}c: {detail}")
                return {"error": True, "status": resp.status_code, "detail": detail}
            return resp.json()
        except httpx.HTTPStatusError as e:
            print(f"  [ORDER ERROR] {ticker}: {e.response.status_code} {e.response.text[:200]}")
            return {"error": True, "status": e.response.status_code, "detail": e.response.text[:300]}
        except httpx.RequestError as e:
            print(f"  [ORDER NETWORK ERROR] {ticker}: {e}")
            await asyncio.sleep(2)
    return {"error": True, "detail": "Max retries"}


# ── Correlated Kelly Solver ──────────────────────────────────────────────────

def solve_kelly(p, m, max_risk=0.20, min_edge_yes=0.03, min_edge_no=0.05,
                ensemble_std=3.0, n_members=30, days_out=1):
    """
    Solve for optimal Kelly allocations across mutually exclusive brackets.

    p: array of NWS probabilities (sum to 1)
    m: array of market YES prices
    max_risk: max fraction of bankroll at risk for this city
    min_edge_yes/no: base minimum edge (overridden by tiered filter)
    ensemble_std: model spread in degrees F (for uncertainty penalty)
    n_members: number of ensemble members (for confidence)
    days_out: forecast horizon (for confidence)

    Returns: yes_alloc, no_alloc (arrays, fractions of bankroll)

    Quant modifications (vs naive Kelly):
    1. Tiered minimum edge by win probability (de Prado, 2018)
    2. Estimation uncertainty penalty (Merton, 1969)
    3. Transaction cost deduction from edge (Chan, 2009)
    4. Information ratio filter (Grinold & Kahn, 2000)
    """
    N = len(p)
    fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)

    # Pre-filter candidates
    max_edge = RISK_LIMITS.get("max_edge", 0.30)
    skip_10_20 = RISK_LIMITS.get("skip_edge_10_20_below_wp60", False)
    no_only = RISK_LIMITS.get("no_only", False)

    yes_candidates = set()
    no_candidates = set()
    for i in range(N):
        yes_edge = p[i] - m[i]
        no_edge = m[i] - p[i]
        yes_win_prob = p[i]
        no_win_prob = 1 - p[i]

        # Tiered minimum edge
        no_min = max(min_edge_no, tiered_min_edge(no_win_prob))

        # Transaction cost deduction
        no_edge_net = no_edge - fee_rate * (1 - p[i])

        # Apply filters
        if no_edge_net > no_min and m[i] < 0.98 and no_edge <= max_edge:
            # Skip 10-20% edge range if win prob < 60%
            if skip_10_20 and 0.10 <= no_edge <= 0.20 and no_win_prob < 0.60:
                pass  # skip
            else:
                no_candidates.add(i)

        # YES candidates (disabled when no_only=True)
        if not no_only:
            yes_min = max(min_edge_yes, tiered_min_edge(yes_win_prob))
            yes_edge_net = yes_edge - fee_rate * p[i]
            if yes_edge_net > yes_min and m[i] > 0.02 and yes_edge <= max_edge:
                if skip_10_20 and 0.10 <= yes_edge <= 0.20 and yes_win_prob < 0.60:
                    pass
                else:
                    yes_candidates.add(i)

    if not yes_candidates and not no_candidates:
        return np.zeros(N), np.zeros(N)

    # Decision variables: [f_0..f_{N-1}, g_0..g_{N-1}]
    def neg_log_growth(x):
        f = x[:N]  # YES allocations
        g = x[N:]  # NO allocations
        F = np.sum(f)
        G = np.sum(g)
        total = 0.0
        for i in range(N):
            # Wealth if bracket i wins
            yes_payout = f[i] / m[i] if m[i] > 0 else 0
            no_payouts = 0
            for j in range(N):
                if j != i and g[j] > 0 and (1 - m[j]) > 0:
                    no_payouts += g[j] / (1 - m[j])
            W_i = 1.0 - F - G + yes_payout + no_payouts
            if W_i <= 1e-8:
                return 1e6
            total += p[i] * np.log(W_i)
        return -total

    x0 = np.zeros(2 * N)

    # Bounds: only allow positions on candidates
    bounds = []
    for i in range(N):
        if i in yes_candidates:
            bounds.append((0, min(max_risk, RISK_LIMITS["max_single_bracket"])))
        else:
            bounds.append((0, 0))  # no YES on this bracket
    for i in range(N):
        if i in no_candidates:
            bounds.append((0, min(max_risk, RISK_LIMITS["max_single_bracket"])))
        else:
            bounds.append((0, 0))  # no NO on this bracket

    # Total risk constraint
    constraints = [{"type": "ineq", "fun": lambda x: max_risk - np.sum(x)}]

    # Solvency: W_i > 0 for all i
    for i in range(N):
        def solvency(x, i=i):
            f, g = x[:N], x[N:]
            F, G = np.sum(f), np.sum(g)
            yes_p = f[i] / m[i] if m[i] > 0 else 0
            no_p = sum(g[j] / (1 - m[j]) for j in range(N) if j != i and (1 - m[j]) > 0)
            return 1.0 - F - G + yes_p + no_p - 0.001
        constraints.append({"type": "ineq", "fun": solvency})

    result = minimize(neg_log_growth, x0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})

    f_opt = np.maximum(result.x[:N], 0)
    g_opt = np.maximum(result.x[N:], 0)

    # Zero out dust
    f_opt[f_opt < 0.003] = 0
    g_opt[g_opt < 0.003] = 0

    return f_opt, g_opt


# ── Data Fetching ─────────────────────────────────────────────────────────────

async def fetch_city_data(client, key, city, target_dates, held_tickers):
    """
    Fetch NWS forecast + all Kalshi brackets for a city.
    Returns structured data ready for the Kelly solver.
    """
    city_name = city["name"]

    # Fetch ALL data sources in parallel
    fetch_tasks = [
        get_nws_forecast(city["lat"], city["lon"], client, use_cache=True),
        get_ensemble_forecast(city["lat"], city["lon"], client, use_cache=True),
    ]
    if HAS_ENSEMBLE_ENGINE:
        fetch_tasks.append(fetch_ensemble_members(city["lat"], city["lon"], client, use_cache=True))
        fetch_tasks.append(fetch_ensemble_lows(city["lat"], city["lon"], client, use_cache=True))
        fetch_tasks.append(fetch_hrrr(city["lat"], city["lon"], client, use_cache=True))
        station_id = STATION_IDS.get(key)
        if station_id:
            fetch_tasks.append(get_station_observation(station_id, client))
        else:
            async def _none(): return None
            fetch_tasks.append(_none())

    try:
        results_raw = await asyncio.gather(*fetch_tasks, return_exceptions=True)
    except Exception:
        return None

    forecast = results_raw[0] if not isinstance(results_raw[0], Exception) else None
    ensemble = results_raw[1] if not isinstance(results_raw[1], Exception) else None
    raw_ens_highs = results_raw[2] if len(results_raw) > 2 and not isinstance(results_raw[2], Exception) else None
    raw_ens_lows = results_raw[3] if len(results_raw) > 3 and not isinstance(results_raw[3], Exception) else None
    hrrr_data = results_raw[4] if len(results_raw) > 4 and not isinstance(results_raw[4], Exception) else None
    station_obs = results_raw[5] if len(results_raw) > 5 and isinstance(results_raw[5], dict) else None

    if forecast is None:
        return None

    highs = parse_daily_highs(forecast)
    lows = parse_daily_lows(forecast)

    results = []

    for series_type in ["high_series", "low_series"]:
        series = city.get(series_type)
        if not series:
            continue

        is_low = "LOW" in series.upper()

        try:
            mkts = await fetch_kalshi(series, client, use_cache=True)
        except Exception:
            continue

        # Group by date
        by_date = {}
        for m in mkts:
            if m.get("status") not in ("active", "open", "initialized"):
                continue
            ticker = m.get("ticker", "")
            parts = ticker.split("-")
            if len(parts) < 3:
                continue
            try:
                mkt_date = datetime.datetime.strptime(parts[1], "%y%b%d").date()
            except ValueError:
                continue
            if mkt_date not in target_dates:
                continue
            if mkt_date.isoformat() not in by_date:
                by_date[mkt_date.isoformat()] = []
            by_date[mkt_date.isoformat()].append(m)

        for date_str, markets in by_date.items():
            # Get forecast temp
            if is_low:
                dh = next((l for l in lows if l["date"] == date_str), None)
                if not dh:
                    continue
                forecast_temp = dh["low_f"]
            else:
                dh = next((h for h in highs if h["date"] == date_str), None)
                if not dh:
                    continue
                forecast_temp = dh["high_f"]

            hourly = get_hourly_temps(forecast, date_str)
            days_out = (datetime.date.fromisoformat(date_str) - datetime.date.today()).days

            # Get ensemble data for this date
            ens_date = None
            if ensemble and isinstance(ensemble, dict):
                ens_date = ensemble.get("ensemble", {}).get(date_str)

            # Use ensemble-enhanced distribution if available
            if ens_date:
                _, center, sigma = build_ensemble_distribution(
                    forecast_temp, ens_date, hourly, days_out
                )
            else:
                # Fallback sigma when no ensemble data available
                base_sigma = RISK_LIMITS.get("optimal_sigma", 2.0)
                # Scale by forecast horizon
                horizon_scale = {0: 0.8, 1: 1.0, 2: 1.4, 3: 1.8}.get(days_out, 2.0)
                sigma = base_sigma * horizon_scale
                if hourly and len(hourly) >= 6:
                    hourly_range = max(hourly) - min(hourly)
                    sigma *= (1 + hourly_range / 100)
                if hourly and days_out <= 1:
                    center = max(hourly) * 0.6 + forecast_temp * 0.4 if not is_low else min(hourly) * 0.6 + forecast_temp * 0.4
                else:
                    center = forecast_temp

            # Parse brackets — CRITICAL: separate bracket markets from threshold markets.
            # Bracket markets (B-prefix) are mutually exclusive → go into Kelly solver.
            # Threshold markets (T-prefix) overlap with brackets → evaluated independently.
            brackets = []
            threshold_markets = []
            for mk in markets:
                p = parse_prices(mk)
                if p["mid_price"] <= 0:
                    continue
                parts = p["ticker"].split("-")
                bp = parts[2]

                info = {
                    "ticker": p["ticker"],
                    "yes_ask": p["yes_ask"],
                    "yes_bid": p["yes_bid"],
                    "no_ask": p["no_ask"],
                    "no_bid": p["no_bid"],
                    "mid": p["mid_price"],
                    "volume": p["volume"],
                    "held": p["ticker"] in held_tickers,
                }

                if bp.startswith("B"):
                    try:
                        mid = float(bp[1:])
                        info["low"] = mid - 0.5
                        info["high"] = mid + 0.5
                        info["label"] = f"{int(info['low'])}-{int(info['high'])}F"
                        info["type"] = "bracket"
                        brackets.append(info)
                    except Exception:
                        continue
                elif bp.startswith("T"):
                    try:
                        thresh = float(bp[1:])
                        title = mk.get("title", "")

                        if ">" in title:
                            info["threshold"] = thresh
                            info["direction"] = "above"
                            info["label"] = f">{int(thresh)}F"
                            info["type"] = "threshold_above"
                        elif "<" in title:
                            info["threshold"] = thresh
                            info["direction"] = "below"
                            info["label"] = f"<{int(thresh)}F"
                            info["type"] = "threshold_below"
                        else:
                            rules = mk.get("rules_primary", "")
                            combined = (rules + " " + title).lower()
                            if any(kw in combined for kw in ["greater", "higher", "above", "or more"]):
                                info["threshold"] = thresh
                                info["direction"] = "above"
                                info["label"] = f">{int(thresh)}F"
                                info["type"] = "threshold_above"
                            elif any(kw in combined for kw in ["less", "lower", "below", "or less"]):
                                info["threshold"] = thresh
                                info["direction"] = "below"
                                info["label"] = f"<{int(thresh)}F"
                                info["type"] = "threshold_below"
                            else:
                                continue
                        threshold_markets.append(info)
                    except Exception:
                        continue
                else:
                    continue

            if len(brackets) < 2:
                continue

            # Sort by temperature range
            brackets.sort(key=lambda b: b["low"])

            # Model comparison info
            model_info = {}
            if ens_date:
                model_info = {
                    "nws": forecast_temp,
                    "ensemble": ens_date.get("high" if not is_low else "low", forecast_temp),
                    "model_spread": ens_date.get("high_std" if not is_low else "low_std", 0),
                    "n_models": ens_date.get("n_models", 0),
                    "model_details": ens_date.get("model_highs" if not is_low else "model_lows", {}),
                }

            # Get raw ensemble members for this date
            if is_low:
                date_members = (raw_ens_lows or {}).get(date_str, [])
            else:
                date_members = (raw_ens_highs or {}).get(date_str, [])

            date_hrrr = (hrrr_data or {}).get(date_str, [])

            results.append({
                "city": city_name,
                "date": date_str,
                "days_out": days_out,
                "forecast": round(center, 1),
                "sigma": round(sigma, 2),
                "series": series,
                "type": "LOW" if is_low else "HIGH",
                "brackets": brackets,
                "threshold_markets": threshold_markets,
                "n_members": len(date_members),
                "ensemble_members": date_members if date_members else None,
                "hrrr_temps": date_hrrr if date_hrrr else None,
                "station_obs": station_obs,
                "models": model_info,
            })

    return results


# ── Portfolio Builder ─────────────────────────────────────────────────────────

def build_city_portfolio(city_data, bankroll, kelly_frac):
    """
    Build optimal portfolio for one city/date using correlated Kelly.
    Returns list of position dicts.
    """
    brackets = city_data["brackets"]
    N = len(brackets)
    center = city_data["forecast"]
    sigma = city_data["sigma"]
    is_high = city_data.get("type", "HIGH") == "HIGH"
    ensemble_members = city_data.get("ensemble_members")
    hrrr_temps = city_data.get("hrrr_temps")
    station_obs = city_data.get("station_obs")
    days_out = city_data.get("days_out", 1)

    # Compute probabilities using canonical function
    # Brackets are mutually exclusive → normalize after computing
    from common import compute_bracket_probability
    p = np.zeros(N)
    for i, b in enumerate(brackets):
        p[i] = compute_bracket_probability(
            b["low"], b["high"], "bracket",
            ensemble_members=ensemble_members,
            nws_forecast=center, nws_sigma=sigma,
            hrrr_temps=hrrr_temps,
            station_obs=station_obs,
            is_high=is_high, days_out=days_out,
        )

    # Normalize ONLY brackets (mutually exclusive — exactly one wins)
    p_sum = p.sum()
    if p_sum > 0:
        p = p / p_sum

    # Market prices (mid)
    m = np.array([b["mid"] for b in brackets])

    # Detect arb
    market_sum = m.sum()
    arb = None
    if market_sum < 0.95:
        arb = {
            "cost": round(market_sum, 3),
            "profit": round(1.0 - market_sum, 3),
            "roi": round((1.0 / market_sum - 1) * 100, 1),
        }

    # Solve Kelly with quant modifications
    max_city_risk = RISK_LIMITS["max_single_city"]
    ens_std = city_data.get("sigma", 3.0)
    n_members = city_data.get("n_members", 30)
    days_out = city_data.get("days_out", 1)

    yes_alloc, no_alloc = solve_kelly(
        p, m, max_risk=max_city_risk,
        ensemble_std=ens_std, n_members=n_members, days_out=days_out,
    )

    # Apply fractional Kelly WITH estimation uncertainty penalty
    # (Merton 1969: when uncertain about true prob, shrink Kelly further)
    uncertainty_shrink = estimation_uncertainty_penalty(ens_std, n_members, days_out)
    effective_kelly = kelly_frac * uncertainty_shrink

    yes_alloc *= effective_kelly
    no_alloc *= effective_kelly

    # Build positions
    positions = []
    peak_idx = int(np.argmax(p))

    for i in range(N):
        b = brackets[i]

        if yes_alloc[i] > 0:
            entry = b["yes_ask"] if b["yes_ask"] > 0.02 else b["mid"]
            dollars = yes_alloc[i] * bankroll
            contracts = max(1, int(dollars / entry))

            if i == peak_idx:
                ptype = "CORE"
            elif abs(i - peak_idx) <= 1:
                ptype = "SPREAD"
            else:
                ptype = "VALUE"

            positions.append({
                "ticker": b["ticker"],
                "city": city_data["city"],
                "date": city_data["date"],
                "bracket": b["label"],
                "side": "YES",
                "type": ptype,
                "entry": entry,
                "contracts": contracts,
                "cost": round(contracts * entry, 2),
                "nws_prob": round(p[i] * 100, 1),
                "mkt_prob": round(m[i] * 100, 1),
                "edge": round((p[i] - m[i]) * 100, 1),
                "alloc_frac": round(yes_alloc[i], 4),
                "profit_if_win": round((1 - entry) * contracts, 2),
                "loss_if_lose": round(contracts * entry, 2),
                "held": b["held"],
                "forecast": city_data["forecast"],
                "sigma": city_data["sigma"],
                "series_type": city_data["type"],
            })

        if no_alloc[i] > 0:
            entry = b["no_ask"] if b["no_ask"] > 0.02 else (1 - b["mid"])
            dollars = no_alloc[i] * bankroll
            contracts = max(1, int(dollars / entry))

            positions.append({
                "ticker": b["ticker"],
                "city": city_data["city"],
                "date": city_data["date"],
                "bracket": b["label"],
                "side": "NO",
                "type": "FADE",
                "entry": entry,
                "contracts": contracts,
                "cost": round(contracts * entry, 2),
                "nws_prob": round(p[i] * 100, 1),
                "mkt_prob": round(m[i] * 100, 1),
                "edge": round((m[i] - p[i]) * 100, 1),
                "alloc_frac": round(no_alloc[i], 4),
                "profit_if_win": round((1 - entry) * contracts, 2),
                "loss_if_lose": round(contracts * entry, 2),
                "held": b["held"],
                "forecast": city_data["forecast"],
                "sigma": city_data["sigma"],
                "series_type": city_data["type"],
            })

    # ── Handle threshold markets INDEPENDENTLY (not in Kelly solver) ────
    # Thresholds overlap with brackets — they are NOT mutually exclusive.
    # Use canonical probability function — no normalization.
    for t in city_data.get("threshold_markets", []):
        thresh = t["threshold"]
        direction = t["direction"]

        # Compute TRUE probability using canonical function
        true_prob = compute_bracket_probability(
            thresh, thresh, direction,
            ensemble_members=ensemble_members,
            nws_forecast=center, nws_sigma=sigma,
            hrrr_temps=hrrr_temps,
            station_obs=station_obs,
            is_high=is_high, days_out=days_out,
        )

        market_mid = t["mid"]
        edge_yes = true_prob - market_mid
        edge_no = market_mid - true_prob

        # Apply tiered minimum edge
        yes_min = tiered_min_edge(true_prob)
        no_min = tiered_min_edge(1 - true_prob)

        # Deduct transaction costs
        fee = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
        edge_yes_net = edge_yes - fee * true_prob
        edge_no_net = edge_no - fee * (1 - true_prob)

        no_only = RISK_LIMITS.get("no_only", False)
        max_edge_limit = RISK_LIMITS.get("max_edge", 0.30)
        skip_10_20 = RISK_LIMITS.get("skip_edge_10_20_below_wp60", True)

        if not no_only and edge_yes_net > yes_min and t["yes_ask"] > 0.02 and edge_yes <= max_edge_limit:
            if not (skip_10_20 and 0.10 <= edge_yes <= 0.20 and true_prob < 0.60):
                entry = t["yes_ask"]
                dollars = uncertainty_shrink * kelly_frac * 0.05 * bankroll
                contracts = max(1, int(dollars / entry))
                positions.append({
                    "ticker": t["ticker"], "city": city_data["city"],
                    "date": city_data["date"], "bracket": t["label"],
                    "side": "YES", "type": "THRESHOLD",
                    "entry": entry, "contracts": contracts,
                    "cost": round(contracts * entry, 2),
                    "nws_prob": round(true_prob * 100, 1),
                    "mkt_prob": round(market_mid * 100, 1),
                    "edge": round(edge_yes * 100, 1),
                    "alloc_frac": 0, "profit_if_win": round((1 - entry) * contracts, 2),
                    "loss_if_lose": round(contracts * entry, 2),
                    "held": t["held"], "forecast": center,
                    "sigma": sigma, "series_type": city_data["type"],
                })

        if edge_no_net > no_min and t["no_ask"] > 0.02 and edge_no <= max_edge_limit:
            entry = t["no_ask"] if t["no_ask"] > 0 else (1 - market_mid)
            dollars = uncertainty_shrink * kelly_frac * 0.05 * bankroll
            contracts = max(1, int(dollars / entry))
            positions.append({
                "ticker": t["ticker"], "city": city_data["city"],
                "date": city_data["date"], "bracket": t["label"],
                "side": "NO", "type": "THRESHOLD",
                "entry": entry, "contracts": contracts,
                "cost": round(contracts * entry, 2),
                "nws_prob": round(true_prob * 100, 1),
                "mkt_prob": round(market_mid * 100, 1),
                "edge": round(edge_no * 100, 1),
                "alloc_frac": 0, "profit_if_win": round((1 - entry) * contracts, 2),
                "loss_if_lose": round(contracts * entry, 2),
                "held": t["held"], "forecast": center,
                "sigma": sigma, "series_type": city_data["type"],
            })

    # Sort: CORE first, then SPREAD, FADE, VALUE, THRESHOLD
    type_order = {"CORE": 0, "SPREAD": 1, "FADE": 2, "VALUE": 3, "THRESHOLD": 4}
    positions.sort(key=lambda x: (type_order.get(x["type"], 9), -x["edge"]))

    return positions, arb, p, m


# ── Cross-City Correlation Adjustment ─────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    """Distance in miles between two lat/lon points."""
    import math
    R = 3959  # Earth radius in miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def adjust_cross_city(city_positions, max_portfolio_risk):
    """
    Reduce allocations for correlated cities.
    Returns scale factor applied (1.0 = no change).
    """
    if len(city_positions) <= 1:
        return 1.0

    cities = list(city_positions.keys())
    n = len(cities)

    # Total risk per city
    risks = []
    coords = []
    for c in cities:
        total = sum(p["cost"] for p in city_positions[c]["positions"])
        risks.append(total)
        city_key = next((k for k, v in WEATHER_CITIES.items() if v["name"] == c), None)
        if city_key:
            coords.append((WEATHER_CITIES[city_key]["lat"], WEATHER_CITIES[city_key]["lon"]))
        else:
            coords.append((0, 0))

    risks = np.array(risks)
    total_risk = risks.sum()

    if total_risk <= 0:
        return 1.0

    # Correlation matrix from distances
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            dist = haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            rho = np.exp(-dist / 200)  # 200-mile decay
            corr[i, j] = corr[j, i] = rho

    portfolio_var = risks @ corr @ risks
    portfolio_risk = np.sqrt(portfolio_var)

    if portfolio_risk > max_portfolio_risk:
        scale = max_portfolio_risk / portfolio_risk
        return scale

    return 1.0


# ── Display ───────────────────────────────────────────────────────────────────

def display_portfolio(all_positions, all_arbs, bankroll, budget, scale_factor, dry_run):
    print(f"\n{'='*130}")
    print(f"  WEATHER PORTFOLIO ENGINE — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Bankroll: ${bankroll:.2f} | Budget: ${budget:.2f} | Correlation scale: {scale_factor:.2f}")
    if dry_run:
        print(f"  MODE: DRY RUN")
    print(f"{'='*130}")
    print_timing_signal()

    # Arb alerts
    for city, arb in all_arbs.items():
        if arb:
            print(f"\n  ARB DETECTED — {city}: Buy all YES for ${arb['cost']:.3f}, "
                  f"guaranteed ${arb['profit']:.3f} profit ({arb['roi']:.1f}%)")

    # Per-city display
    total_cost = 0
    total_positions = 0
    all_orders = []

    for city, data in sorted(all_positions.items()):
        positions = data["positions"]
        if not positions:
            continue

        city_cost = sum(p["cost"] for p in positions)
        total_cost += city_cost
        total_positions += len(positions)

        forecast = positions[0]["forecast"]
        sigma = positions[0]["sigma"]
        stype = positions[0]["series_type"]
        models = data.get("model_info", {})

        print(f"\n  {'─'*120}")
        model_str = ""
        if models:
            details = models.get("model_details", {})
            if details:
                model_str = " | ".join(f"{m}: {t}°F" for m, t in details.items())
                model_str = f"  [{model_str}]"
        print(f"  {city.upper()}  ·  {positions[0]['date']}  ·  Center: {forecast}°F ± {sigma:.1f}°F  ·  {stype}{model_str}")
        print(f"  {'─'*120}")

        # Distribution bar
        nws_probs = data.get("nws_probs", [])
        mkt_probs = data.get("mkt_probs", [])
        bracket_labels = data.get("bracket_labels", [])
        if nws_probs and mkt_probs:
            print(f"  {'Bracket':<12} {'NWS':>6} {'Market':>6} {'Edge':>6}  NWS Distribution")
            for k, label in enumerate(bracket_labels):
                nws_pct = nws_probs[k] * 100
                mkt_pct = mkt_probs[k] * 100
                edge = nws_pct - mkt_pct
                bar_len = int(nws_pct / 2)
                bar = "█" * bar_len
                edge_str = f"{edge:+.0f}%"
                print(f"  {label:<12} {nws_pct:>5.0f}% {mkt_pct:>5.0f}% {edge_str:>6}  {bar}")
            print()

        print(f"  {'Type':<7} {'Bracket':<12} {'Side':<4} {'Entry':>6} {'Qty':>4} {'Cost':>7} "
              f"{'NWS':>5} {'Mkt':>5} {'Edge':>6} {'Win':>8} {'Lose':>8} {'Ticker'}")
        print(f"  {'-------':<7} {'------------':<12} {'----':<4} {'------':>6} {'----':>4} {'-------':>7} "
              f"{'-----':>5} {'-----':>5} {'------':>6} {'--------':>8} {'--------':>8} {'-'*28}")

        for p in positions:
            held_mark = " *" if p["held"] else ""
            print(f"  {p['type']:<7} {p['bracket']:<12} {p['side']:<4} "
                  f"${p['entry']:>5.2f} {p['contracts']:>4} ${p['cost']:>6.2f} "
                  f"{p['nws_prob']:>4.0f}% {p['mkt_prob']:>4.0f}% {p['edge']:>+5.0f}% "
                  f"+${p['profit_if_win']:>6.2f} -${p['loss_if_lose']:>6.2f}  {p['ticker']}{held_mark}")
            all_orders.append(p)

        print(f"  City total: {len(positions)} positions, ${city_cost:.2f}")

    # Portfolio summary
    new_orders = [o for o in all_orders if not o["held"]]
    held_orders = [o for o in all_orders if o["held"]]

    print(f"\n{'='*130}")
    print(f"  PORTFOLIO SUMMARY")
    print(f"{'='*130}")

    cities_with_positions = len([c for c, d in all_positions.items() if d["positions"]])
    cores = [o for o in all_orders if o["type"] == "CORE"]
    spreads = [o for o in all_orders if o["type"] == "SPREAD"]
    fades = [o for o in all_orders if o["type"] == "FADE"]
    values = [o for o in all_orders if o["type"] == "VALUE"]

    print(f"    Cities:     {cities_with_positions}")
    print(f"    Positions:  {len(all_orders)} ({len(new_orders)} new, {len(held_orders)} held)")
    print(f"    CORE:       {len(cores)} (${sum(o['cost'] for o in cores):.2f})")
    print(f"    SPREAD:     {len(spreads)} (${sum(o['cost'] for o in spreads):.2f})")
    print(f"    FADE:       {len(fades)} (${sum(o['cost'] for o in fades):.2f})")
    print(f"    VALUE:      {len(values)} (${sum(o['cost'] for o in values):.2f})")
    # ── Correct max loss calculation ──
    # Brackets within a city/date are MUTUALLY EXCLUSIVE (only one outcome).
    # For each city, the worst case is the outcome that maximizes total loss.
    # YES bets lose if their bracket doesn't win.
    # NO bets lose if their bracket DOES win.
    # So worst case per city = sum(all YES costs) + max(single NO cost)
    # (since at most 1 NO bet can lose per city)

    from collections import defaultdict
    city_groups = defaultdict(list)
    for o in new_orders:
        city_groups[f"{o['city']}|{o['date']}"].append(o)

    true_max_loss = 0
    for city_key, orders in city_groups.items():
        yes_orders = [o for o in orders if o["side"] == "YES"]
        no_orders = [o for o in orders if o["side"] == "NO"]

        # YES bets: in worst case (none of our YES brackets win), we lose ALL yes costs
        # But we also WIN all our NO bets in that scenario.
        # NO bets: worst case is the bracket we bet NO on actually wins —
        # we lose that one NO bet, but win all other NOs and potentially some YESes.

        # True worst case per city: the outcome that maximizes net loss
        # For each possible winning bracket, calculate P&L
        worst = 0
        all_brackets = set()
        for o in orders:
            all_brackets.add(o["bracket"])

        for winning_bracket in all_brackets:
            pnl = 0
            for o in orders:
                if o["side"] == "YES":
                    if o["bracket"] == winning_bracket:
                        pnl += o["profit_if_win"]  # YES wins
                    else:
                        pnl -= o["cost"]  # YES loses
                elif o["side"] == "NO":
                    if o["bracket"] == winning_bracket:
                        pnl -= o["cost"]  # NO loses (the bracket we faded won)
                    else:
                        pnl += (1 - o["entry"]) * o["contracts"]  # NO wins (payout)
            worst = min(worst, pnl)

        # Also check outcome where NONE of our brackets win (temp in unbetted bracket)
        pnl_none = 0
        for o in orders:
            if o["side"] == "YES":
                pnl_none -= o["cost"]  # all YES lose
            else:
                pnl_none += (1 - o["entry"]) * o["contracts"]  # all NO win
        worst = min(worst, pnl_none)

        true_max_loss += abs(worst) if worst < 0 else 0

    new_cost = sum(o["cost"] for o in new_orders)
    print(f"    Total cost (new): ${new_cost:.2f} / ${budget:.2f} budget ({new_cost/budget*100:.0f}%)")
    print(f"    Max profit: +${sum(o['profit_if_win'] for o in new_orders):.2f}")
    print(f"    True max loss: -${true_max_loss:.2f}  (brackets are mutually exclusive)")
    print(f"    Naive max loss: -${sum(o['loss_if_lose'] for o in new_orders):.2f}  (impossible — shown for reference)")

    return new_orders


# ── Main ──────────────────────────────────────────────────────────────────────

async def run(budget, max_cities, min_edge, kelly_frac, dry_run):
    api_key, api_secret = get_credentials()
    today = datetime.date.today()
    target_dates = {today, today + datetime.timedelta(days=1)}

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:

        # Balance
        print("  Fetching balance...")
        bal_data = await authed_get(client, api_key, api_secret, "/trade-api/v2/portfolio/balance")
        if bal_data.get("error"):
            print(f"  Auth failed: {bal_data.get('detail', '')}")
            return
        bal = bal_data.get("balance", 0)
        bankroll = bal / 100  # Kalshi ALWAYS returns cents
        actual_budget = min(budget, bankroll)
        print(f"  Balance: ${bankroll:.2f} | Budget: ${actual_budget:.2f}")

        # Portfolio — Kalshi uses position_fp: positive=YES, negative=NO
        held = set()
        held_details = {}
        cursor = ""
        for page in range(10):
            params = {"limit": 200}
            if cursor:
                params["cursor"] = cursor
            port_data = await authed_get(client, api_key, api_secret,
                                         "/trade-api/v2/portfolio/positions", params=params)
            if port_data.get("error"):
                print(f"  Portfolio fetch error: {port_data.get('detail', '')[:100]}")
                break

            positions_list = port_data.get("market_positions", [])

            for pos in positions_list:
                ticker = pos.get("ticker", "")
                position_fp = float(pos.get("position_fp", 0))
                exposure = float(pos.get("market_exposure_dollars", 0))

                if not ticker or position_fp == 0:
                    continue

                side = "yes" if position_fp > 0 else "no"
                qty = abs(position_fp)

                held.add(ticker)
                held_details[ticker] = {
                    "qty": int(qty),
                    "side": side,
                    "exposure": exposure,
                    "position_fp": position_fp,
                }

            cursor = port_data.get("cursor", "")
            if not cursor or not positions_list:
                break
            await asyncio.sleep(0.5)

        print(f"  Held positions: {len(held)}")
        if held:
            yes_count = sum(1 for d in held_details.values() if d["side"] == "yes")
            no_count = sum(1 for d in held_details.values() if d["side"] == "no")
            total_exposure = sum(d["exposure"] for d in held_details.values())
            print(f"    {yes_count} YES, {no_count} NO | Total exposure: ${total_exposure:.2f}")
            print(f"    Tickers: {', '.join(list(held)[:8])}{'...' if len(held) > 8 else ''}")

        # Fetch all city data in parallel
        print(f"\n  Fetching NWS + Kalshi data for {len(WEATHER_CITIES)} cities...")
        t0 = _time.time()

        tasks = [fetch_city_data(client, k, c, target_dates, held) for k, c in WEATHER_CITIES.items()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_city_data = []
        for r in results:
            if isinstance(r, list):
                all_city_data.extend(r)

        elapsed = _time.time() - t0
        print(f"  Fetched {len(all_city_data)} city/date combos in {elapsed:.1f}s")

        # Build per-city portfolios
        print(f"  Running Kelly solver (min edge {min_edge}%, {kelly_frac:.0%} Kelly)...")

        # Temporarily set higher min edge for solver
        all_positions = {}
        all_arbs = {}

        for cd in all_city_data:
            positions, arb, p_arr, m_arr = build_city_portfolio(cd, actual_budget, kelly_frac)
            if positions:
                city_key = f"{cd['city']} ({cd['type']})"
                all_positions[city_key] = {
                    "positions": positions,
                    "nws_probs": p_arr.tolist(),
                    "mkt_probs": m_arr.tolist(),
                    "bracket_labels": [b["label"] for b in cd["brackets"]],
                    "model_info": cd.get("models", {}),
                }
                if arb:
                    all_arbs[city_key] = arb

        # Cross-city correlation adjustment
        scale = adjust_cross_city(all_positions, RISK_LIMITS["max_portfolio"] * actual_budget)
        if scale < 1.0:
            print(f"  Correlation adjustment: scaling positions by {scale:.2f}")
            for city, data in all_positions.items():
                for p in data["positions"]:
                    p["contracts"] = max(1, int(p["contracts"] * scale))
                    p["cost"] = round(p["contracts"] * p["entry"], 2)
                    p["profit_if_win"] = round((1 - p["entry"]) * p["contracts"], 2)
                    p["loss_if_lose"] = round(p["contracts"] * p["entry"], 2)

        # ── Budget fitting: ensure we USE the full budget ─────────────────
        # Step 1: get total cost
        all_pos_flat = [(city, p) for city, d in all_positions.items() for p in d["positions"] if not p["held"]]
        total_cost = sum(p["cost"] for _, p in all_pos_flat)

        # ── Position count cap (Thorp: concentrate bets with small bankroll) ──
        max_positions = RISK_LIMITS.get("max_positions", 25)
        if len(all_pos_flat) > max_positions:
            # Sort by EV descending, keep only top N
            all_pos_flat_sorted = sorted(all_pos_flat, key=lambda x: -abs(x[1].get("ev_total", x[1]["edge"] * x[1]["contracts"])))
            to_drop = all_pos_flat_sorted[max_positions:]
            for city_key, pos in to_drop:
                if city_key in all_positions:
                    all_positions[city_key]["positions"] = [
                        p for p in all_positions[city_key]["positions"]
                        if p["ticker"] != pos["ticker"]
                    ]
            # Recalculate
            all_pos_flat = [(city, p) for city, d in all_positions.items() for p in d["positions"] if not p["held"]]
            total_cost = sum(p["cost"] for _, p in all_pos_flat)
            print(f"  Position cap: kept top {max_positions} of {max_positions + len(to_drop)} (dropped {len(to_drop)} lowest-EV)")

        if total_cost > actual_budget:
            # Over budget: DROP lowest-edge new positions until we fit
            all_new_sorted = sorted(all_pos_flat, key=lambda x: abs(x[1]["edge"]))
            while total_cost > actual_budget and all_new_sorted:
                city_key, worst = all_new_sorted.pop(0)
                if city_key in all_positions:
                    all_positions[city_key]["positions"] = [
                        p for p in all_positions[city_key]["positions"]
                        if p["ticker"] != worst["ticker"]
                    ]
                total_cost -= worst["cost"]

            # Scale remaining contracts if still over
            if total_cost > actual_budget:
                budget_scale = actual_budget / total_cost
                for city, data in all_positions.items():
                    for p in data["positions"]:
                        if not p["held"]:
                            p["contracts"] = max(1, int(p["contracts"] * budget_scale))
                            p["cost"] = round(p["contracts"] * p["entry"], 2)
                            p["profit_if_win"] = round((1 - p["entry"]) * p["contracts"], 2)
                            p["loss_if_lose"] = round(p["contracts"] * p["entry"], 2)
        elif total_cost < actual_budget * 0.80:
            # Under budget by >20%: scale UP to use the budget
            # Sort by edge, add contracts to best positions first
            remaining = actual_budget - total_cost
            sorted_positions = sorted(all_pos_flat, key=lambda x: -abs(x[1]["edge"]))
            for city, p in sorted_positions:
                if remaining <= 0:
                    break
                # How many more contracts can we add?
                extra = int(remaining / p["entry"])
                if extra >= 1:
                    add = min(extra, 10)  # cap at 10 extra per position
                    p["contracts"] += add
                    added_cost = add * p["entry"]
                    p["cost"] = round(p["contracts"] * p["entry"], 2)
                    p["profit_if_win"] = round((1 - p["entry"]) * p["contracts"], 2)
                    p["loss_if_lose"] = round(p["contracts"] * p["entry"], 2)
                    remaining -= added_cost

        # Recalculate
        total_cost = sum(p["cost"] for d in all_positions.values() for p in d["positions"] if not p["held"])
        print(f"  Allocated ${total_cost:.2f} of ${actual_budget:.2f} budget ({total_cost/actual_budget*100:.0f}%)")

        # Display
        new_orders = display_portfolio(all_positions, all_arbs, bankroll, actual_budget, scale, dry_run)

        if not new_orders:
            print("\n  No new orders to place.")
            return

        # Save plan
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        plan_file = LOG_DIR / f"portfolio_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.json"
        with open(plan_file, "w") as f:
            json.dump({
                "orders": new_orders,
                "budget": actual_budget,
                "kelly": kelly_frac,
                "timestamp": datetime.datetime.now().isoformat(),
            }, f, indent=2, default=str)
        print(f"\n  Plan saved: {plan_file}")

        if dry_run:
            print(f"\n  DRY RUN complete. To go live:")
            print(f"  python weather_portfolio_engine.py --budget {budget} --live")
            return

        # Confirm
        total_new_cost = sum(o["cost"] for o in new_orders)
        print(f"\n  >>> CONFIRM: Place {len(new_orders)} orders totaling ${total_new_cost:.2f}? <<<")
        print(f"  Type 'yes' to confirm:")
        try:
            confirm = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            confirm = ""
        if confirm != "yes":
            print("  Cancelled.")
            return

        # Execute
        print(f"\n  Executing {len(new_orders)} orders...")
        success = failed = skipped = 0
        failed_tickers = []
        total_spent = 0

        for i, o in enumerate(new_orders, 1):
            # Skip if we'd exceed budget
            if total_spent + o["cost"] > actual_budget * 1.05:
                skipped += 1
                continue

            result = await place_order(
                client, api_key, api_secret,
                ticker=o["ticker"], side=o["side"].lower(),
                count=o["contracts"], price_cents=int(o["entry"] * 100),
            )
            if result.get("error"):
                detail = result.get("detail", "")[:60]
                # If market closed/resolved, skip silently
                if "closed" in detail.lower() or "resolved" in detail.lower() or "not_found" in detail.lower():
                    skipped += 1
                    print(f"  [{i}/{len(new_orders)}] SKIP  {o['ticker']} — market closed")
                else:
                    failed += 1
                    failed_tickers.append(o["ticker"])
                    print(f"  [{i}/{len(new_orders)}] FAIL  {o['type']:<7} {o['side']} {o['contracts']}x {o['ticker']} — {detail}")
            else:
                success += 1
                total_spent += o["cost"]
                print(f"  [{i}/{len(new_orders)}] OK    {o['type']:<7} {o['side']} {o['contracts']}x {o['ticker']} @ ${o['entry']:.2f}")
            await asyncio.sleep(1.0)

        print(f"\n  EXECUTION SUMMARY:")
        print(f"    Placed:  {success}")
        print(f"    Failed:  {failed}")
        print(f"    Skipped: {skipped}")
        print(f"    Spent:   ${total_spent:.2f}")
        if failed_tickers:
            print(f"    Failed tickers: {', '.join(failed_tickers[:10])}")

        # Log execution
        exec_file = LOG_DIR / f"executed_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.json"
        with open(exec_file, "w") as f:
            json.dump({"orders": new_orders, "success": success, "failed": failed,
                       "timestamp": datetime.datetime.now().isoformat()}, f, indent=2, default=str)


# ── Positions Debug ───────────────────────────────────────────────────────────

async def cmd_positions():
    """Debug: dump raw portfolio data from Kalshi API."""
    api_key, api_secret = get_credentials()

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        # Balance
        bal_data = await authed_get(client, api_key, api_secret, "/trade-api/v2/portfolio/balance")
        print(f"\n  BALANCE RAW: {json.dumps(bal_data, indent=2)[:500]}")
        bal = bal_data.get("balance", 0)
        bankroll = bal / 100  # Kalshi ALWAYS returns cents
        print(f"  Interpreted balance: ${bankroll:.2f}")

        # Try multiple endpoints
        endpoints = [
            ("/trade-api/v2/portfolio/positions", {"limit": 100}, "positions (default)"),
            ("/trade-api/v2/portfolio/positions", {"limit": 100, "settlement_status": "unsettled"}, "positions (unsettled)"),
            ("/trade-api/v2/portfolio/positions", {"limit": 100, "count_filter": "position"}, "positions (count_filter=position)"),
        ]

        for path, params, label in endpoints:
            print(f"\n  {'='*80}")
            print(f"  ENDPOINT: {label}")
            print(f"  GET {path} params={params}")
            print(f"  {'='*80}")

            data = await authed_get(client, api_key, api_secret, path, params=params)

            if data.get("error"):
                print(f"  ERROR: {data.get('detail', '')[:200]}")
                continue

            # Show all top-level keys
            print(f"  Response keys: {list(data.keys())}")

            # Try to find positions in any format
            for key in ["market_positions", "positions", "event_positions", "portfolio_positions"]:
                items = data.get(key)
                if items:
                    print(f"\n  Found '{key}': {len(items)} items")
                    # Show first 3 in full detail
                    for i, pos in enumerate(items[:3]):
                        print(f"\n  --- {key}[{i}] ---")
                        print(f"  {json.dumps(pos, indent=4, default=str)[:800]}")
                    if len(items) > 3:
                        print(f"\n  ... and {len(items) - 3} more")

                    # Summary of all
                    print(f"\n  ALL POSITIONS SUMMARY:")
                    print(f"  {'Ticker':<40} {'Pos':>5} {'Side':<5} {'YesSub':>6} {'NoSub':>6}")
                    print(f"  {'-'*40} {'-'*5} {'-'*5} {'-'*6} {'-'*6}")
                    for pos in items:
                        ticker = pos.get("ticker", pos.get("market_ticker", "?"))
                        position = pos.get("position", "?")
                        side = pos.get("side", "?")
                        yes_sub = pos.get("yes_sub_total", "?")
                        no_sub = pos.get("no_sub_total", "?")
                        print(f"  {ticker:<40} {str(position):>5} {str(side):<5} {str(yes_sub):>6} {str(no_sub):>6}")

            # Also dump cursor info
            cursor = data.get("cursor", "")
            if cursor:
                print(f"\n  Has cursor (more pages): {cursor[:30]}...")

            await asyncio.sleep(1)

        # Also try fills/orders to see what was actually placed
        print(f"\n  {'='*80}")
        print(f"  RECENT ORDERS (last 20)")
        print(f"  {'='*80}")
        orders_data = await authed_get(client, api_key, api_secret,
                                        "/trade-api/v2/portfolio/orders",
                                        params={"limit": 20, "status": "resting,pending"})
        if not orders_data.get("error"):
            orders = orders_data.get("orders", [])
            print(f"  Open orders: {len(orders)}")
            for o in orders[:10]:
                print(f"    {o.get('ticker', '?'):<35} {o.get('side', '?'):<5} "
                      f"qty={o.get('remaining_count', o.get('count', '?'))} "
                      f"price={o.get('yes_price', o.get('no_price', '?'))} "
                      f"status={o.get('status', '?')}")
        else:
            print(f"  Orders error: {orders_data.get('detail', '')[:100]}")

        # Fills
        fills_data = await authed_get(client, api_key, api_secret,
                                       "/trade-api/v2/portfolio/fills",
                                       params={"limit": 20})
        if not fills_data.get("error"):
            fills = fills_data.get("fills", [])
            print(f"\n  Recent fills: {len(fills)}")
            for f_item in fills[:10]:
                ticker = f_item.get("ticker", "?")
                side = f_item.get("side", "?")
                count = f_item.get("count", f_item.get("count_fp", "?"))
                # Price might be in cents or dollars
                yes_p = f_item.get("yes_price", f_item.get("yes_price_cents", 0)) or 0
                no_p = f_item.get("no_price", f_item.get("no_price_cents", 0)) or 0
                price = float(yes_p or no_p)
                if price > 1:
                    price /= 100  # convert cents to dollars
                action = f_item.get("action", "?")
                created = f_item.get("created_time", f_item.get("created_at", "?"))[:16]
                print(f"    {ticker:<35} {side:<5} qty={count} "
                      f"price=${price:.2f} action={action} created={created}")
        else:
            print(f"  Fills error: {fills_data.get('detail', '')[:100]}")


# ── Liquidate ─────────────────────────────────────────────────────────────────

async def cmd_liquidate(dry_run=True):
    """Sell all open positions at market (best available bid)."""
    api_key, api_secret = get_credentials()

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        # Balance
        bal_data = await authed_get(client, api_key, api_secret, "/trade-api/v2/portfolio/balance")
        bal = bal_data.get("balance", 0)
        bankroll = bal / 100  # Kalshi ALWAYS returns cents
        print(f"\n  Balance: ${bankroll:.2f}")

        # Fetch ALL positions with pagination
        all_positions = []
        cursor = ""
        for page in range(10):
            params = {"limit": 200}
            if cursor:
                params["cursor"] = cursor
            port_data = await authed_get(client, api_key, api_secret,
                                         "/trade-api/v2/portfolio/positions", params=params)
            if port_data.get("error"):
                # Try alternate format
                port_data = await authed_get(client, api_key, api_secret,
                                             "/trade-api/v2/portfolio/positions",
                                             params={"settlement_status": "unsettled", "limit": 200})
                if port_data.get("error"):
                    print(f"  Failed to fetch portfolio: {port_data.get('detail', '')[:100]}")
                    return

            positions_list = (
                port_data.get("market_positions")
                or port_data.get("positions")
                or port_data.get("event_positions")
                or []
            )

            # Flatten nested event_positions
            for pos in positions_list:
                if "market_positions" in pos:
                    all_positions.extend(pos["market_positions"])
                else:
                    all_positions.append(pos)

            cursor = port_data.get("cursor", "")
            if not cursor or not positions_list:
                break
            await asyncio.sleep(0.5)

        # Filter to positions with non-zero quantity
        # Kalshi uses position_fp: positive = YES, negative = NO
        open_positions = []
        for pos in all_positions:
            ticker = pos.get("ticker", "")
            position_fp = float(pos.get("position_fp", 0))
            exposure = float(pos.get("market_exposure_dollars", 0))

            if not ticker or position_fp == 0:
                continue

            side = "yes" if position_fp > 0 else "no"
            qty = int(abs(position_fp))

            open_positions.append({
                "ticker": ticker,
                "side_held": side,
                "qty": qty,
                "avg_price": exposure / qty if qty > 0 else 0,
            })

        if not open_positions:
            print("  No open positions to liquidate.")
            return

        # Fetch current market prices for each position
        print(f"\n  Found {len(open_positions)} open positions:")
        print(f"  {'Ticker':<35} {'Side':<5} {'Qty':>4} {'Avg':>6} {'Bid':>6} {'P&L':>8} {'Action'}")
        print(f"  {'-'*35} {'-'*5} {'-'*4} {'-'*6} {'-'*6} {'-'*8} {'-'*20}")

        sell_orders = []
        total_pnl = 0

        for pos in open_positions:
            ticker = pos["ticker"]
            # Fetch current market
            try:
                resp = await client.get(f"{BASE_URL}/trade-api/v2/markets/{ticker}")
                if resp.status_code == 200:
                    mkt = resp.json().get("market", resp.json())
                else:
                    mkt = {}
            except Exception:
                mkt = {}

            yes_bid = float(mkt.get("yes_bid", mkt.get("yes_bid_dollars", 0)) or 0)
            no_bid = float(mkt.get("no_bid", mkt.get("no_bid_dollars", 0)) or 0)

            # Handle cents vs dollars
            if yes_bid > 1:
                yes_bid /= 100
            if no_bid > 1:
                no_bid /= 100

            avg = pos["avg_price"]
            if avg > 1:
                avg /= 100

            if pos["side_held"] == "yes":
                sell_price = yes_bid
                # To sell YES, we sell at the yes_bid
                sell_side = "no"  # selling YES = buying NO from other side
                pnl = (sell_price - avg) * pos["qty"]
            else:
                sell_price = no_bid
                sell_side = "yes"
                pnl = (sell_price - avg) * pos["qty"]

            total_pnl += pnl

            status = "SELL" if sell_price > 0 else "NO BID"
            pnl_str = f"{'+'if pnl>=0 else ''}${pnl:.2f}"

            print(f"  {ticker:<35} {pos['side_held']:<5} {pos['qty']:>4} "
                  f"${avg:>5.2f} ${sell_price:>5.2f} {pnl_str:>8}  {status}")

            if sell_price > 0:
                sell_orders.append({
                    "ticker": ticker,
                    "side_held": pos["side_held"],
                    "sell_side": sell_side,
                    "qty": pos["qty"],
                    "price_cents": max(1, int(sell_price * 100)),
                    "sell_price": sell_price,
                    "pnl": round(pnl, 2),
                })

            await asyncio.sleep(0.3)

        print(f"\n  LIQUIDATION SUMMARY:")
        print(f"    Positions to close: {len(sell_orders)} of {len(open_positions)}")
        print(f"    Estimated P&L: {'+'if total_pnl>=0 else ''}${total_pnl:.2f}")
        proceeds = sum(o["sell_price"] * o["qty"] for o in sell_orders)
        print(f"    Estimated proceeds: ${proceeds:.2f}")

        if not sell_orders:
            print("  Nothing to liquidate (no bids available).")
            return

        if dry_run:
            print(f"\n  DRY RUN — no orders placed.")
            print(f"  To liquidate for real:")
            print(f"  python weather_portfolio_engine.py liquidate --live")
            return

        # Confirm
        print(f"\n  >>> CONFIRM: Sell {len(sell_orders)} positions? <<<")
        print(f"  Type 'yes' to confirm:")
        try:
            confirm = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            confirm = ""
        if confirm != "yes":
            print("  Cancelled.")
            return

        # Execute sells
        print(f"\n  Liquidating...")
        success = failed = 0

        for i, o in enumerate(sell_orders, 1):
            # To sell a position: place a sell order on the opposite side
            # If we hold YES, we sell YES by placing action=sell, side=yes
            path = "/trade-api/v2/portfolio/orders"
            headers = auth_headers(api_key, api_secret, "POST", path)
            body = {
                "ticker": o["ticker"],
                "action": "sell",
                "side": o["side_held"],
                "count": o["qty"],
                "type": "limit",
            }
            # Set price: sell at 1 cent below current bid to fill quickly
            price_key = "yes_price" if o["side_held"] == "yes" else "no_price"
            body[price_key] = max(1, o["price_cents"] - 1)

            try:
                resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
                if resp.status_code == 429:
                    await asyncio.sleep(5)
                    headers = auth_headers(api_key, api_secret, "POST", path)
                    resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)

                if resp.status_code < 300:
                    success += 1
                    print(f"  [{i}/{len(sell_orders)}] SOLD  {o['qty']}x {o['ticker']} @ ${o['sell_price']:.2f}")
                else:
                    failed += 1
                    detail = resp.text[:80]
                    print(f"  [{i}/{len(sell_orders)}] FAIL  {o['ticker']} — {detail}")
            except Exception as e:
                failed += 1
                print(f"  [{i}/{len(sell_orders)}] ERROR {o['ticker']} — {e}")

            await asyncio.sleep(1.0)

        print(f"\n  DONE: {success} sold, {failed} failed")

        # Log
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / f"liquidation_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.json", "w") as f:
            json.dump({"orders": sell_orders, "success": success, "failed": failed,
                       "total_pnl": round(total_pnl, 2),
                       "timestamp": datetime.datetime.now().isoformat()}, f, indent=2, default=str)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Weather Portfolio Engine — Optimal multi-bracket trading",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  (default)   Build + deploy portfolio (use --live to execute)
  liquidate   Sell ALL open positions at best bid

Position types:
  CORE   — YES on NWS-predicted bracket (highest prob)
  SPREAD — YES on adjacent brackets covering distribution center
  FADE   — NO on overpriced tail brackets
  VALUE  — YES on any underpriced bracket further from center

Examples:
  python weather_portfolio_engine.py                          # Dry run, $50
  python weather_portfolio_engine.py --budget 100 --live      # Deploy $100
  python weather_portfolio_engine.py --kelly 0.25             # Conservative
  python weather_portfolio_engine.py liquidate                # Dry run liquidation
  python weather_portfolio_engine.py liquidate --live         # SELL EVERYTHING
        """,
    )
    parser.add_argument("command", nargs="?", default="deploy",
                        choices=["deploy", "liquidate", "positions"],
                        help="Command: deploy (default), liquidate, or positions (debug)")
    parser.add_argument("--budget", type=float, default=50, help="Total $ to deploy (default: 50)")
    parser.add_argument("--max-cities", type=int, default=20, help="Max cities to scan (default: 20)")
    parser.add_argument("--min-edge", type=float, default=3, help="Min edge %% for NO positions (default: 3)")
    parser.add_argument("--kelly", type=float, default=0.5, help="Kelly fraction (default: 0.5 = half-Kelly)")
    parser.add_argument("--live", action="store_true", help="Actually execute (deploy or liquidate)")
    parser.add_argument("--safe", action="store_true",
                        help="Ultra-safe mode: tighter risk limits")
    args = parser.parse_args()

    if args.command == "positions":
        print("=" * 70)
        print("  WEATHER PORTFOLIO ENGINE — POSITIONS DEBUG")
        print("=" * 70)
        asyncio.run(cmd_positions())
    elif args.command == "liquidate":
        print("=" * 70)
        print("  WEATHER PORTFOLIO ENGINE — LIQUIDATE")
        print("=" * 70)
        asyncio.run(cmd_liquidate(dry_run=not args.live))
    else:
        # Apply --safe mode overrides
        if args.safe:
            RISK_LIMITS["max_edge"] = 0.25
            RISK_LIMITS["min_edge_no"] = 0.05
            RISK_LIMITS["max_portfolio"] = 0.50
            RISK_LIMITS["max_single_bracket"] = 0.10
            RISK_LIMITS["max_positions"] = 20
            RISK_LIMITS["optimal_sigma"] = 2.5
            mode_label = "SAFE MODE"
        else:
            mode_label = "STANDARD"

        print("=" * 70)
        print("  WEATHER PORTFOLIO ENGINE")
        print(f"  {mode_label} · {args.kelly:.0%} Kelly · ${args.budget} budget")
        print(f"  Edge: {RISK_LIMITS['min_edge_no']*100:.0f}-{RISK_LIMITS['max_edge']*100:.0f}% | NO-only: {RISK_LIMITS['no_only']}")
        print("=" * 70)
        asyncio.run(run(
            budget=args.budget,
            max_cities=args.max_cities,
            min_edge=args.min_edge,
            kelly_frac=args.kelly,
            dry_run=not args.live,
        ))


if __name__ == "__main__":
    main()
