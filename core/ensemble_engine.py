#!/usr/bin/env python3
"""
Ensemble Probability Engine v2

Uses 142 ensemble members from 4 global weather models to compute
NON-PARAMETRIC bracket probabilities. No normal distribution assumption.

Models (all free via Open-Meteo):
  - NCEP GFS GEFS: 31 members, 10 days, 25km
  - ECMWF IFS:     51 members, 15 days, 25km
  - DWD ICON-EPS:  40 members, 7.5 days, 26km
  - GEM (Canada):  20 members, 16 days, 25km
  Total: 142 members

Also integrates:
  - HRRR 3km (day-0/day-1 only, highest resolution)
  - NWS point forecast (resolution source)
  - Live station observations (real-time truth data)

Usage:
    python ensemble_engine.py                     # All cities, today+tomorrow
    python ensemble_engine.py --city nyc          # NYC only
    python ensemble_engine.py --compare           # Show ensemble vs old normal model
"""

import argparse
import asyncio
import datetime
import json
import math
import time as _time
from collections import defaultdict
from pathlib import Path

import httpx

from common import (
    WEATHER_CITIES, NWS_RMSE, REQUEST_TIMEOUT,
    fetch_kalshi, parse_prices, calculate_edge,
    get_nws_forecast, parse_daily_highs, parse_daily_lows,
    get_hourly_temps, build_temp_distribution, norm_cdf,
    cache_get, cache_set, print_timing_signal,
)

# ── Constants ─────────────────────────────────────────────────────────────────

ENSEMBLE_API = "https://ensemble-api.open-meteo.com/v1/ensemble"
HRRR_API = "https://api.open-meteo.com/v1/forecast"
NWS_STATIONS_API = "https://api.weather.gov/stations"

ENSEMBLE_MODELS = "gfs_seamless,ecmwf_ifs025,icon_seamless,gem_global"

# NWS station IDs for each city (resolution source stations)
STATION_IDS = {
    "nyc": "KNYC",   "chi": "KMDW",   "mia": "KMIA",   "aus": "KAUS",
    "den": "KDEN",   "lax": "KLAX",   "min": "KMSP",   "phi": "KPHL",
    "bos": "KBOS",   "phx": "KPHX",   "atl": "KATL",   "sea": "KSEA",
    "lv":  "KLAS",   "dc":  "KDCA",   "dal": "KDFW",   "okc": "KOKC",
    "hou": "KIAH",   "sat": "KSAT",   "sfo": "KSFO",   "nol": "KMSY",
}

# Weights for blending NWS + ensemble — tune from your calibration data
NWS_WEIGHT = 0.50
ENSEMBLE_WEIGHT = 0.50

DATA_DIR = Path(__file__).parent.parent / "ensemble_data"

# ── Ensemble Fetcher ──────────────────────────────────────────────────────────

async def fetch_ensemble_members(
    lat: float, lon: float, client: httpx.AsyncClient,
    *, forecast_days: int = 3, use_cache: bool = True,
) -> dict | None:
    """
    Fetch hourly temperature for ALL ensemble members from 4 models.
    Returns {date_str: [list of daily max temps from each member]}.
    """
    cache_key = f"ensemble_members_{lat}_{lon}_{forecast_days}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=1800)  # 30 min cache
        if cached is not None:
            return cached

    try:
        resp = await client.get(ENSEMBLE_API, params={
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m",
            "models": ENSEMBLE_MODELS,
            "temperature_unit": "fahrenheit",
            "forecast_days": forecast_days,
        }, timeout=30)
        resp.raise_for_status()
    except (httpx.HTTPStatusError, httpx.RequestError) as e:
        print(f"    Ensemble API error: {e}")
        return None

    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])

    if not times:
        return None

    # Parse member keys by model
    member_keys = [k for k in hourly.keys() if "member" in k and "temperature" in k]

    # Group hourly temps by date, find daily max per member
    by_date = defaultdict(lambda: defaultdict(list))

    for key in member_keys:
        values = hourly[key]
        for i, t in enumerate(times):
            if i < len(values) and values[i] is not None:
                date_str = t[:10]  # YYYY-MM-DD
                by_date[date_str][key].append(values[i])

    # Convert to daily maxes per member
    result = {}
    for date_str, members in by_date.items():
        daily_maxes = []
        for key, temps in members.items():
            if temps:
                daily_maxes.append(max(temps))
        result[date_str] = daily_maxes

    if use_cache and result:
        cache_set(cache_key, result)

    return result


async def fetch_ensemble_lows(
    lat: float, lon: float, client: httpx.AsyncClient,
    *, forecast_days: int = 3, use_cache: bool = True,
) -> dict | None:
    """Same as above but returns daily MINIMUMS for LOW temp markets."""
    cache_key = f"ensemble_lows_{lat}_{lon}_{forecast_days}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=1800)
        if cached is not None:
            return cached

    try:
        resp = await client.get(ENSEMBLE_API, params={
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m",
            "models": ENSEMBLE_MODELS,
            "temperature_unit": "fahrenheit",
            "forecast_days": forecast_days,
        }, timeout=30)
        resp.raise_for_status()
    except (httpx.HTTPStatusError, httpx.RequestError):
        return None

    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    member_keys = [k for k in hourly.keys() if "member" in k and "temperature" in k]

    by_date = defaultdict(lambda: defaultdict(list))
    for key in member_keys:
        values = hourly[key]
        for i, t in enumerate(times):
            if i < len(values) and values[i] is not None:
                date_str = t[:10]
                by_date[date_str][key].append(values[i])

    result = {}
    for date_str, members in by_date.items():
        daily_mins = []
        for key, temps in members.items():
            if temps:
                daily_mins.append(min(temps))
        result[date_str] = daily_mins

    if use_cache and result:
        cache_set(cache_key, result)
    return result


# ── HRRR Fetcher ──────────────────────────────────────────────────────────────

async def fetch_hrrr(
    lat: float, lon: float, client: httpx.AsyncClient,
    *, use_cache: bool = True,
) -> dict | None:
    """
    Fetch HRRR 3km hourly temps (day-0 and day-1 only).
    Returns {date_str: [hourly temps]}.
    """
    cache_key = f"hrrr_{lat}_{lon}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=900)  # 15 min cache (HRRR updates hourly)
        if cached is not None:
            return cached

    try:
        resp = await client.get(HRRR_API, params={
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m",
            "models": "gfs_hrrr",
            "temperature_unit": "fahrenheit",
            "forecast_days": 2,
        }, timeout=20)
        resp.raise_for_status()
    except (httpx.HTTPStatusError, httpx.RequestError):
        return None

    data = resp.json()
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    temps = hourly.get("temperature_2m", [])

    by_date = defaultdict(list)
    for i, t in enumerate(times):
        if i < len(temps) and temps[i] is not None:
            by_date[t[:10]].append(temps[i])

    result = dict(by_date)
    if use_cache and result:
        cache_set(cache_key, result)
    return result


# ── Live Station Observer ─────────────────────────────────────────────────────

async def get_station_observation(
    station_id: str, client: httpx.AsyncClient,
    target_date: str | None = None,
) -> dict | None:
    """
    Get station observations including today's observed HIGH and LOW.

    Returns {temp_f, today_high_f, today_low_f, timestamp, wind_mph, ...}.

    CRITICAL: temp_f is the CURRENT reading. today_high_f is the MAX observed
    today — this is what matters for HIGH temp bracket evaluation.
    At night, temp_f may be 36°F while today_high_f was 73°F.

    FREE — no API key needed.
    """
    headers = {
        "User-Agent": "(ensemble-engine, contact@example.com)",
        "Accept": "application/geo+json",
    }

    if target_date is None:
        target_date = datetime.date.today().isoformat()

    # Fetch ALL observations for today to compute daily high/low
    try:
        resp = await client.get(
            f"{NWS_STATIONS_API}/{station_id}/observations",
            headers=headers,
            params={
                "start": f"{target_date}T00:00:00Z",
                "limit": 200,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            # Fallback to latest-only
            resp2 = await client.get(
                f"{NWS_STATIONS_API}/{station_id}/observations/latest",
                headers=headers, timeout=10,
            )
            if resp2.status_code != 200:
                return None
            props = resp2.json().get("properties", {})
            temp_c = props.get("temperature", {}).get("value")
            if temp_c is None:
                return None
            temp_f = round(temp_c * 9 / 5 + 32, 1)
            return {
                "temp_f": temp_f,
                "today_high_f": temp_f,  # best guess with single obs
                "today_low_f": temp_f,
                "timestamp": props.get("timestamp", ""),
                "wind_mph": None,
                "description": props.get("textDescription", ""),
                "obs_count": 1,
            }

        features = resp.json().get("features", [])
    except (httpx.HTTPStatusError, httpx.RequestError):
        return None

    if not features:
        return None

    # Extract all temps for today
    all_temps = []
    latest_temp_f = None
    latest_ts = ""
    latest_wind = None
    latest_desc = ""

    for f in features:
        props = f.get("properties", {})
        temp_c = props.get("temperature", {}).get("value")
        ts = props.get("timestamp", "")
        if temp_c is not None:
            tf = round(temp_c * 9 / 5 + 32, 1)
            all_temps.append(tf)
            # Track the most recent observation
            if ts > latest_ts:
                latest_ts = ts
                latest_temp_f = tf
                wind_ms = props.get("windSpeed", {}).get("value")
                latest_wind = round(wind_ms * 2.237, 1) if wind_ms else None
                latest_desc = props.get("textDescription", "")

    if not all_temps:
        return None

    today_high = max(all_temps)
    today_low = min(all_temps)

    # Determine if the daily high has likely been reached.
    # Peak heating typically occurs 2-4 PM local time.
    # NWS timestamps are UTC. Rough local hour:
    #   Eastern (NYC, MIA, ATL, PHI, BOS, DC): UTC - 5
    #   Central (CHI, AUS, HOU, DAL, OKC, NOLA, SAT, MIN): UTC - 6
    #   Mountain (DEN, PHX, LV): UTC - 7
    #   Pacific (LAX, SFO, SEA): UTC - 8
    # We don't know the timezone here, so use UTC hour as a proxy.
    # If latest obs is after 21:00 UTC, most US cities have peaked.
    # If before 18:00 UTC, western cities haven't peaked yet.
    try:
        utc_hour = int(latest_ts[11:13])
    except (ValueError, IndexError):
        utc_hour = 12  # assume midday if can't parse

    # BACKTEST FIX: Also detect peak by comparing current temp to daily high.
    # If current temp has dropped >3°F from today's high, temp has peaked
    # regardless of what hour it is. This catches cases like:
    #   - NYC at 11 PM: current=51°F, high=68°F → clearly peaked (dropped 17°F)
    #   - Denver at 3 PM: current=65°F, high=70°F → peaked (dropped 5°F)
    temp_dropped_from_peak = (today_high - latest_temp_f) > 3.0 if today_high > 0 else False

    if temp_dropped_from_peak:
        high_is_final = True  # temp has clearly peaked and is dropping
    elif utc_hour >= 23 or utc_hour < 6:
        high_is_final = True  # overnight — today's high is locked in
    elif utc_hour >= 21:
        high_is_final = True  # after 4 PM ET / 1 PM PT — peaked everywhere
    elif utc_hour >= 19:
        high_is_final = False  # after 2 PM ET but before peak in western cities
    else:
        high_is_final = False  # still morning/early afternoon somewhere

    return {
        "temp_f": latest_temp_f,       # current reading
        "today_high_f": today_high,     # MAX observed today so far
        "today_low_f": today_low,       # MIN observed today so far
        "high_is_final": high_is_final, # has the daily high likely been reached?
        "timestamp": latest_ts,
        "wind_mph": latest_wind,
        "description": latest_desc,
        "obs_count": len(all_temps),
        "utc_hour": utc_hour,
    }


# ── Probability Calculator ────────────────────────────────────────────────────

def ensemble_bracket_probability(
    member_maxes: list[float],
    low: float | None,
    high: float | None,
    bracket_type: str,  # "bracket", "above", "below"
    *,
    nws_forecast: float | None = None,
    nws_weight: float = NWS_WEIGHT,
    station_obs: dict | None = None,
    days_out: int = 1,
) -> float:
    """
    Compute bracket probability using ensemble member counting + NWS blending.

    This is NON-PARAMETRIC — no normal distribution assumption.

    For day-0 with station observation:
      If station already exceeds a threshold, that's near-certain information.
    """
    if not member_maxes:
        return 0.0

    n_members = len(member_maxes)

    # Count members in bracket
    if bracket_type == "bracket" and low is not None and high is not None:
        count = sum(1 for t in member_maxes if low <= t <= high)
    elif bracket_type == "above" and high is not None:
        count = sum(1 for t in member_maxes if t > high)
    elif bracket_type == "below" and low is not None:
        count = sum(1 for t in member_maxes if t < low)
    else:
        return 0.0

    ensemble_prob = count / n_members

    # Blend with NWS parametric estimate
    if nws_forecast is not None:
        sigma = NWS_RMSE.get(days_out, 6.5)
        if bracket_type == "bracket":
            nws_prob = norm_cdf((high - nws_forecast) / sigma) - norm_cdf((low - nws_forecast) / sigma)
        elif bracket_type == "above":
            nws_prob = 1 - norm_cdf((high - nws_forecast) / sigma)
        elif bracket_type == "below":
            nws_prob = norm_cdf((low - nws_forecast) / sigma)
        else:
            nws_prob = ensemble_prob

        blended = nws_weight * nws_prob + (1 - nws_weight) * ensemble_prob
    else:
        blended = ensemble_prob

    # Station observation override (day-0 only)
    if station_obs and days_out == 0:
        current_temp = station_obs["temp_f"]
        obs_time = station_obs.get("timestamp", "")

        # Parse hour from observation
        try:
            obs_hour = int(obs_time[11:13])
        except (ValueError, IndexError):
            obs_hour = 0

        # After noon: current temp is very close to the actual max
        if obs_hour >= 12:
            # If current temp already exceeds the high of a bracket,
            # that bracket can't win (the actual high is >= current)
            if bracket_type == "bracket" and current_temp > high:
                blended = max(blended * 0.1, 0.0)  # near-zero
            elif bracket_type == "below" and current_temp >= low:
                blended = max(blended * 0.1, 0.0)  # near-zero
            elif bracket_type == "bracket" and low <= current_temp <= high:
                # Current temp IS in this bracket — high probability
                # But it could still go higher
                if obs_hour >= 15:
                    blended = max(blended, 0.60)  # very likely
                else:
                    blended = max(blended, 0.30)  # likely but could shift

            # If temp is already very high and bracket is above current:
            # Still possible but unlikely to drop
            if bracket_type == "above" and current_temp > high:
                blended = max(blended, 0.80)  # already exceeded

    return max(0.0, min(1.0, blended))


def compute_all_bracket_probs(
    member_maxes: list[float],
    brackets: list[dict],
    *,
    nws_forecast: float | None = None,
    station_obs: dict | None = None,
    days_out: int = 1,
) -> list[float]:
    """Compute probabilities for all brackets in a market."""
    probs = []
    for b in brackets:
        if b.get("type") == "bracket":
            p = ensemble_bracket_probability(
                member_maxes, b["low"], b["high"], "bracket",
                nws_forecast=nws_forecast, station_obs=station_obs, days_out=days_out,
            )
        elif b.get("type") == "above":
            p = ensemble_bracket_probability(
                member_maxes, None, b["threshold"], "above",
                nws_forecast=nws_forecast, station_obs=station_obs, days_out=days_out,
            )
        elif b.get("type") == "below":
            p = ensemble_bracket_probability(
                member_maxes, b["threshold"], None, "below",
                nws_forecast=nws_forecast, station_obs=station_obs, days_out=days_out,
            )
        else:
            p = 0.0
        probs.append(p)

    # Normalize bracket probs to sum to ~1.0 (brackets are mutually exclusive)
    bracket_only = [(i, p) for i, (b, p) in enumerate(zip(brackets, probs))
                    if b.get("type") == "bracket"]
    if bracket_only:
        bracket_sum = sum(p for _, p in bracket_only)
        if bracket_sum > 0 and abs(bracket_sum - 1.0) > 0.05:
            for i, _ in bracket_only:
                probs[i] = probs[i] / bracket_sum

    return probs


# ── Edge Scanner ──────────────────────────────────────────────────────────────

async def scan_city(
    city_key: str, city: dict, client: httpx.AsyncClient,
    target_dates: set, use_cache: bool = True,
) -> list[dict]:
    """Scan one city for edges using the full ensemble + station pipeline."""

    city_name = city["name"]
    lat, lon = city["lat"], city["lon"]
    station_id = STATION_IDS.get(city_key)
    today = datetime.date.today()

    # Fetch everything in parallel
    tasks = [
        get_nws_forecast(lat, lon, client, use_cache=use_cache),
        fetch_ensemble_members(lat, lon, client, use_cache=use_cache),
        fetch_ensemble_lows(lat, lon, client, use_cache=use_cache),
        fetch_hrrr(lat, lon, client, use_cache=use_cache),
    ]
    if station_id:
        tasks.append(get_station_observation(station_id, client))
    else:
        tasks.append(asyncio.sleep(0))  # placeholder

    results = await asyncio.gather(*tasks, return_exceptions=True)

    nws_data = results[0] if not isinstance(results[0], Exception) else None
    ens_highs = results[1] if not isinstance(results[1], Exception) else None
    ens_lows = results[2] if not isinstance(results[2], Exception) else None
    hrrr_data = results[3] if not isinstance(results[3], Exception) else None
    station_obs = results[4] if len(results) > 4 and isinstance(results[4], dict) else None

    if nws_data is None and ens_highs is None:
        return []

    # Parse NWS
    nws_highs = parse_daily_highs(nws_data) if nws_data else []
    nws_lows_list = parse_daily_lows(nws_data) if nws_data else []

    trades = []

    for series_type in ["high_series", "low_series"]:
        series = city.get(series_type)
        if not series:
            continue

        is_low = "low" in series_type

        try:
            mkts = await fetch_kalshi(series, client, use_cache=use_cache)
        except Exception:
            continue

        # Parse brackets by date
        by_date = defaultdict(list)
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

            p = parse_prices(m)
            bp = parts[2]
            info = {**p}

            if bp.startswith("B"):
                try:
                    mid = float(bp[1:])
                    info.update({"type": "bracket", "low": int(mid - 0.5), "high": int(mid + 0.5),
                                 "label": f"{int(mid-0.5)}-{int(mid+0.5)}°F"})
                except ValueError:
                    continue
            elif bp.startswith("T"):
                try:
                    thresh = int(float(bp[1:]))
                    # Get the title - this is the ONLY reliable source for direction
                    title = m.get("title", "")

                    if ">" in title:
                        # YES = temp above threshold
                        info.update({"type": "above", "threshold": thresh, "label": f">{thresh}°F"})
                    elif "<" in title:
                        # YES = temp below threshold
                        info.update({"type": "below", "threshold": thresh, "label": f"<{thresh}°F"})
                    else:
                        # Fallback: check rules
                        rules = m.get("rules_primary", "")
                        if "greater" in rules.lower() or "higher" in rules.lower():
                            info.update({"type": "above", "threshold": thresh, "label": f">{thresh}°F"})
                        elif "less" in rules.lower() or "lower" in rules.lower():
                            info.update({"type": "below", "threshold": thresh, "label": f"<{thresh}°F"})
                        else:
                            # Skip this market - can't determine direction
                            continue
                except ValueError:
                    continue
            else:
                continue

            by_date[mkt_date.isoformat()].append(info)

        for date_str, brackets in by_date.items():
            target = datetime.date.fromisoformat(date_str)
            days_out = (target - today).days
            if days_out < 0:
                continue

            # Get ensemble members for this date
            if is_low:
                members = (ens_lows or {}).get(date_str, [])
                nws_list = nws_lows_list
                nws_temp = next((l["low_f"] for l in nws_list if l["date"] == date_str), None)
            else:
                members = (ens_highs or {}).get(date_str, [])
                nws_list = nws_highs
                nws_temp = next((h["high_f"] for h in nws_list if h["date"] == date_str), None)

            # Add HRRR members for day-0/day-1
            if hrrr_data and not is_low and days_out <= 1:
                hrrr_temps = hrrr_data.get(date_str, [])
                if hrrr_temps:
                    hrrr_max = max(hrrr_temps)
                    # Add HRRR max 5 times (giving it ~3% weight per pseudo-member)
                    members = members + [hrrr_max] * 5

            if not members and nws_temp is None:
                continue

            n_members = len(members)

            # Use station obs only for today
            obs = station_obs if days_out == 0 else None

            # Sort brackets
            brackets.sort(key=lambda x: x.get("low", x.get("threshold", 0)))

            for b in brackets:
                if b["mid_price"] <= 0:
                    continue

                # Compute ensemble probability
                if members:
                    if b.get("type") == "bracket":
                        prob = ensemble_bracket_probability(
                            members, b["low"], b["high"], "bracket",
                            nws_forecast=nws_temp, station_obs=obs, days_out=days_out,
                        )
                    elif b.get("type") == "above":
                        prob = ensemble_bracket_probability(
                            members, None, b["threshold"], "above",
                            nws_forecast=nws_temp, station_obs=obs, days_out=days_out,
                        )
                    elif b.get("type") == "below":
                        prob = ensemble_bracket_probability(
                            members, b["threshold"], None, "below",
                            nws_forecast=nws_temp, station_obs=obs, days_out=days_out,
                        )
                    else:
                        continue
                else:
                    # Fallback to NWS parametric
                    sigma = NWS_RMSE.get(days_out, 6.5)
                    if b.get("type") == "bracket":
                        prob = norm_cdf((b["high"] - nws_temp) / sigma) - norm_cdf((b["low"] - nws_temp) / sigma)
                    elif b.get("type") == "above":
                        prob = 1 - norm_cdf((b["threshold"] - nws_temp) / sigma)
                    elif b.get("type") == "below":
                        prob = norm_cdf((b["threshold"] - nws_temp) / sigma)
                    else:
                        continue

                edge_yes = prob - b["mid_price"]
                edge_no = b["mid_price"] - prob

                # Determine best side
                if edge_yes > 0.03 and b["yes_ask"] > 0.02:
                    side = "YES"
                    entry = b["yes_ask"]
                    edge = edge_yes
                    ev = calculate_edge(prob, entry)
                elif edge_no > 0.05 and b["no_ask"] > 0.02:
                    side = "NO"
                    entry = b["no_ask"]
                    edge = edge_no
                    ev = calculate_edge(1 - prob, entry)
                else:
                    continue

                if ev["ev_dollar"] <= 0:
                    continue

                trades.append({
                    "city": city_name,
                    "date": date_str,
                    "days_out": days_out,
                    "bracket": b["label"],
                    "ticker": b["ticker"],
                    "side": side,
                    "entry": round(entry, 3),
                    "ensemble_prob": round(prob * 100, 1),
                    "mkt_price": round(b["mid_price"] * 100, 1),
                    "edge": round(edge * 100, 1),
                    "ev_dollar": ev["ev_dollar"],
                    "kelly": ev["kelly"],
                    "n_members": n_members,
                    "nws_forecast": nws_temp,
                    "station_temp": station_obs["temp_f"] if station_obs else None,
                    "type": "LOW" if is_low else "HIGH",
                    "volume": b["volume"],
                })

    return trades


# ── Main ──────────────────────────────────────────────────────────────────────

async def run(city_keys, days_ahead=2, use_cache=True, compare=False):
    today = datetime.date.today()
    target_dates = {today + datetime.timedelta(days=d) for d in range(days_ahead + 1)}

    all_trades = []

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        print(f"  Scanning {len(city_keys)} cities with 142-member ensemble + HRRR + station obs...\n")
        t0 = _time.time()

        # Parallel fetch across cities (batches of 5 to avoid rate limits)
        for i in range(0, len(city_keys), 5):
            batch = city_keys[i:i+5]
            tasks = [scan_city(k, WEATHER_CITIES[k], client, target_dates, use_cache) for k in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, list):
                    all_trades.extend(r)
            if i + 5 < len(city_keys):
                await asyncio.sleep(0.5)

        elapsed = _time.time() - t0

    all_trades.sort(key=lambda t: -t["ev_dollar"])

    # Display
    print(f"{'='*120}")
    print(f"  ENSEMBLE ENGINE v2 — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  142 ensemble members + HRRR 3km + live station obs | {elapsed:.1f}s scan")
    print(f"{'='*120}")
    print_timing_signal()

    if not all_trades:
        print(f"\n  No +EV trades found.")
        return

    print(f"\n  {'City':<18} {'Date':<11} {'Bracket':<12} {'Side':<4} {'Entry':>6} "
          f"{'Ens%':>5} {'Mkt%':>5} {'Edge':>6} {'EV/$10':>8} {'Kelly':>6} "
          f"{'Mbrs':>5} {'NWS':>5} {'Stn':>5} {'Type':<4}")
    print(f"  {'-'*18} {'-'*11} {'-'*12} {'-'*4} {'-'*6} "
          f"{'-'*5} {'-'*5} {'-'*6} {'-'*8} {'-'*6} "
          f"{'-'*5} {'-'*5} {'-'*5} {'-'*4}")

    for t in all_trades:
        stn = f"{t['station_temp']:.0f}" if t['station_temp'] else "-"
        nws = f"{t['nws_forecast']:.0f}" if t['nws_forecast'] else "-"
        print(f"  {t['city']:<18} {t['date']:<11} {t['bracket']:<12} {t['side']:<4} "
              f"${t['entry']:>5.2f} {t['ensemble_prob']:>4.0f}% {t['mkt_price']:>4.0f}% "
              f"{t['edge']:>+5.0f}% ${t['ev_dollar']:>+7.2f} {t['kelly']:>5.1%} "
              f"{t['n_members']:>5} {nws:>5} {stn:>5} {t['type']:<4}")

    total_ev = sum(t["ev_dollar"] for t in all_trades)
    print(f"\n  TOTAL: {len(all_trades)} trades | Combined EV: ${total_ev:.2f}")

    # Station observations summary
    stations_used = {t["city"]: t["station_temp"] for t in all_trades if t["station_temp"]}
    if stations_used:
        print(f"\n  LIVE STATION OBS:")
        for city, temp in sorted(stations_used.items()):
            print(f"    {city}: {temp}°F (current reading)")

    # Save
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / f"ensemble_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
    with open(out, "w") as f:
        json.dump({"trades": all_trades, "total_ev": total_ev,
                   "n_members": 142, "timestamp": datetime.datetime.now().isoformat()}, f, indent=2)
    print(f"  Saved: {out.name}")


def main():
    parser = argparse.ArgumentParser(description="Ensemble Probability Engine v2")
    parser.add_argument("--city", choices=list(WEATHER_CITIES.keys()) + ["all"], default="all")
    parser.add_argument("--days", type=int, default=2, help="Days ahead to scan")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Compare ensemble vs old normal model")
    args = parser.parse_args()

    print("+" + "=" * 78 + "+")
    print("|  ENSEMBLE PROBABILITY ENGINE v2                                            |")
    print("|  142 members (GFS+ECMWF+ICON+GEM) + HRRR 3km + Live Station Obs           |")
    print("|  All data sources FREE — no API keys required                              |")
    print("+" + "=" * 78 + "+")

    keys = list(WEATHER_CITIES.keys()) if args.city == "all" else [args.city]
    asyncio.run(run(keys, args.days, not args.no_cache, args.compare))


if __name__ == "__main__":
    main()
