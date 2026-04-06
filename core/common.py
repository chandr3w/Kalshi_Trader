"""
Shared utilities for the Prediction Market Edge Finder suite.

All tools import from here instead of reimplementing the same functions.
"""

import asyncio
import json
import logging
import math
import time
from pathlib import Path

import httpx

# ── Constants ─────────────────────────────────────────────────────────────────

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
NWS_API = "https://api.weather.gov"
POLYMARKET_API = "https://gamma-api.polymarket.com"

NWS_HEADERS = {
    "User-Agent": "(prediction-market-edge, contact@example.com)",
    "Accept": "application/geo+json",
}

REQUEST_TIMEOUT = 20
DEFAULT_BET_SIZE = 10

# NWS forecast error (RMSE in °F) by days ahead
NWS_RMSE = {0: 2.0, 1: 2.5, 2: 3.5, 3: 4.5, 4: 5.5, 5: 6.0, 6: 6.5}

REPO_ROOT = Path(__file__).parent.parent
CACHE_DIR = REPO_ROOT / ".cache"

# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("  [%(name)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
    return logger

_log = setup_logger("common")

# ── City/Market Registry ─────────────────────────────────────────────────────

WEATHER_CITIES = {
    "nyc":  {"name": "New York City",  "lat": 40.7128, "lon": -74.0060,
             "high_series": "KXHIGHNY",   "low_series": "KXLOWTNYC",
             "poly_slug": "nyc", "unit": "F"},
    "chi":  {"name": "Chicago",        "lat": 41.8781, "lon": -87.6298,
             "high_series": "KXHIGHCHI",  "low_series": "KXLOWTCHI",
             "poly_slug": "chicago", "unit": "F"},
    "mia":  {"name": "Miami",          "lat": 25.7617, "lon": -80.1918,
             "high_series": "KXHIGHMIA",  "low_series": "KXLOWTMIA",
             "poly_slug": "miami", "unit": "F"},
    "aus":  {"name": "Austin",         "lat": 30.2672, "lon": -97.7431,
             "high_series": "KXHIGHAUS",  "low_series": "KXLOWTAUS",
             "poly_slug": "austin", "unit": "F"},
    "den":  {"name": "Denver",         "lat": 39.7392, "lon": -104.9903,
             "high_series": "KXHIGHDEN",  "low_series": "KXLOWTDEN",
             "poly_slug": "denver", "unit": "F"},
    "lax":  {"name": "Los Angeles",    "lat": 34.0522, "lon": -118.2437,
             "high_series": "KXHIGHLAX",  "low_series": "KXLOWTLAX",
             "poly_slug": "los-angeles", "unit": "F"},
    "min":  {"name": "Minneapolis",    "lat": 44.9778, "lon": -93.2650,
             "high_series": "KXHIGHTMIN", "low_series": None,
             "poly_slug": "minneapolis", "unit": "F"},
    "phi":  {"name": "Philadelphia",   "lat": 39.9526, "lon": -75.1652,
             "high_series": "KXHIGHPHIL", "low_series": "KXLOWTPHIL",
             "poly_slug": "philadelphia", "unit": "F"},
    "bos":  {"name": "Boston",         "lat": 42.3601, "lon": -71.0589,
             "high_series": "KXHIGHTBOS", "low_series": None,
             "poly_slug": "boston", "unit": "F"},
    "phx":  {"name": "Phoenix",        "lat": 33.4484, "lon": -112.0740,
             "high_series": "KXHIGHTPHX", "low_series": None,
             "poly_slug": "phoenix", "unit": "F"},
    "atl":  {"name": "Atlanta",        "lat": 33.7490, "lon": -84.3880,
             "high_series": "KXHIGHTATL", "low_series": None,
             "poly_slug": "atlanta", "unit": "F"},
    "sea":  {"name": "Seattle",        "lat": 47.6062, "lon": -122.3321,
             "high_series": "KXHIGHTSEA", "low_series": None,
             "poly_slug": "seattle", "unit": "F"},
    "lv":   {"name": "Las Vegas",      "lat": 36.1699, "lon": -115.1398,
             "high_series": "KXHIGHTLV",  "low_series": None,
             "poly_slug": "las-vegas", "unit": "F"},
    "dc":   {"name": "Washington DC",  "lat": 38.9072, "lon": -77.0369,
             "high_series": "KXHIGHTDC",  "low_series": None,
             "poly_slug": "washington-dc", "unit": "F"},
    "dal":  {"name": "Dallas",         "lat": 32.7767, "lon": -96.7970,
             "high_series": "KXHIGHTDAL", "low_series": None,
             "poly_slug": "dallas", "unit": "F"},
    "okc":  {"name": "Oklahoma City",  "lat": 35.4676, "lon": -97.5164,
             "high_series": "KXHIGHTOKC", "low_series": None,
             "poly_slug": "oklahoma-city", "unit": "F"},
    "hou":  {"name": "Houston",        "lat": 29.7604, "lon": -95.3698,
             "high_series": "KXHIGHTHOU", "low_series": None,
             "poly_slug": "houston", "unit": "F"},
    "sat":  {"name": "San Antonio",    "lat": 29.4241, "lon": -98.4936,
             "high_series": "KXHIGHTSATX","low_series": None,
             "poly_slug": "san-antonio", "unit": "F"},
    "sfo":  {"name": "San Francisco",  "lat": 37.7749, "lon": -122.4194,
             "high_series": "KXHIGHTSFO", "low_series": None,
             "poly_slug": "san-francisco", "unit": "F"},
    "nol":  {"name": "New Orleans",    "lat": 29.9511, "lon": -90.0715,
             "high_series": "KXHIGHTNOLA","low_series": None,
             "poly_slug": "new-orleans", "unit": "F"},
}

RAIN_CITIES = {
    "nyc": {"name": "New York City", "lat": 40.7128, "lon": -74.0060, "series": "KXRAINNYC"},
    "sea": {"name": "Seattle",       "lat": 47.6062, "lon": -122.3321, "series": "KXRAINSEA"},
    "sfo": {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194, "series": "KXRAINSFOM"},
}

# ── Caching ───────────────────────────────────────────────────────────────────

def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def cache_get(key: str, ttl_seconds: int):
    """Get cached value if it exists and is fresh. Returns None if stale/missing."""
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        if time.time() - data.get("ts", 0) < ttl_seconds:
            return data["value"]
    except (json.JSONDecodeError, KeyError):
        pass
    return None


def cache_set(key: str, value):
    """Store a value in the cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(key).write_text(json.dumps({"ts": time.time(), "value": value}, default=str))


def cache_invalidate(prefix: str):
    """Invalidate all cache entries matching prefix."""
    for p in CACHE_DIR.glob(f"{prefix}*.json"):
        p.unlink(missing_ok=True)


# ── Market Liquidity / Thickness Analysis ─────────────────────────────────────

def assess_liquidity(market: dict) -> dict:
    """
    Compute liquidity metrics for a Kalshi market.

    Returns dict with spread, volume, open_interest, score (0-100), signal (GREEN/YELLOW/RED).
    """
    def _f(key):
        try:
            return float(market.get(key, 0) or 0)
        except (ValueError, TypeError):
            return 0.0

    yes_bid = _f("yes_bid_dollars") or _f("yes_bid") / 100
    yes_ask = _f("yes_ask_dollars") or _f("yes_ask") / 100
    no_bid = _f("no_bid_dollars") or _f("no_bid") / 100
    no_ask = _f("no_ask_dollars") or _f("no_ask") / 100
    volume = _f("volume_fp") or _f("volume")
    open_interest = _f("open_interest")

    # Bid-ask spread (in dollars, 0-1 scale)
    spread = yes_ask - yes_bid if yes_ask > 0 and yes_bid > 0 else 1.0

    # Score components (0-100 each)
    spread_score = max(0, 100 - spread * 1000)  # 0¢ = 100, 10¢ = 0
    volume_score = min(100, volume / 10)  # $1000 vol = 100
    oi_score = min(100, open_interest / 5)  # 500 OI = 100

    # Weighted total
    total = spread_score * 0.5 + volume_score * 0.3 + oi_score * 0.2

    if total > 70:
        signal = "GREEN"
    elif total > 40:
        signal = "YELLOW"
    else:
        signal = "RED"

    return {
        "spread": round(spread, 3),
        "spread_cents": round(spread * 100, 1),
        "volume": volume,
        "open_interest": open_interest,
        "score": round(total, 1),
        "signal": signal,
        "spread_score": round(spread_score, 1),
        "volume_score": round(volume_score, 1),
        "tradeable": signal != "RED",
    }


# ── Kalshi API Client ─────────────────────────────────────────────────────────

_kalshi_sem = asyncio.Semaphore(2)  # Kalshi rate limits aggressively — max 2 concurrent

async def fetch_kalshi(
    series_ticker: str,
    client: httpx.AsyncClient,
    *,
    status_filter: str | None = None,
    max_pages: int = 5,
    page_limit: int = 200,
    endpoint: str = "markets",
    extra_params: dict | None = None,
    use_cache: bool = True,
) -> list[dict]:
    """
    Universal Kalshi API fetcher with pagination, rate limiting, and caching.
    Replaces 11 duplicate implementations across the codebase.
    """
    cache_key = f"kalshi_{series_ticker}_{status_filter}_{endpoint}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=300)
        if cached is not None:
            return cached

    all_items = []
    cursor = ""

    async with _kalshi_sem:
        for _ in range(max_pages):
            params = {"limit": page_limit}
            if endpoint == "markets":
                params["series_ticker"] = series_ticker
            elif endpoint == "markets/trades":
                params["ticker"] = series_ticker
            if status_filter:
                params["status"] = status_filter
            if cursor:
                params["cursor"] = cursor
            if extra_params:
                params.update(extra_params)

            # Retry with exponential backoff on 429
            resp = None
            for attempt in range(4):
                try:
                    resp = await client.get(f"{KALSHI_API}/{endpoint}", params=params)
                    if resp.status_code == 429:
                        wait = 2 ** attempt + 1  # 2s, 3s, 5s, 9s
                        _log.warning(f"Kalshi 429 for {series_ticker}, retry {attempt+1}/3 in {wait}s")
                        await asyncio.sleep(wait)
                        resp = None
                        continue
                    break
                except httpx.RequestError as e:
                    _log.warning(f"Kalshi connection error for {series_ticker}: {e}")
                    await asyncio.sleep(2)
                    continue

            if resp is None:
                _log.warning(f"Kalshi: gave up after 4 retries for {series_ticker}")
                break

            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as e:
                _log.warning(f"Kalshi HTTP {e.response.status_code} for {series_ticker}")
                break

            data = resp.json()
            items = data.get("markets", data.get("trades", []))
            all_items.extend(items)
            cursor = data.get("cursor", "")
            if not cursor or not items:
                break
            await asyncio.sleep(0.5)  # pace between pages

    if use_cache and all_items:
        cache_set(cache_key, all_items)

    return all_items


# ── Market Price Parser ───────────────────────────────────────────────────────

def parse_prices(m: dict) -> dict:
    """Extract standardized price info from a Kalshi market dict."""
    def _f(key):
        try:
            return float(m.get(key, 0) or 0)
        except (ValueError, TypeError):
            return 0.0

    yes_bid = _f("yes_bid_dollars")
    yes_ask = _f("yes_ask_dollars")
    no_bid = _f("no_bid_dollars")
    no_ask = _f("no_ask_dollars")
    last = _f("last_price_dollars")
    volume = _f("volume_fp")
    mid = (yes_bid + yes_ask) / 2 if yes_bid > 0 and yes_ask > 0 else last

    return {
        "yes_bid": yes_bid, "yes_ask": yes_ask,
        "no_bid": no_bid, "no_ask": no_ask,
        "mid_price": mid, "last_price": last, "volume": volume,
        "ticker": m.get("ticker", ""),
        "status": m.get("status", ""),
        "subtitle": m.get("subtitle", ""),
        "rules": m.get("rules_primary", ""),
        "event_ticker": m.get("event_ticker", ""),
        "result": m.get("result", ""),
    }


# ── Statistical Functions ─────────────────────────────────────────────────────

def norm_cdf(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bracket_prob(center: float, std: float, low: float, high: float) -> float:
    """P(low <= X <= high) for X ~ N(center, std)."""
    if std <= 0:
        return 1.0 if low <= center <= high else 0.0
    return norm_cdf((high - center) / std) - norm_cdf((low - center) / std)


def above_prob(center: float, std: float, threshold: float) -> float:
    """P(X > threshold) for X ~ N(center, std)."""
    if std <= 0:
        return 1.0 if center > threshold else 0.0
    return 1 - norm_cdf((threshold - center) / std)


def below_prob(center: float, std: float, threshold: float) -> float:
    """P(X < threshold) for X ~ N(center, std)."""
    if std <= 0:
        return 1.0 if center < threshold else 0.0
    return norm_cdf((threshold - center) / std)


# ── EV & Kelly Calculator ────────────────────────────────────────────────────

def calculate_edge(
    true_prob: float,
    ask: float,
    bet_size: float = DEFAULT_BET_SIZE,
) -> dict:
    """
    Calculate EV, ROI, and half-Kelly for a YES bet.

    Half-Kelly = (full Kelly) / 2, for conservative sizing.
    """
    if ask <= 0 or ask >= 1:
        return {
            "ev_per_contract": 0, "ev_dollar": 0, "roi_pct": 0,
            "kelly": 0, "contracts": 0,
            "profit_if_win": 0, "loss_if_lose": 0,
        }

    ev = true_prob - ask
    contracts = bet_size / ask
    ev_dollar = ev * contracts
    roi = ev / ask * 100

    # Half-Kelly sizing
    b = (1 - ask) / ask  # net odds
    full_kelly = (b * true_prob - (1 - true_prob)) / b if b > 0 else 0
    half_kelly = max(0, full_kelly / 2)

    return {
        "ev_per_contract": round(ev, 4),
        "ev_dollar": round(ev_dollar, 2),
        "roi_pct": round(roi, 1),
        "kelly": round(half_kelly, 3),
        "contracts": int(contracts),
        "profit_if_win": round((1 - ask) * contracts, 2),
        "loss_if_lose": round(ask * contracts, 2),
    }


# ── NWS Forecast Fetcher ─────────────────────────────────────────────────────

_nws_sem = asyncio.Semaphore(2)  # NWS asks for polite usage

async def get_nws_forecast(
    lat: float, lon: float, client: httpx.AsyncClient, *, use_cache: bool = True
) -> dict | None:
    """
    Get NWS 7-day + hourly forecast.
    Returns {"forecast": ..., "hourly": ...} or None if unavailable.
    """
    cache_key = f"nws_forecast_{lat}_{lon}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=3600)
        if cached is not None:
            return cached

    async with _nws_sem:
        try:
            resp = await client.get(
                f"{NWS_API}/points/{lat},{lon}", headers=NWS_HEADERS
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            points = resp.json()

            await asyncio.sleep(0.1)
            forecast = (await client.get(
                points["properties"]["forecast"], headers=NWS_HEADERS
            )).json()

            await asyncio.sleep(0.1)
            hourly = (await client.get(
                points["properties"]["forecastHourly"], headers=NWS_HEADERS
            )).json()

            result = {"forecast": forecast, "hourly": hourly}
            if use_cache:
                cache_set(cache_key, result)
            return result

        except httpx.HTTPStatusError as e:
            _log.warning(f"NWS HTTP {e.response.status_code} for {lat},{lon}")
            return None
        except httpx.RequestError as e:
            _log.warning(f"NWS connection error for {lat},{lon}: {e}")
            return None


async def get_nws_precip(
    lat: float, lon: float, client: httpx.AsyncClient, *, use_cache: bool = True
) -> dict:
    """
    Get NWS gridpoint precipitation probability + QPF data.
    Returns {date: {max_prob, total_mm, daily_rain_prob}} by date.
    """
    cache_key = f"nws_precip_{lat}_{lon}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=3600)
        if cached is not None:
            return cached

    async with _nws_sem:
        try:
            points = (await client.get(
                f"{NWS_API}/points/{lat},{lon}", headers=NWS_HEADERS
            )).json()
            grid_url = points["properties"]["forecastGridData"]
            await asyncio.sleep(0.1)
            grid = (await client.get(grid_url, headers=NWS_HEADERS)).json()
        except (httpx.HTTPStatusError, httpx.RequestError, KeyError) as e:
            _log.warning(f"NWS precip error for {lat},{lon}: {e}")
            return {}

    pop_values = grid["properties"].get("probabilityOfPrecipitation", {}).get("values", [])
    qpf_values = grid["properties"].get("quantitativePrecipitation", {}).get("values", [])

    by_date: dict[str, dict] = {}
    for entry in pop_values:
        date_str = entry["validTime"][:10]
        prob = entry.get("value") or 0
        if date_str not in by_date:
            by_date[date_str] = {"max_prob": 0, "probs": [], "total_mm": 0}
        by_date[date_str]["max_prob"] = max(by_date[date_str]["max_prob"], prob)
        by_date[date_str]["probs"].append(prob)

    for entry in qpf_values:
        date_str = entry["validTime"][:10]
        mm = entry.get("value") or 0
        if date_str in by_date:
            by_date[date_str]["total_mm"] += mm

    for data in by_date.values():
        max_prob = data["max_prob"]
        total_mm = data["total_mm"]
        if max_prob > 80 and total_mm > 1:
            data["daily_rain_prob"] = round(min(0.90, max_prob / 100 * 1.1), 3)
        elif max_prob > 50:
            data["daily_rain_prob"] = round(max_prob / 100, 3)
        elif total_mm > 0.5:
            data["daily_rain_prob"] = round(max(0.40, max_prob / 100), 3)
        else:
            data["daily_rain_prob"] = round(max_prob / 100 * 0.8, 3)

    if use_cache:
        cache_set(cache_key, by_date)
    return by_date


# ── NWS Forecast Parsers ─────────────────────────────────────────────────────

def parse_daily_highs(forecast_data: dict) -> list[dict]:
    """Extract daily HIGH temps from NWS forecast."""
    highs = []
    for p in forecast_data["forecast"]["properties"]["periods"]:
        if not p.get("isDaytime"):
            continue
        temp = p["temperature"]
        if p.get("temperatureUnit") == "C":
            temp = round(temp * 9 / 5 + 32)
        highs.append({
            "date": p["startTime"][:10],
            "high_f": temp,
            "day": p["name"],
            "forecast": p.get("shortForecast", ""),
            "precip": p.get("probabilityOfPrecipitation", {}).get("value"),
        })
    return highs


def parse_daily_lows(forecast_data: dict) -> list[dict]:
    """Extract daily LOW temps from NWS forecast (nighttime periods)."""
    lows = []
    for p in forecast_data["forecast"]["properties"]["periods"]:
        if p.get("isDaytime"):
            continue
        temp = p["temperature"]
        if p.get("temperatureUnit") == "C":
            temp = round(temp * 9 / 5 + 32)
        lows.append({
            "date": p["startTime"][:10],
            "low_f": temp,
            "day": p["name"],
            "forecast": p.get("shortForecast", ""),
        })
    return lows


def get_hourly_temps(forecast_data: dict, date_str: str) -> list[int]:
    """Get all hourly temps (in F) for a specific date."""
    temps = []
    for p in forecast_data["hourly"]["properties"]["periods"]:
        if p["startTime"][:10] == date_str:
            t = p["temperature"]
            if p.get("temperatureUnit") == "C":
                t = round(t * 9 / 5 + 32)
            temps.append(t)
    return temps


# ── Distribution Builder ─────────────────────────────────────────────────────

def build_temp_distribution(
    forecast_temp: int, hourly_temps: list[int], days_out: int
) -> dict[int, float]:
    """Build probability distribution for actual temperature (in F)."""
    std = NWS_RMSE.get(days_out, 6.5)

    if hourly_temps:
        hourly_extreme = max(hourly_temps)  # or min for lows
        center = hourly_extreme * 0.6 + forecast_temp * 0.4 if days_out <= 1 else forecast_temp
        if len(hourly_temps) >= 6:
            hourly_range = max(hourly_temps) - min(hourly_temps)
            std *= (1 + hourly_range / 100)
    else:
        center = forecast_temp

    dist = {}
    for temp in range(int(center) - 20, int(center) + 21):
        z = (temp - center) / std
        dist[temp] = math.exp(-0.5 * z * z)
    total = sum(dist.values())
    return {t: p / total for t, p in dist.items()}


# ── Canonical Probability Function ────────────────────────────────────────────
#
# ALL probability calculations MUST go through this function.
# No other code path should compute bracket/threshold probabilities.

def compute_bracket_probability(
    bracket_low: float,
    bracket_high: float,
    bracket_type: str,  # "bracket", "above", "below"
    *,
    ensemble_members: list[float] | None = None,
    nws_forecast: float | None = None,
    nws_sigma: float = 3.0,
    hrrr_temps: list[float] | None = None,
    station_obs: dict | None = None,
    is_high: bool = True,
    days_out: int = 1,
) -> float:
    """
    Single canonical function for computing bracket/threshold probabilities.

    ALL code paths must use this function. No exceptions.

    Priority order:
    1. Station obs definitive override (temp already exceeded threshold)
    2. Ensemble member counting (non-parametric, no normalization)
    3. NWS parametric fallback (normal CDF)

    CRITICAL RULES:
    - Thresholds are NEVER normalized (they overlap with brackets)
    - Station obs uses today_high_f for HIGH markets, today_low_f for LOW
    - "below" threshold for HIGH market: if observed high >= threshold, prob = 0
      (temperature records can only go UP, never un-exceed a threshold)
    """

    # ── Step 1: Station obs definitive override ──
    if station_obs:
        if is_high:
            observed_extreme = station_obs.get("today_high_f", station_obs.get("temp_f"))
        else:
            observed_extreme = station_obs.get("today_low_f", station_obs.get("temp_f"))

        high_is_final = station_obs.get("high_is_final", False)

        if observed_extreme is not None:
            if bracket_type == "below":
                # YES = temp below threshold. If observed HIGH already >= threshold,
                # YES is DEAD. The daily high can only go up, never down.
                # This is true AT ANY TIME, not just after peak.
                if is_high and observed_extreme >= bracket_low:
                    return 0.02  # near-zero, not absolute zero for safety
                # If peaked and observed is below threshold, YES is very likely
                if high_is_final and observed_extreme < bracket_low:
                    return 0.95

            elif bracket_type == "above":
                # YES = temp above threshold. If observed HIGH already > threshold,
                # YES is likely (for HIGH markets, high can only go higher).
                if is_high and observed_extreme > bracket_high:
                    return 0.95  # already exceeded
                # If peaked and NOT exceeded, YES is dead
                if is_high and high_is_final and observed_extreme <= bracket_high:
                    return 0.05

            elif bracket_type == "bracket":
                if is_high:
                    if observed_extreme > bracket_high + 4:
                        # Well past this bracket — no chance
                        return 0.02
                    if high_is_final:
                        if bracket_low <= observed_extreme <= bracket_high:
                            return 0.85  # high is in this bracket
                        elif observed_extreme > bracket_high:
                            # Station above bracket, but NWS Climate Report (settlement
                            # source) can differ from METAR station obs by 2-3°F due to
                            # instrument/location/rounding differences. The closer the
                            # station is to the bracket boundary, the more uncertainty.
                            margin = observed_extreme - bracket_high
                            if margin <= 3:
                                # Close call — station barely above bracket. NWS report
                                # could still land in bracket. Don't override — let
                                # ensemble/parametric handle the uncertainty.
                                pass  # fall through to ensemble/NWS computation
                            else:
                                return 0.05  # clearly outside bracket
                        elif observed_extreme < bracket_low:
                            margin = bracket_low - observed_extreme
                            if margin <= 3:
                                pass  # close call — fall through
                            else:
                                return 0.05  # clearly below bracket

    # ── Step 2: Ensemble member counting (non-parametric) ──
    # Only use this path when we have REAL ensemble members (with spread).
    # NWS point forecast copies don't count — they have no spread.
    all_members = []

    if ensemble_members and len(ensemble_members) >= 5:
        all_members.extend(ensemble_members)

    # Add HRRR with appropriate weight (10% for day-0, 5% for day-1)
    if hrrr_temps and days_out <= 1:
        hrrr_extreme = max(hrrr_temps) if is_high else min(hrrr_temps)
        n_copies = 15 if days_out == 0 else 8
        all_members.extend([hrrr_extreme] * n_copies)

    if all_members:
        # We have real ensemble spread — use member counting
        total = len(all_members)
        if bracket_type == "bracket":
            count = sum(1 for m in all_members if bracket_low <= m <= bracket_high)
        elif bracket_type == "above":
            count = sum(1 for m in all_members if m > bracket_low)  # FIX: was bracket_high
        elif bracket_type == "below":
            count = sum(1 for m in all_members if m < bracket_low)
        else:
            count = 0

        ens_prob = count / total

        # Blend with NWS parametric
        if nws_forecast is not None:
            sigma = nws_sigma if nws_sigma > 0 else NWS_RMSE.get(days_out, 3.0)
            if bracket_type == "bracket":
                nws_prob = norm_cdf((bracket_high - nws_forecast) / sigma) - \
                           norm_cdf((bracket_low - nws_forecast) / sigma)
            elif bracket_type == "above":
                nws_prob = 1 - norm_cdf((bracket_low - nws_forecast) / sigma)  # FIX: was bracket_high
            elif bracket_type == "below":
                nws_prob = norm_cdf((bracket_low - nws_forecast) / sigma)
            else:
                nws_prob = 0.5

            if is_high:
                # Tune blend weights from your calibration data
                prob = 0.5 * ens_prob + 0.5 * nws_prob
            else:
                # Tune blend weights from your calibration data
                prob = 0.5 * ens_prob + 0.5 * nws_prob
        else:
            prob = ens_prob

        return max(0.02, min(0.99, prob))

    # ── Step 3: Parametric fallback (NWS normal CDF) ──
    # No ensemble members — use NWS forecast with uncertainty modeled as normal
    if nws_forecast is not None:
        center = float(nws_forecast)
        sigma = nws_sigma if nws_sigma > 0 else NWS_RMSE.get(days_out, 3.0)

        if bracket_type == "bracket":
            p = norm_cdf((bracket_high - center) / sigma) - \
                norm_cdf((bracket_low - center) / sigma)
        elif bracket_type == "above":
            p = 1 - norm_cdf((bracket_low - center) / sigma)  # FIX: was bracket_high
        elif bracket_type == "below":
            p = norm_cdf((bracket_low - center) / sigma)
        else:
            p = 0.5

        return max(0.02, min(0.99, p))

    # No data at all — return uninformative
    return 0.5


# ── Open-Meteo Multi-Model Ensemble ──────────────────────────────────────────
#
# Free API, no key needed. Fetches from multiple weather models and averages
# them for a more accurate forecast than any single model.
#
# Models used:
#   GFS (NOAA)     — 13km, 4x/day, US-focused
#   HRRR (NOAA)    — 3km, hourly, best for short-range US precip
#   ECMWF IFS      — 9km, 2x/day, most accurate global model
#   GEM (Canada)   — 15km, 2x/day, good for northern US

OPEN_METEO_BASE = "https://api.open-meteo.com/v1"
_om_sem = asyncio.Semaphore(3)


async def get_ensemble_forecast(
    lat: float, lon: float, client: httpx.AsyncClient, *, use_cache: bool = True
) -> dict | None:
    """
    Fetch forecasts from multiple weather models via Open-Meteo and combine them.

    Returns {
        "models": {model_name: {date: {"high": F, "low": F, "hourly": [F,...], "precip_prob": [%,...], "precip_mm": [mm,...]}}},
        "ensemble": {date: {"high": F, "low": F, "high_std": F, "low_std": F,
                            "rain_prob": float, "precip_mm": float,
                            "hourly_highs": [F,...], "hourly_lows": [F,...]}},
    }
    """
    cache_key = f"ensemble_{lat:.4f}_{lon:.4f}"
    if use_cache:
        cached = cache_get(cache_key, ttl_seconds=1800)  # 30 min cache
        if cached is not None:
            return cached

    base_params = (f"latitude={lat}&longitude={lon}"
                   f"&hourly=temperature_2m,precipitation_probability,precipitation"
                   f"&temperature_unit=fahrenheit&forecast_days=3&timezone=auto")
    models = {
        "gfs":   f"{OPEN_METEO_BASE}/gfs?{base_params}",
        "ecmwf": f"{OPEN_METEO_BASE}/ecmwf?{base_params}",
        "icon":  f"{OPEN_METEO_BASE}/dwd-icon?{base_params}",
        "gem":   f"{OPEN_METEO_BASE}/gem?{base_params}",
        "hrrr":  (f"{OPEN_METEO_BASE}/forecast?latitude={lat}&longitude={lon}"
                  f"&hourly=temperature_2m,precipitation_probability,precipitation"
                  f"&temperature_unit=fahrenheit&forecast_days=2&timezone=auto"
                  f"&models=gfs_hrrr"),
    }

    results = {}

    async with _om_sem:
        for model_name, url in models.items():
            try:
                resp = await client.get(url)
                if resp.status_code == 429:
                    await asyncio.sleep(2)
                    resp = await client.get(url)
                if resp.status_code != 200:
                    _log.warning(f"Open-Meteo {model_name}: HTTP {resp.status_code}")
                    continue
                data = resp.json()

                hourly = data.get("hourly", {})
                times = hourly.get("time", [])
                temps = hourly.get("temperature_2m", [])
                precip_prob = hourly.get("precipitation_probability", [])
                precip_mm = hourly.get("precipitation", [])

                # Group by date
                by_date = {}
                for idx, t_str in enumerate(times):
                    date = t_str[:10]
                    if date not in by_date:
                        by_date[date] = {"temps": [], "precip_prob": [], "precip_mm": []}
                    if idx < len(temps) and temps[idx] is not None:
                        by_date[date]["temps"].append(temps[idx])
                    if idx < len(precip_prob) and precip_prob[idx] is not None:
                        by_date[date]["precip_prob"].append(precip_prob[idx])
                    if idx < len(precip_mm) and precip_mm[idx] is not None:
                        by_date[date]["precip_mm"].append(precip_mm[idx])

                model_data = {}
                for date, vals in by_date.items():
                    t_list = vals["temps"]
                    if not t_list:
                        continue
                    model_data[date] = {
                        "high": round(max(t_list), 1),
                        "low": round(min(t_list), 1),
                        "hourly": [round(t, 1) for t in t_list],
                        "precip_prob": vals["precip_prob"],
                        "precip_mm": vals["precip_mm"],
                    }

                results[model_name] = model_data
                await asyncio.sleep(0.2)

            except Exception as e:
                _log.warning(f"Open-Meteo {model_name} error: {e}")

    if not results:
        return None

    # Build ensemble (average across models)
    all_dates = set()
    for model_data in results.values():
        all_dates.update(model_data.keys())

    ensemble = {}
    for date in sorted(all_dates):
        highs = []
        lows = []
        all_hourly = []
        rain_probs = []
        precip_mms = []

        for model_name, model_data in results.items():
            if date not in model_data:
                continue
            d = model_data[date]
            highs.append(d["high"])
            lows.append(d["low"])
            all_hourly.append(d["hourly"])
            if d["precip_prob"]:
                # Daily rain probability = P(any hour has rain)
                # = 1 - product(1 - p/100 for each hour)
                hourly_probs = [p / 100 for p in d["precip_prob"] if p > 0]
                if hourly_probs:
                    no_rain = 1.0
                    for hp in hourly_probs:
                        no_rain *= (1 - hp)
                    rain_probs.append(1 - no_rain)
                else:
                    rain_probs.append(0.0)
            if d["precip_mm"]:
                precip_mms.append(sum(d["precip_mm"]))

        if not highs:
            continue

        # Ensemble mean and std
        high_mean = sum(highs) / len(highs)
        low_mean = sum(lows) / len(lows)
        high_std = (sum((h - high_mean) ** 2 for h in highs) / max(len(highs) - 1, 1)) ** 0.5 if len(highs) > 1 else 0
        low_std = (sum((l - low_mean) ** 2 for l in lows) / max(len(lows) - 1, 1)) ** 0.5 if len(lows) > 1 else 0

        # Rain probability: average across models
        rain_prob = sum(rain_probs) / len(rain_probs) if rain_probs else 0
        total_precip = sum(precip_mms) / len(precip_mms) if precip_mms else 0

        ensemble[date] = {
            "high": round(high_mean, 1),
            "low": round(low_mean, 1),
            "high_std": round(high_std, 1),
            "low_std": round(low_std, 1),
            "rain_prob": round(rain_prob, 3),
            "precip_mm": round(total_precip, 1),
            "n_models": len(highs),
            "model_highs": {m: results[m][date]["high"] for m in results if date in results[m]},
            "model_lows": {m: results[m][date]["low"] for m in results if date in results[m]},
        }

    result = {"models": results, "ensemble": ensemble}
    if use_cache:
        cache_set(cache_key, result)
    return result


def build_ensemble_distribution(
    nws_forecast: int,
    ensemble_data: dict | None,
    hourly_temps: list[int],
    days_out: int,
) -> tuple[dict[int, float], float, float]:
    """
    Build probability distribution using NWS + ensemble data.
    Returns (distribution, center, sigma).

    If ensemble data is available, uses model disagreement to better estimate
    uncertainty. Otherwise falls back to NWS-only.
    """
    base_std = NWS_RMSE.get(days_out, 6.5)

    # Start with NWS forecast as center
    center = float(nws_forecast)

    if ensemble_data:
        ens_high = ensemble_data.get("high", nws_forecast)
        model_spread = ensemble_data.get("high_std", 0)
        n_models = ensemble_data.get("n_models", 1)

        # Ensemble mean: weighted average of NWS and Open-Meteo models
        # NWS gets 40% weight (it's the resolution source), models get 60%
        if n_models >= 2:
            center = nws_forecast * 0.4 + ens_high * 0.6
        else:
            center = nws_forecast * 0.6 + ens_high * 0.4

        # Model disagreement informs uncertainty
        # If models disagree by 3°F, add that to our sigma
        if model_spread > 0.5:
            base_std = max(base_std, model_spread * 1.2)

    # Incorporate hourly data
    if hourly_temps:
        hourly_max = max(hourly_temps)
        if days_out <= 1:
            center = center * 0.5 + hourly_max * 0.5
        if len(hourly_temps) >= 6:
            hourly_range = max(hourly_temps) - min(hourly_temps)
            base_std *= (1 + hourly_range / 100)

    # Build distribution
    dist = {}
    for temp in range(int(center) - 20, int(center) + 21):
        z = (temp - center) / base_std
        dist[temp] = math.exp(-0.5 * z * z)
    total = sum(dist.values())
    dist = {t: p / total for t, p in dist.items()}

    return dist, center, base_std


def build_ensemble_rain_prob(
    nws_precip: dict,
    ensemble_data: dict | None,
    date_str: str,
) -> float:
    """
    Combine NWS precipitation data with ensemble model data for better
    rain probability estimate.

    Returns combined rain probability (0-1).
    """
    sources = []
    weights = []

    # NWS source (resolution source — highest weight)
    if date_str in nws_precip:
        nws_prob = nws_precip[date_str].get("daily_rain_prob", 0)
        sources.append(nws_prob)
        weights.append(0.50)  # NWS is resolution source

    # Ensemble source
    if ensemble_data and date_str in ensemble_data.get("ensemble", {}):
        ens = ensemble_data["ensemble"][date_str]
        ens_rain = ens.get("rain_prob", 0)
        ens_mm = ens.get("precip_mm", 0)

        # If ensemble says significant precip, boost probability
        if ens_mm > 2.0:
            ens_rain = max(ens_rain, 0.70)
        elif ens_mm > 0.5:
            ens_rain = max(ens_rain, 0.40)

        sources.append(ens_rain)
        weights.append(0.50)

    if not sources:
        return 0.0

    # Weighted average
    total_weight = sum(weights)
    combined = sum(s * w for s, w in zip(sources, weights)) / total_weight

    return round(combined, 3)


# ── Timing Signal ─────────────────────────────────────────────────────────────



def parse_kalshi_date(date_str: str):
    """
    Parse Kalshi ticker date part (e.g., '26MAR27' = March 27, 2026).
    
    Kalshi format is YYMMMDD (year-month-day), NOT DDMMMYY.
    This was a critical bug: '26MAR26' parsed the same either way,
    but '26MAR27' only works with %y%b%d.
    """
    import datetime
    # Try correct format first: YY-MON-DD
    try:
        return datetime.datetime.strptime(date_str, "%y%b%d").date()
    except ValueError:
        pass
    # Fallback for any edge cases
    try:
        return datetime.datetime.strptime(date_str, "%d%b%y").date()
    except ValueError:
        return None


def get_timing_signal() -> tuple[str, str]:
    """
    Returns (signal_name, color_code) based on current ET hour.
    From historical analysis: 11am-1pm ET = peak mispricing.
    """
    import datetime
    hour_et = (datetime.datetime.utcnow() - datetime.timedelta(hours=4)).hour

    if hour_et in {11, 12, 13}:
        return "OPTIMAL WINDOW", "\033[92m"
    elif 10 <= hour_et <= 15:
        return "GOOD WINDOW", "\033[93m"
    elif hour_et >= 17 or hour_et <= 6:
        return "LOW OPPORTUNITY", "\033[91m"
    else:
        return "MODERATE", "\033[0m"


def print_timing_signal():
    """Print the timing signal to stdout."""
    signal, color = get_timing_signal()
    print(f"\n  {color}>>> {signal} <<<\033[0m")
