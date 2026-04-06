"""
Position recycler — sells won/resolved positions to free capital and city exposure.

Separated from quant_engine.py for clarity. Two modes:
1. Recycle WON positions: sell positions where market has moved to near-certainty
   (mid <= 0.05 for NO bets = bracket almost certainly won't hit = we won).
   These are "free money" sitting locked up — sell at bid-1c to reclaim cash.

2. Recycle worst-edge positions: sell the lowest-edge position when a better
   opportunity exists and budget is exhausted.
"""

import asyncio
import datetime
import time as _time

from common import (
    WEATHER_CITIES, parse_prices,
    get_nws_forecast, parse_daily_highs, parse_daily_lows,
    compute_bracket_probability,
)
from model import compute_sigma
from weather_portfolio_engine import (
    auth_headers, BASE_URL, RISK_LIMITS,
)

RATE_DELAY = 0.25  # match engine rate limit


async def recycle_won_positions(client, api_key, api_secret, state):
    """
    Sell positions that have effectively won (NO bets where mid <= 0.05).

    When a NO bet's market mid drops below 5%, the bracket is almost certainly
    not going to be the right temperature. Selling at the bid locks in ~95%
    of the max gain and frees cash + city exposure for new trades.

    Returns: total proceeds from sales.
    """
    proceeds = 0

    for ticker, pos in list(state.positions.items()):
        prices = state.cached_prices.get(ticker)
        if not prices:
            continue

        mid = prices.get("mid_price", 0.5)
        side = pos["side"]

        # For NO bets: mid <= 0.05 means YES is nearly dead, NO has won
        # For YES bets: mid >= 0.95 means YES has won
        is_won = (side == "no" and mid <= 0.05) or (side == "yes" and mid >= 0.95)

        if not is_won:
            continue

        qty = pos["qty"]
        entry = pos["entry"]

        # Sell at bid (or bid-1c for quick fill)
        our_bid = prices.get("no_bid", 0) if side == "no" else prices.get("yes_bid", 0)
        if our_bid < 0.01:
            # No bid — try selling at 0.99 (near parity)
            our_bid = 0.99

        sell_cents = max(1, int(our_bid * 100))

        path = "/trade-api/v2/portfolio/orders"
        headers = auth_headers(api_key, api_secret, "POST", path)
        body = {
            "ticker": ticker, "action": "sell", "side": side,
            "count": qty, "type": "limit",
        }
        body["yes_price" if side == "yes" else "no_price"] = sell_cents

        await asyncio.sleep(RATE_DELAY)
        try:
            resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
            if resp.status_code < 300:
                sale_price = sell_cents / 100
                pnl = (sale_price - entry) * qty
                proceeds += sale_price * qty
                state.daily_sells += 1

                state.log(f"RECYCLE WON {side.upper()} {qty}x {ticker} @${sale_price:.2f} "
                          f"P&L: ${pnl:+.2f} (mid was ${mid:.2f})")

                state.log_trade("sell", ticker, side, qty, sale_price, 0, 0,
                                mid, reason="recycle_won",
                                extra={"pnl": round(pnl, 2)})

                # Clean up state
                if ticker in state.positions:
                    del state.positions[ticker]
                state.sold_tickers[ticker] = {"ts": _time.time(), "reason": "recycle_won"}
                state.entry_probs.pop(ticker, None)
                state.entry_edges.pop(ticker, None)

                # Reduce city exposure
                from quant_engine import parse_ticker_info
                info = parse_ticker_info(ticker)
                if info:
                    ck = info["city_key"]
                    state.city_daily_exposure[ck] = max(0, state.city_daily_exposure[ck] - pos.get("exposure", entry * qty))
            else:
                state.log(f"  Recycle sell failed {ticker}: {resp.text[:60]}")
        except Exception as e:
            state.log(f"  Recycle sell error {ticker}: {e}")

    return proceeds


async def recycle_worst_for_better(client, api_key, api_secret, state, new_edge,
                                   min_advantage=0.05):
    """
    Sell the worst-edge position to make room for a better opportunity.

    Kelly-based recycling (Browne & Whitt 1996):
    When a new opportunity has positive Kelly fraction and an existing position
    has zero or negative Kelly, capital should be redeployed.

    Tune min_positions, min_advantage, and max_worst_edge from your calibration data.

    Returns: proceeds from the sale (0 if nothing recycled).
    """
    if len(state.positions) < 3:  # Tune minimum position count from calibration
        return 0

    worst_ticker = None
    worst_edge = float("inf")
    worst_prices = None

    for ticker, pos in state.positions.items():
        prices = state.cached_prices.get(ticker)
        if not prices:
            continue

        from quant_engine import parse_ticker_info
        info = parse_ticker_info(ticker)
        if not info:
            continue

        ck = info["city_key"]
        city = WEATHER_CITIES.get(ck)
        if not city:
            continue

        days_out = (info["date"] - datetime.date.today()).days
        if days_out < 0:
            cur_edge = -1.0  # expired
        else:
            nws = await get_nws_forecast(city["lat"], city["lon"], client, use_cache=True)
            if not nws:
                cur_edge = float("inf")
            else:
                is_low = info["is_low"]
                if is_low:
                    dh = next((l for l in parse_daily_lows(nws)
                               if l["date"] == info["date"].isoformat()), None)
                    ft = dh["low_f"] if dh else None
                else:
                    dh = next((h for h in parse_daily_highs(nws)
                               if h["date"] == info["date"].isoformat()), None)
                    ft = dh["high_f"] if dh else None

                if ft is None:
                    cur_edge = float("inf")
                else:
                    sigma = compute_sigma(RISK_LIMITS.get("optimal_sigma", 1.9), days_out, is_low)
                    members = state.ensemble_cache.get(ck, {}).get(
                        info["date"].isoformat(), [])
                    obs = state.station_cache.get(ck) if days_out == 0 else None

                    prob = compute_bracket_probability(
                        info["low"], info["high"], info["type"],
                        ensemble_members=members if members else None,
                        nws_forecast=ft, nws_sigma=sigma,
                        station_obs=obs, is_high=not is_low, days_out=days_out,
                    )
                    fee_rate = RISK_LIMITS.get("kalshi_fee_rate", 0.02)
                    mid = prices["mid_price"]
                    cur_edge = mid - prob - fee_rate

        if cur_edge < worst_edge:
            worst_edge = cur_edge
            worst_ticker = ticker
            worst_prices = prices

    if worst_ticker is None:
        return 0

    if new_edge - worst_edge < min_advantage:
        return 0

    if worst_edge > 0.05:
        state.log(f"  Recycle skip: worst {worst_ticker} still has {worst_edge*100:.1f}% edge (>5%)")
        return 0

    pos = state.positions[worst_ticker]
    side = pos["side"]
    qty = pos["qty"]
    entry = pos["entry"]

    our_bid = worst_prices.get("no_bid" if side == "no" else "yes_bid", 0)
    if our_bid < 0.01:
        return 0

    sell_cents = max(1, int(our_bid * 100))

    path = "/trade-api/v2/portfolio/orders"
    headers = auth_headers(api_key, api_secret, "POST", path)
    body = {
        "ticker": worst_ticker, "action": "sell", "side": side,
        "count": qty, "type": "limit",
    }
    body["yes_price" if side == "yes" else "no_price"] = sell_cents

    await asyncio.sleep(RATE_DELAY)
    try:
        resp = await client.post(f"{BASE_URL}{path}", headers=headers, json=body)
        if resp.status_code < 300:
            sale_price = sell_cents / 100
            pnl = (sale_price - entry) * qty
            proceeds = sale_price * qty
            state.daily_sells += 1

            state.log(f"RECYCLED {side.upper()} {qty}x {worst_ticker} @${sale_price:.2f} "
                      f"P&L: ${pnl:+.2f} — edge {worst_edge*100:.1f}% → freeing for {new_edge*100:.1f}%")
            state.log_trade("sell", worst_ticker, side, qty, sale_price, worst_edge, 0,
                            worst_prices["mid_price"], reason="recycled_for_better_edge",
                            extra={"pnl": round(pnl, 2), "new_edge": round(new_edge, 3)})

            del state.positions[worst_ticker]
            state.sold_tickers[worst_ticker] = {"ts": _time.time(), "reason": "recycled"}
            state.entry_probs.pop(worst_ticker, None)
            state.entry_edges.pop(worst_ticker, None)
            state.sell_warnings.pop(worst_ticker, None)

            # Reduce city exposure
            from quant_engine import parse_ticker_info
            info = parse_ticker_info(worst_ticker)
            if info:
                ck = info["city_key"]
                state.city_daily_exposure[ck] = max(0, state.city_daily_exposure[ck] - pos.get("exposure", entry * qty))

            return proceeds
        else:
            state.log(f"  Recycle sell failed {worst_ticker}: {resp.text[:60]}")
    except Exception as e:
        state.log(f"  Recycle sell error: {e}")

    return 0
