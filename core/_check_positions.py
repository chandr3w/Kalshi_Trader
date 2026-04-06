#!/usr/bin/env python3
"""Quick diagnostic: show current Kalshi positions with market data."""
import json, httpx, os, time, sys
sys.path.insert(0, ".")
from common import parse_prices
from weather_portfolio_engine import get_credentials, auth_headers, BASE_URL

# Credentials loaded from environment or keyfile — see get_credentials()
api_key, api_secret = get_credentials()

# Raw dump of ALL market_positions
with httpx.Client(timeout=20) as client:
    path = "/trade-api/v2/portfolio/positions"
    headers = auth_headers(api_key, api_secret, "GET", path)
    resp = client.get(BASE_URL + path, headers=headers, params={"limit": 200})
    data = resp.json()
    mps = data.get("market_positions", [])
    print("ALL MARKET POSITIONS:")
    for mp in mps:
        pfp = float(mp.get("position_fp", 0))
        exp = float(mp.get("market_exposure_dollars", 0))
        ticker = mp.get("ticker", "")
        traded = float(mp.get("total_traded_dollars", 0))
        print("  %s  pfp=%+.0f  exp=$%.2f  traded=$%.2f" % (ticker, pfp, exp, traded))
    print()
    print("EVENT POSITIONS:")
    for ep in data.get("event_positions", []):
        print("  %s  exp=$%s  cost=$%s" % (
            ep.get("event_ticker", ""), ep.get("event_exposure_dollars", "0"), ep.get("total_cost_dollars", "0")))
    print()

with httpx.Client(timeout=20) as client:
    # Balance
    path = "/trade-api/v2/portfolio/balance"
    headers = auth_headers(api_key, api_secret, "GET", path)
    resp = client.get(f"{BASE_URL}{path}", headers=headers)
    bal = resp.json()
    print(f"Balance: ${bal.get('balance', 0)/100:.2f}  "
          f"Available: ${bal.get('available_balance', 0)/100:.2f}  "
          f"Bonus: ${bal.get('bonus_balance', 0)/100:.2f}")

    # Positions
    path = "/trade-api/v2/portfolio/positions"
    headers = auth_headers(api_key, api_secret, "GET", path)
    resp = client.get(f"{BASE_URL}{path}", headers=headers, params={"limit": 100})
    data = resp.json()
    positions = [p for p in data.get("market_positions", []) if p.get("market_position", 0) != 0]
    print(f"\nOpen positions: {len(positions)}")

    for pos in positions:
        ticker = pos["ticker"]
        pfp = pos["market_position"]
        exp = abs(pos.get("total_traded", 0))
        side = "yes" if pfp > 0 else "no"
        qty = abs(pfp)
        entry = exp / qty if qty > 0 else 0

        time.sleep(0.3)
        resp2 = client.get(f"{BASE_URL}/trade-api/v2/markets/{ticker}")
        if resp2.status_code != 200:
            print(f"  {ticker}: FETCH ERROR {resp2.status_code}")
            continue
        mkt = resp2.json().get("market", resp2.json())
        prices = parse_prices(mkt)
        mid = prices["mid_price"]
        no_value = 1 - mid
        our_value = mid if side == "yes" else no_value
        unrealized_pct = (our_value - entry) / entry * 100 if entry > 0 else 0
        our_bid = prices.get("no_bid", 0) if side == "no" else prices.get("yes_bid", 0)
        title = mkt.get("title", "")[:60]
        result = mkt.get("result", "")
        status = mkt.get("status", "active")

        flag = ""
        if unrealized_pct >= 40: flag = " <<<< TP SHOULD FIRE"
        elif result: flag = f" <<<< RESULT={result}"
        elif unrealized_pct <= -20: flag = " <<<< DEEP LOSS"

        print(f"\n  {ticker}")
        print(f"    {side} {qty}x @${entry:.2f} | mid={mid:.2f} val=${our_value:.2f} | "
              f"unreal={unrealized_pct:+.1f}% | bid=${our_bid:.2f} | {status}{flag}")
        print(f"    {title}")

    # Recent fills
    path = "/trade-api/v2/portfolio/fills"
    headers = auth_headers(api_key, api_secret, "GET", path)
    resp = client.get(f"{BASE_URL}{path}", headers=headers, params={"limit": 10})
    fills = resp.json().get("fills", [])
    print(f"\n\nRecent fills ({len(fills)}):")
    for f in fills[:10]:
        t = f.get("ticker", "")
        action = f.get("action", "")
        side = f.get("side", "")
        count = f.get("count", 0)
        price = f.get("yes_price", f.get("no_price", 0))
        ts = f.get("created_time", "")[:19]
        print(f"  {ts}  {action} {side} {count}x {t} @{price}c")
