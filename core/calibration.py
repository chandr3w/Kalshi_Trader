"""
Brier Score Calibration Tracker

Logs every prediction + outcome. Measures if the model is calibrated.
Auto-adjusts sigma if miscalibrated over time.

Usage:
    # Log a prediction
    cal.log("KXHIGHNY-26MAR26-B69.5", predicted_prob=0.34, city="NYC")

    # After resolution, record outcome
    cal.resolve("KXHIGHNY-26MAR26-B69.5", won=True)

    # Check calibration
    cal.report()
"""

import datetime
import json
import math
from collections import defaultdict
from pathlib import Path

DATA_FILE = Path(__file__).parent.parent / "calibration_data.json"


def _load() -> list[dict]:
    if DATA_FILE.exists():
        try:
            return json.loads(DATA_FILE.read_text())
        except json.JSONDecodeError:
            return []
    return []


def _save(records: list[dict]):
    DATA_FILE.write_text(json.dumps(records, indent=2, default=str))


def log_prediction(
    ticker: str,
    predicted_prob: float,
    city: str = "",
    bracket: str = "",
    side: str = "",
    model_type: str = "ensemble",
    n_members: int = 0,
    nws_forecast: float = 0,
):
    """Log a prediction before resolution."""
    records = _load()
    records.append({
        "ticker": ticker,
        "predicted_prob": round(predicted_prob, 4),
        "city": city,
        "bracket": bracket,
        "side": side,
        "model_type": model_type,
        "n_members": n_members,
        "nws_forecast": nws_forecast,
        "timestamp": datetime.datetime.now().isoformat(),
        "resolved": False,
        "outcome": None,
    })
    _save(records)


def resolve(ticker: str, won: bool):
    """Record whether a prediction was correct."""
    records = _load()
    for r in records:
        if r["ticker"] == ticker and not r.get("resolved"):
            r["resolved"] = True
            r["outcome"] = 1 if won else 0
            r["resolved_at"] = datetime.datetime.now().isoformat()
            break
    _save(records)


def bulk_resolve(resolutions: dict[str, bool]):
    """Resolve many tickers at once. {ticker: won}."""
    records = _load()
    for r in records:
        if r["ticker"] in resolutions and not r.get("resolved"):
            r["resolved"] = True
            r["outcome"] = 1 if resolutions[r["ticker"]] else 0
            r["resolved_at"] = datetime.datetime.now().isoformat()
    _save(records)


def brier_score(records: list[dict] | None = None) -> float:
    """
    Compute Brier score on resolved predictions.
    Perfect = 0.0, random = 0.25, useless > 0.25.
    """
    if records is None:
        records = _load()
    resolved = [r for r in records if r.get("resolved") and r.get("outcome") is not None]
    if not resolved:
        return -1
    return sum((r["predicted_prob"] - r["outcome"]) ** 2 for r in resolved) / len(resolved)


def calibration_curve(records: list[dict] | None = None, n_bins: int = 10) -> list[dict]:
    """
    Compute calibration curve: for each probability bin,
    what fraction actually occurred?

    Perfect calibration: bin 30-40% → 35% actual occurrence.
    """
    if records is None:
        records = _load()
    resolved = [r for r in records if r.get("resolved") and r.get("outcome") is not None]
    if not resolved:
        return []

    bins = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        in_bin = [r for r in resolved if lo <= r["predicted_prob"] < hi]
        if in_bin:
            actual_rate = sum(r["outcome"] for r in in_bin) / len(in_bin)
            predicted_avg = sum(r["predicted_prob"] for r in in_bin) / len(in_bin)
            bins.append({
                "bin": f"{lo*100:.0f}-{hi*100:.0f}%",
                "predicted": round(predicted_avg * 100, 1),
                "actual": round(actual_rate * 100, 1),
                "count": len(in_bin),
                "gap": round((actual_rate - predicted_avg) * 100, 1),
            })
    return bins


def sigma_adjustment(records: list[dict] | None = None) -> float:
    """
    Compute a sigma multiplier based on calibration.
    If we're overconfident (predict 80% but only 60% happens): widen sigma → mult > 1.0
    If we're underconfident (predict 30% but 50% happens): tighten sigma → mult < 1.0

    Returns multiplier to apply to NWS_RMSE sigma.
    """
    if records is None:
        records = _load()
    resolved = [r for r in records if r.get("resolved") and r.get("outcome") is not None]
    if len(resolved) < 20:
        return 1.0  # Not enough data

    bs = brier_score(resolved)
    # Baseline: what would random guessing give?
    # For calibrated model, Brier ≈ 0.12-0.18 is good
    if bs < 0.15:
        return 0.95  # Slightly tighten — we're well calibrated
    elif bs < 0.20:
        return 1.0   # Good — no adjustment
    elif bs < 0.25:
        return 1.10  # Slightly widen — we're off
    else:
        return 1.25  # Significantly widen — we're poorly calibrated


def report():
    """Print full calibration report."""
    records = _load()
    resolved = [r for r in records if r.get("resolved")]
    unresolved = [r for r in records if not r.get("resolved")]

    print(f"\n  {'='*70}")
    print(f"  CALIBRATION REPORT — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  {'='*70}")
    print(f"    Total predictions:  {len(records)}")
    print(f"    Resolved:           {len(resolved)}")
    print(f"    Pending:            {len(unresolved)}")

    if resolved:
        bs = brier_score(resolved)
        wins = sum(1 for r in resolved if r["outcome"] == 1)
        print(f"    Win rate:           {wins}/{len(resolved)} ({wins/len(resolved)*100:.0f}%)")
        print(f"    Brier score:        {bs:.4f}", end="")
        if bs < 0.15:
            print(" (EXCELLENT)")
        elif bs < 0.20:
            print(" (GOOD)")
        elif bs < 0.25:
            print(" (FAIR)")
        else:
            print(" (POOR — model needs adjustment)")

        adj = sigma_adjustment(resolved)
        print(f"    Sigma adjustment:   {adj:.2f}x")

        # Calibration curve
        curve = calibration_curve(resolved)
        if curve:
            print(f"\n    CALIBRATION CURVE:")
            print(f"    {'Bin':<12} {'Predicted':>10} {'Actual':>10} {'Gap':>8} {'Count':>6}")
            print(f"    {'-'*12} {'-'*10} {'-'*10} {'-'*8} {'-'*6}")
            for b in curve:
                gap_color = "\033[92m" if abs(b["gap"]) < 5 else "\033[93m" if abs(b["gap"]) < 10 else "\033[91m"
                print(f"    {b['bin']:<12} {b['predicted']:>9.1f}% {b['actual']:>9.1f}% "
                      f"{gap_color}{b['gap']:>+7.1f}%\033[0m {b['count']:>6}")

        # By city
        by_city = defaultdict(lambda: {"wins": 0, "total": 0, "brier": []})
        for r in resolved:
            city = r.get("city", "unknown")
            by_city[city]["total"] += 1
            if r["outcome"] == 1:
                by_city[city]["wins"] += 1
            by_city[city]["brier"].append((r["predicted_prob"] - r["outcome"]) ** 2)

        if by_city:
            print(f"\n    BY CITY:")
            for city, data in sorted(by_city.items(), key=lambda x: -x[1]["total"]):
                wr = data["wins"] / data["total"] * 100
                bs_city = sum(data["brier"]) / len(data["brier"])
                print(f"      {city:<20} {data['total']:>3} trades  WR: {wr:.0f}%  Brier: {bs_city:.3f}")

    else:
        print("    No resolved predictions yet. Run eval after market resolution.")

    print()


if __name__ == "__main__":
    report()
