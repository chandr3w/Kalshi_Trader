"""
Standalone probability model and sizing logic.

Canonical source for:
  - Temperature bracket probability computation
  - NWS forecast error (RMSE) with GFS bias correction
  - Kelly sizing (correct binary prediction market formula)
  - Edge validation and caps
  - Brier score calibration tracking
  - Market consensus override
"""

import json
import math
from collections import defaultdict
from pathlib import Path


# ── NWS Forecast Error ───────────────────────────────────────────────────────
# RMSE in °F by days ahead.

NWS_RMSE_HIGH = {0: 2.0, 1: 3.0, 2: 4.0, 3: 5.0, 4: 6.0, 5: 6.5, 6: 7.0}  # Calibrate from NWS verification data
NWS_RMSE_LOW  = {0: 2.0, 1: 3.0, 2: 4.0, 3: 5.0, 4: 6.0, 5: 6.5, 6: 7.0}  # Calibrate from NWS verification data

# Legacy (shared with common.py for backward compat)
NWS_RMSE = NWS_RMSE_HIGH

# GFS systematic cold bias on overnight lows
# GFS under-predicts overnight lows by this many °F
GFS_LOW_BIAS = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}  # Calibrate from your own NWS vs actual data


# ── City Predictability ──────────────────────────────────────────────────────

CITY_PREDICTABILITY = {  # Tune per-city based on forecast error analysis
    "sfo": 1.0, "sea": 1.0,
    "phx": 1.0, "lv": 1.0, "atl": 1.0, "nol": 1.0,
    "mia": 1.0, "hou": 1.0, "sat": 1.0, "aus": 1.0,
    "dal": 1.0, "bos": 1.0, "lax": 1.0,
    "chi": 1.0, "min": 1.0, "den": 1.0, "phi": 1.0,
    "nyc": 1.0, "dc": 1.0, "okc": 1.0,
}


# ── Normal Distribution Helpers ──────────────────────────────────────────────

def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bracket_prob(center, std, low, high):
    if std <= 0:
        return 1.0 if low <= center <= high else 0.0
    return norm_cdf((high - center) / std) - norm_cdf((low - center) / std)


def above_prob(center, std, threshold):
    if std <= 0:
        return 1.0 if center > threshold else 0.0
    return 1 - norm_cdf((threshold - center) / std)


def below_prob(center, std, threshold):
    if std <= 0:
        return 1.0 if center < threshold else 0.0
    return norm_cdf((threshold - center) / std)


# ── GFS Bias Correction ─────────────────────────────────────────────────────

def correct_low_forecast(nws_low_f, days_out):
    """
    Correct NWS low temperature forecast for GFS cold bias.

    GFS can systematically under-predict overnight lows.
    Calibrate bias values from your own NWS vs actual data.
    """
    bias = GFS_LOW_BIAS.get(days_out, 2.0)
    return nws_low_f + bias


# ── Sigma Computation ────────────────────────────────────────────────────────

def compute_sigma(base_sigma, days_out, is_low):
    """Sigma controls model selectivity, not just accuracy.

    Tight sigma is intentionally aggressive — concentrates bets on brackets
    far from forecast where the model has real edge. Wide sigma dilutes
    edge across near-forecast brackets that often resolve against us.

    Keep tight sigma for HIGH, use wider RMSE for LOW.
    """
    # Tune this — lower = more confident model, higher = wider uncertainty
    base_sigma = 2.0
    hz = {0: 0.8, 1: 1.0, 2: 1.4}.get(days_out, 1.8)

    if is_low:
        # LOW: use wider RMSE
        return NWS_RMSE_LOW.get(days_out, 6.0)
    else:
        # HIGH: keep tight sigma for selectivity
        return base_sigma * hz


# ── Calibration Correction ────────────────────────────────────────────────────

def calibrate_probability(raw_prob):
    """
    Apply empirical calibration correction based on paper trading data.
    Override this with your own calibration curve.
    """
    return raw_prob  # Implement your own calibration curve from paper trading data


# ── Probability Model ────────────────────────────────────────────────────────

def compute_bracket_probability(
    bracket_low, bracket_high, bracket_type,
    *,
    ensemble_members=None,
    nws_forecast=None,
    nws_sigma=3.0,
    hrrr_temps=None,
    station_obs=None,
    is_high=True,
    days_out=1,
):
    """
    Compute probability of temperature landing in a bracket.
    Priority: Station obs → Ensemble counting → NWS parametric.
    """

    # Station obs override (today only)
    if station_obs:
        if is_high:
            observed = station_obs.get("today_high_f", station_obs.get("temp_f"))
        else:
            observed = station_obs.get("today_low_f", station_obs.get("temp_f"))

        final = station_obs.get("high_is_final", False)

        if observed is not None:
            if bracket_type == "below":
                if is_high and observed >= bracket_low:
                    return 0.02
                if final and observed < bracket_low:
                    return 0.95
            elif bracket_type == "above":
                if is_high and observed > bracket_high:
                    return 0.95
                if is_high and final and observed <= bracket_high:
                    return 0.05
            elif bracket_type == "bracket":
                if is_high:
                    if observed > bracket_high + 4:
                        return 0.02
                    if final:
                        if bracket_low <= observed <= bracket_high:
                            return 0.85
                        margin = abs(observed - (bracket_high if observed > bracket_high else bracket_low))
                        if margin > 3:
                            return 0.05

    # Ensemble member counting
    all_members = []
    if ensemble_members and len(ensemble_members) >= 5:
        all_members.extend(ensemble_members)

    if hrrr_temps and days_out <= 1:
        hrrr_val = max(hrrr_temps) if is_high else min(hrrr_temps)
        n_copies = 15 if days_out == 0 else 8
        all_members.extend([hrrr_val] * n_copies)

    if all_members:
        total = len(all_members)
        if bracket_type == "bracket":
            count = sum(1 for m in all_members if bracket_low <= m <= bracket_high)
        elif bracket_type == "above":
            count = sum(1 for m in all_members if m > bracket_low)  # FIX: was bracket_high (999)
        elif bracket_type == "below":
            count = sum(1 for m in all_members if m < bracket_low)
        else:
            count = 0

        ens_prob = count / total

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

            # Tune ensemble vs NWS blend weights
            if is_high:
                prob = 0.5 * ens_prob + 0.5 * nws_prob
            else:
                prob = 0.5 * ens_prob + 0.5 * nws_prob
        else:
            prob = ens_prob

        return max(0.05, min(0.999, prob))

    # Parametric fallback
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

        raw = max(0.01, min(0.99, p))
        return calibrate_probability(raw)

    return 0.5


# ── Market Consensus Override ────────────────────────────────────────────────

def market_consensus_adjust(model_prob, market_mid):
    """
    When the market strongly disagrees with the model, shrink toward the market.

    Market prices aggregate information from multiple models and real-time
    observations. When the market is 90%+ confident, a single-source model
    is likely wrong.
    """
    if market_mid >= 0.90:
        # Market very confident YES — pull model toward market
        return model_prob * 0.3 + market_mid * 0.7
    elif market_mid <= 0.10:
        # Market very confident NO — pull model toward market
        return model_prob * 0.3 + market_mid * 0.7
    elif market_mid >= 0.80:
        # Market fairly confident — moderate adjustment
        return model_prob * 0.6 + market_mid * 0.4
    elif market_mid <= 0.20:
        return model_prob * 0.6 + market_mid * 0.4
    return model_prob


# ── Edge Validation ──────────────────────────────────────────────────────────

def validate_edge(edge, is_low=False):
    """Cap edges to avoid overconfidence on extreme model outputs."""
    # Cap based on your backtest data
    if is_low:
        return min(edge, 0.20)
    return min(edge, 0.20)


def tiered_min_edge(win_prob):
    """Minimum required edge based on win probability."""
    # Tune minimum edge requirements from P&L data
    if win_prob >= 0.80:
        return 0.03
    elif win_prob >= 0.50:
        return 0.03
    elif win_prob >= 0.20:
        return 0.03
    elif win_prob >= 0.10:
        return 0.03
    elif win_prob >= 0.05:
        return 0.03
    else:
        return 0.03


# ── Kelly Sizing (Correct Binary Prediction Market Formula) ──────────────────

def kelly_no_bet(p_true, p_market, fee_rate=0.02):
    """
    Correct Kelly fraction for a NO bet in a binary prediction market.

    Formula: f* = (p_market - p_true - fee) / p_market

    This is derived from the general Kelly formula f* = (bp - q) / b where:
    - b = odds = (1 - no_price) / no_price = p_market / (1 - p_market)
    - p = P(NO wins) = 1 - p_true
    - q = P(NO loses) = p_true

    The formula naturally handles asymmetric payoffs:
    - NO at $0.90 (p_market=0.10): f* = edge / 0.10 → tiny fraction
    - NO at $0.50 (p_market=0.50): f* = edge / 0.50 → larger fraction

    Returns half-Kelly for safety.
    """
    if p_true >= p_market:
        return 0.0  # no edge on NO side

    raw_edge = p_market - p_true - fee_rate
    if raw_edge <= 0:
        return 0.0

    kelly_f = raw_edge / p_market
    return kelly_f * 0.5  # half-Kelly for safety — adjust fraction based on your risk tolerance


def liquidity_adjusted_max(volume, base_max_fraction=0.20, max_volume_pct=0.10):
    """
    Scale max position size by market depth.

    Deep markets (vol $15K+) get full max_fraction.
    Thin markets (vol $500) get scaled down proportionally.
    Never take more than max_volume_pct of a market's daily volume.

    Args:
        volume: market's daily volume in dollars
        base_max_fraction: max fraction of bankroll (default 20%)
        max_volume_pct: max % of market volume to take (default 10%)

    Returns: adjusted max_fraction (0.0 to base_max_fraction)

    Currently DISABLED (returns base_max_fraction) — enable when
    trading $500+ bankroll where market impact matters.
    """
    # DISABLED for small volumes — uncomment to enable:
    # if volume <= 0:
    #     return base_max_fraction * 0.25  # minimum for unknown volume
    # # Scale: $1K vol → 50% of max, $5K → 80%, $10K+ → 100%
    # depth_scalar = min(1.0, 0.3 + 0.7 * (volume / 10000))
    # return base_max_fraction * depth_scalar
    return base_max_fraction


def kelly_size(edge, entry_price, balance, city_key="nyc",
               risk_multiplier=1.0, max_fraction=0.20, model_prob=None, market_mid=None,
               market_volume=0):
    """
    Position sizing using correct Kelly for binary prediction markets.

    Uses kelly_no_bet() when model_prob and market_mid are available,
    falls back to the payout-ratio approach otherwise.
    """
    if edge <= 0 or entry_price <= 0 or entry_price >= 1 or balance <= 0:
        return 0, 0.0

    # Use correct Kelly formula if we have the raw probabilities
    if model_prob is not None and market_mid is not None:
        kelly_f = kelly_no_bet(model_prob, market_mid)
    else:
        # Fallback: approximate from edge and entry price
        gain = 1.0 - entry_price
        loss = entry_price
        if gain <= 0 or loss <= 0:
            return 0, 0.0
        odds = gain / loss
        win_prob = min(0.95, max(0.01, entry_price + edge))
        loss_prob = 1 - win_prob
        kelly_f = max(0, (win_prob * odds - loss_prob) / odds) * 0.5

    if kelly_f <= 0:
        return 0, 0.0

    # Scale by city predictability and risk state
    city_pred = CITY_PREDICTABILITY.get(city_key, 1.2)
    adjusted = kelly_f / city_pred * risk_multiplier

    # Adjust max fraction by market depth (disabled at small volumes)
    depth_max = liquidity_adjusted_max(market_volume, max_fraction)

    # Cap: max_fraction of bankroll AND scale down for high-entry (bad risk/reward)
    gain = 1.0 - entry_price
    payout_scalar = min(1.0, gain / 0.20)  # full size at 20c+ gain, scale down below
    effective_max = depth_max * payout_scalar

    fraction = min(effective_max, adjusted)

    max_dollars = balance * fraction
    if max_dollars < entry_price:
        return 0, 0.0

    contracts = max(1, int(max_dollars / entry_price))
    return contracts, round(fraction, 4)


# ── Smart Entry Price ────────────────────────────────────────────────────────

def smart_entry_price(no_ask, edge, spread):
    """
    Choose between taker (fill at ask) and maker (post below ask).

    Kalshi microstructure research: makers earn +1.12%, takers lose -1.12%.
    High-edge trades should fill immediately (taker). Lower-edge trades
    should try to save 1-2c by posting as maker.
    """
    if edge >= 0.20 or spread <= 0.02:
        return no_ask  # taker — just fill
    elif edge >= 0.10:
        return max(0.02, no_ask - 0.01)  # 1c improvement
    else:
        return max(0.02, no_ask - 0.02)  # 2c improvement


# ── Brier Score Calibration ─────────────────────────────────────────────────

class CalibrationTracker:
    """Track model calibration using Brier Score.

    Brier Score = (1/N) * Σ(forecast - outcome)²
    Lower is better. 0 = perfect, 1 = worst.
    """

    def __init__(self, save_path=None):
        self.predictions = []  # (model_prob, actual_outcome, metadata)
        self.save_path = save_path or Path(__file__).parent.parent / ".cache" / "calibration.jsonl"

    def record(self, model_prob, outcome, ticker="", city="", edge=0, is_low=False):
        """Record a prediction and its outcome. outcome: 1.0=YES, 0.0=NO."""
        entry = {
            "model_prob": round(model_prob, 4),
            "outcome": outcome,
            "ticker": ticker,
            "city": city,
            "edge": round(edge, 4),
            "is_low": is_low,
        }
        self.predictions.append((model_prob, outcome))

        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.save_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def brier_score(self):
        if not self.predictions:
            return None
        return sum((p - o) ** 2 for p, o in self.predictions) / len(self.predictions)

    def calibration_curve(self, n_bins=10):
        """Returns dict of {bin_center: {predicted, actual, count}}."""
        bins = defaultdict(lambda: {"pred": [], "actual": []})
        for p, o in self.predictions:
            idx = min(int(p * n_bins), n_bins - 1)
            bins[idx]["pred"].append(p)
            bins[idx]["actual"].append(o)
        return {
            round((k + 0.5) / n_bins, 2): {
                "predicted": round(sum(v["pred"]) / len(v["pred"]), 3),
                "actual": round(sum(v["actual"]) / len(v["actual"]), 3),
                "count": len(v["pred"]),
            }
            for k, v in sorted(bins.items()) if v["pred"]
        }

    def summary(self):
        bs = self.brier_score()
        n = len(self.predictions)
        if n == 0:
            return "No predictions recorded"
        wins = sum(1 for _, o in self.predictions if o > 0.5)
        return f"Brier: {bs:.4f} | {n} predictions | {wins}W/{n-wins}L"
