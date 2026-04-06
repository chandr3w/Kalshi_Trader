"""
10-Point Pre-Trade Risk Gate + Drawdown Circuit Breaker

Every order must pass ALL checks before execution.
Any single failure blocks the trade.

Inspired by dylanpersonguy/Fully-Autonomous-Polymarket-AI-Trading-Bot (15 checks)
Adapted for Kalshi weather markets.
"""

import datetime
import json
from pathlib import Path

from common import assess_liquidity

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_LIMITS = {
    # Circuit breakers
    "daily_loss_limit": 50.0,        # $ max loss per day before halt
    "max_drawdown_pct": 100.0,       # % drawdown from peak before halt (effectively disabled)

    # Position limits
    "max_open_positions": 100,        # total positions across all cities
    "max_single_bracket_pct": 10.0,   # % of bankroll on one bracket
    "max_city_pct": 20.0,             # % of bankroll on one city
    "max_portfolio_pct": 100.0,       # deploy all available capital — user accepts full loss risk

    # Trade quality
    "min_edge_yes": 5.0,              # % minimum edge for YES trades — tune from calibration
    "min_edge_no": 5.0,               # % minimum edge for NO trades — tune from calibration
    "min_liquidity_score": 20,        # 0-100, below = RED — tune from calibration
    "max_spread_cents": 10,           # max bid-ask spread in cents — tune from calibration
}

# Drawdown heat levels
HEAT_LEVELS = {
    0: {"name": "NORMAL",   "max_dd": 100.0, "kelly_mult": 1.0,  "color": "\033[92m"},
    1: {"name": "NORMAL",   "max_dd": 100.0, "kelly_mult": 1.0,  "color": "\033[92m"},
    2: {"name": "NORMAL",   "max_dd": 100.0, "kelly_mult": 1.0,  "color": "\033[92m"},
    3: {"name": "NORMAL",   "max_dd": 100.0, "kelly_mult": 1.0,  "color": "\033[92m"},
}

STATE_FILE = Path(__file__).parent.parent / "risk_state.json"


# ── State Management ──────────────────────────────────────────────────────────

def load_risk_state() -> dict:
    """Load persistent risk state (peak equity, daily P&L, etc.)."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except (json.JSONDecodeError, KeyError):
            pass
    return {
        "peak_equity": 0,
        "daily_pnl": 0,
        "daily_pnl_date": "",
        "kill_switch": False,
        "total_trades": 0,
        "total_pnl": 0,
        "positions_count": 0,
    }


def save_risk_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def get_heat_level(drawdown_pct: float) -> int:
    """Determine drawdown heat level. Always 0 (no throttling)."""
    return 0


# ── Risk Gate ─────────────────────────────────────────────────────────────────

class RiskGate:
    """10-point pre-trade risk checker."""

    def __init__(self, limits: dict | None = None):
        self.limits = {**DEFAULT_LIMITS, **(limits or {})}
        self.state = load_risk_state()
        self.checks_passed = 0
        self.checks_failed = 0
        self.blocked_reasons = []

    def update_equity(self, current_equity: float):
        """Update peak equity and drawdown tracking."""
        self.state["current_equity"] = current_equity
        if current_equity > self.state.get("peak_equity", 0):
            self.state["peak_equity"] = current_equity

        # Reset daily P&L if new day
        today = datetime.date.today().isoformat()
        if self.state.get("daily_pnl_date") != today:
            self.state["daily_pnl"] = 0
            self.state["daily_pnl_date"] = today

        save_risk_state(self.state)

    def record_trade_pnl(self, pnl: float):
        """Record a trade's P&L."""
        self.state["daily_pnl"] = self.state.get("daily_pnl", 0) + pnl
        self.state["total_pnl"] = self.state.get("total_pnl", 0) + pnl
        self.state["total_trades"] = self.state.get("total_trades", 0) + 1
        save_risk_state(self.state)

    @property
    def drawdown_pct(self) -> float:
        peak = self.state.get("peak_equity", 0)
        if peak <= 0:
            return 0
        current = self.state.get("current_equity", peak)
        return max(0, (peak - current) / peak * 100)

    @property
    def heat_level(self) -> int:
        return get_heat_level(self.drawdown_pct)

    @property
    def kelly_multiplier(self) -> float:
        return HEAT_LEVELS[self.heat_level]["kelly_mult"]

    def check_trade(
        self,
        *,
        side: str,
        edge_pct: float,
        cost: float,
        bankroll: float,
        city_exposure: float,
        total_exposure: float,
        open_positions: int,
        market_data: dict | None = None,
    ) -> tuple[bool, list[str]]:
        """
        Run all 10 risk checks on a proposed trade.
        Returns (pass: bool, reasons: list[str]).
        """
        reasons = []

        # 1. Kill switch
        if self.state.get("kill_switch"):
            reasons.append("KILL SWITCH active — trading halted")
            return False, reasons

        # 2. Drawdown heat level
        level = self.heat_level
        if level >= 3:
            reasons.append(f"DRAWDOWN HALT — {self.drawdown_pct:.1f}% drawdown (limit: {self.limits['max_drawdown_pct']}%)")
            return False, reasons

        # 3. Daily loss limit
        daily_pnl = self.state.get("daily_pnl", 0)
        if daily_pnl <= -self.limits["daily_loss_limit"]:
            reasons.append(f"DAILY LOSS LIMIT — today's P&L: ${daily_pnl:.2f} (limit: -${self.limits['daily_loss_limit']:.0f})")
            return False, reasons

        # 4. Max open positions
        if open_positions >= self.limits["max_open_positions"]:
            reasons.append(f"MAX POSITIONS — {open_positions} open (limit: {self.limits['max_open_positions']})")

        # 5. Minimum edge
        min_edge = self.limits["min_edge_yes"] if side.upper() == "YES" else self.limits["min_edge_no"]
        if edge_pct < min_edge:
            reasons.append(f"LOW EDGE — {edge_pct:.1f}% (min: {min_edge:.0f}% for {side})")

        # 6. Liquidity check
        if market_data:
            liq = assess_liquidity(market_data)
            if liq["score"] < self.limits["min_liquidity_score"]:
                reasons.append(f"ILLIQUID — score {liq['score']:.0f} (min: {self.limits['min_liquidity_score']})")

        # 7. Max spread
        if market_data:
            liq = assess_liquidity(market_data)
            spread_cents = liq.get("spread_cents", 99)
            if spread_cents > self.limits["max_spread_cents"]:
                reasons.append(f"WIDE SPREAD — {spread_cents}¢ (max: {self.limits['max_spread_cents']}¢)")

        # 8. Max single bracket exposure
        if bankroll > 0:
            bracket_pct = cost / bankroll * 100
            if bracket_pct > self.limits["max_single_bracket_pct"]:
                reasons.append(f"BRACKET EXPOSURE — {bracket_pct:.1f}% of bankroll (max: {self.limits['max_single_bracket_pct']}%)")

        # 9. Max city exposure
        if bankroll > 0:
            city_pct = (city_exposure + cost) / bankroll * 100
            if city_pct > self.limits["max_city_pct"]:
                reasons.append(f"CITY EXPOSURE — {city_pct:.1f}% of bankroll (max: {self.limits['max_city_pct']}%)")

        # 10. Max portfolio exposure
        if bankroll > 0:
            port_pct = (total_exposure + cost) / bankroll * 100
            if port_pct > self.limits["max_portfolio_pct"]:
                reasons.append(f"PORTFOLIO EXPOSURE — {port_pct:.1f}% of bankroll (max: {self.limits['max_portfolio_pct']}%)")

        passed = len(reasons) == 0
        if passed:
            self.checks_passed += 1
        else:
            self.checks_failed += 1
            self.blocked_reasons.extend(reasons)

        return passed, reasons

    def print_status(self):
        """Print current risk status."""
        level = self.heat_level
        heat = HEAT_LEVELS[level]
        dd = self.drawdown_pct
        daily = self.state.get("daily_pnl", 0)

        print(f"\n  RISK STATUS:")
        print(f"    Heat level:  {heat['color']}{heat['name']}\033[0m (level {level}/3)")
        print(f"    Drawdown:    {dd:.1f}%")
        print(f"    Daily P&L:   ${daily:+.2f} (limit: -${self.limits['daily_loss_limit']:.0f})")
        print(f"    Kelly mult:  {heat['kelly_mult']:.0%}")
        print(f"    Kill switch: {'ON' if self.state.get('kill_switch') else 'OFF'}")
        print(f"    Checks:      {self.checks_passed} passed, {self.checks_failed} blocked")
        if self.blocked_reasons:
            unique = list(set(self.blocked_reasons))[:5]
            print(f"    Top blocks:  {', '.join(unique)}")

    def set_kill_switch(self, active: bool):
        """Manually halt/resume trading."""
        self.state["kill_switch"] = active
        save_risk_state(self.state)
        status = "ACTIVATED" if active else "DEACTIVATED"
        print(f"  Kill switch {status}")
