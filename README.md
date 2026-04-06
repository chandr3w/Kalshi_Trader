# Kalshi Weather Market Trading Engine

Automated quantitative trading engine for Kalshi weather prediction markets (daily high/low temperature brackets).

## Architecture

```
core/
  common.py              — Shared utilities: Kalshi API, NWS forecasts, caching, probability math
  model.py               — Probability model: sigma estimation, bracket probabilities, Kelly sizing
  weather_portfolio_engine.py — Portfolio construction, risk limits, correlated Kelly solver
  quant_engine.py        — Live trading loop: position management, entry/exit execution
  ensemble_engine.py     — Multi-model weather ensemble (GFS, ECMWF, ICON, GEM, HRRR)
  paper_engine.py        — Paper trading engine for strategy validation
  calibration.py         — Model calibration tracking (Brier scores, prediction accuracy)
  risk_gate.py           — Pre-trade risk checks (exposure limits, correlation guards)
  recycler.py            — Position recycling (sell worst to fund better opportunities)

dashboard/
  dashboard.py           — Live web dashboard (dark theme, auto-refresh, position monitoring)
```

## How It Works

1. **Data Collection**: Fetches NWS point forecasts, Open-Meteo multi-model ensemble forecasts, and real-time METAR station observations for 20 US cities
2. **Probability Model**: Computes bracket probabilities using ensemble member counting (non-parametric) blended with NWS parametric (normal CDF) estimates
3. **Edge Detection**: Compares model fair value against Kalshi market prices to find mispriced brackets
4. **Position Sizing**: Correlated Kelly criterion with portfolio-level optimization (scipy minimize)
5. **Execution**: Maker/taker order routing based on edge magnitude, with rate limiting and retry logic
6. **Risk Management**: Exposure limits, position caps, minimum edge thresholds, stop conditions
7. **Exit Strategy**: Take-profit targets, Kelly re-evaluation (edge evaporation detection), physics-based exits using station observations

## Key Concepts

- **Bracket markets**: Kalshi lists YES/NO contracts on whether a city's daily high (or low) temperature will fall within a specific range (e.g., "NYC high 72-74F")
- **NO bias**: The engine primarily trades NO contracts — buying "it WON'T be exactly 73F" is usually correct since the probability of any single 2-degree bracket is low
- **Ensemble vs parametric**: When ensemble data is available, member counting gives better calibrated probabilities than assuming a normal distribution
- **Station observations**: On day-0, real-time weather station data can definitively resolve brackets (e.g., if the actual high already exceeds bracket range, NO wins)

## Setup

```bash
# Install dependencies
pip install httpx

# Configure API credentials
cp core/config.template.json core/config.json
# Edit config.json with your Kalshi API key/secret

# Run paper trading (no real money)
python core/paper_engine.py --budget 500 --min-edge 0.05

# Run live dashboard
python dashboard/dashboard.py --port 8050
```

## Configuration

See `core/config.template.json` for the configuration schema. Key parameters:

- `kalshi.api_key` / `kalshi.api_secret_file` — Kalshi API credentials
- `risk_management.bankroll` — Total capital allocation
- `risk_management.max_bet_pct` — Maximum single position as % of bankroll
- `risk_management.kelly_fraction` — Kelly fraction for position sizing
- `scanning.cities` — Which cities to scan ("all" or list)
- `scanning.days_ahead` — How many days forward to scan

## Data Sources

- [NWS API](https://www.weather.gov/documentation/services-web-api) — Official US weather forecasts (free, no key)
- [Open-Meteo](https://open-meteo.com/) — Multi-model ensemble forecasts (free, no key)
- [Kalshi API](https://trading-api.readme.io/) — Market data and order execution (requires account)

## Disclaimer

This is a research project. Trading prediction markets involves real financial risk. Past performance does not guarantee future results. Use at your own risk.
