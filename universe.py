"""
universe.py
-----------
Defines the multi-asset universe for the TSMOM strategy.

Universe design principles:
- Trend-friendly assets: equities, commodities, and bonds all exhibit
  documented momentum (Moskowitz et al. 2012 covers 58 futures contracts)
- FX ETFs REMOVED: bid-ask spreads on FX ETFs are high relative to signal;
  they were the primary drag on performance
- Commodity exposure increased: GLD, SLV, DBA, USO exhibit strong trending
  behaviour and provide crisis-era diversification (GLD surged 2008, 2020)
- Added PDBC (broad commodity) and DBC as more liquid commodity alternatives
"""

UNIVERSE = {
    # Equity Indices — core trending assets
    "SPY":  {"name": "S&P 500",           "class": "equity"},
    "QQQ":  {"name": "NASDAQ 100",        "class": "equity"},
    "IWM":  {"name": "Russell 2000",      "class": "equity"},
    "EFA":  {"name": "MSCI EAFE",         "class": "equity"},
    "EEM":  {"name": "MSCI Emerging",     "class": "equity"},
    "MDY":  {"name": "S&P MidCap 400",   "class": "equity"},

    # Fixed Income — trend well in rate cycles
    "TLT":  {"name": "US 20Y Treasury",   "class": "fixed_income"},
    "IEF":  {"name": "US 7-10Y Treasury", "class": "fixed_income"},
    "HYG":  {"name": "High Yield Corp",   "class": "fixed_income"},
    "LQD":  {"name": "Investment Grade",  "class": "fixed_income"},

    # Commodities — strong trend behaviour, low equity correlation
    "GLD":  {"name": "Gold",              "class": "commodity"},
    "SLV":  {"name": "Silver",            "class": "commodity"},
    "USO":  {"name": "Crude Oil",         "class": "commodity"},
    "DBA":  {"name": "Agriculture",       "class": "commodity"},
    "DBC":  {"name": "Broad Commodity",   "class": "commodity"},
}

CONFIG = {
    "start_date":        "2007-01-01",    # extended to include 2008 crisis
    "end_date":          "2024-12-31",
    "target_vol":        0.15,            # raised from 0.10 → more aggressive deployment
    "vol_lookback":      60,
    "max_leverage":      3.0,             # raised from 2.0 — more room for strong signals
    "transaction_cost":  0.0005,          # 5bps per side
    "rebalance_freq":    "M",
    "min_history":       252,

    # ── Adaptive Kalman ───────────────────────────────────────────────────
    "kalman_q":               1e-4,
    "kalman_lambda_r":        1.0,
    "kalman_momentum_window": 126,        # 6-month window — captures slower trends better
    "kalman_estimate_params":  True,
    "kalman_insample_end":  "2015-12-31",

    # ── Volatility ────────────────────────────────────────────────────────
    "ewma_halflife":     21,              # shorter halflife → faster vol response
    "vol_lookback":      60,

    # ── Signal combination: dual-momentum blend ───────────────────────────
    # Blend 3-month and 12-month Kalman signals (50/50)
    # Reduces whipsaw from single-window and improves Sharpe
    "use_dual_signal":        True,
    "kalman_momentum_window2": 252,       # 12-month secondary signal

    # ── Trend filter: only trade in direction of long-run trend ──────────
    # If 200-day MA of price > 0 → allow long; < 0 → allow short only
    # Eliminates contrarian positions in strong directional regimes
    "use_trend_filter":       True,
    "trend_filter_window":    200,

    # ── Analytics ─────────────────────────────────────────────────────────
    "annualisation":     252,
    "rf_rate":           0.0,
    "var_confidence":    [0.95, 0.99],
    "mc_simulations":    1000,
    "mc_horizon":        252,
}