"""
engine.py
---------
Bias-free vectorised backtest engine for the TSMOM strategy.

Look-Ahead Bias Prevention — Full Audit:
─────────────────────────────────────────
1. Signals are computed in signals/momentum.py using only data up to t-1
   (Kalman filter shift(1) + vol shift(1) both applied before reaching here)
2. Positions at time t are determined by signals at time t (which use t-1 data)
3. PnL at time t = position[t-1] * return[t]
   (we use yesterday's position against today's return)
4. Transaction costs use position changes (pos[t] - pos[t-1]), applied at t
5. No future information enters at any step

Timeline:
    t-1: Signal computed using data up to t-2 → position decided
    t:   Return realised → PnL = pos[t-1] * r[t] → costs deducted
"""

import numpy as np
import pandas as pd

from costs import compute_transaction_costs
from universe import CONFIG


# ─────────────────────────────────────────────
#  Core Engine
# ─────────────────────────────────────────────

def run_backtest(
    returns: pd.DataFrame,
    positions: pd.DataFrame,
    config: dict = CONFIG,
    benchmark_returns: pd.Series | None = None,
) -> dict:
    """
    Run the backtest and compute the full equity curve and PnL attribution.

    Parameters
    ----------
    returns           : pd.DataFrame (T x N) — daily asset returns
    positions         : pd.DataFrame (T x N) — position weights from signal module
                        (already lag-adjusted — no further shift needed here)
    config            : dict                  — strategy configuration
    benchmark_returns : pd.Series (T,)        — optional benchmark (e.g. SPY)

    Returns
    -------
    dict with keys:
        equity_curve       : pd.Series  — cumulative gross portfolio value
        equity_net         : pd.Series  — cumulative net (after costs) value
        daily_gross_returns: pd.Series  — daily gross portfolio returns
        daily_net_returns  : pd.Series  — daily net portfolio returns
        daily_costs        : pd.Series  — daily transaction costs
        daily_turnover     : pd.Series  — daily portfolio turnover
        asset_pnl          : pd.DataFrame — per-asset daily PnL contribution
        positions_lagged   : pd.DataFrame — positions actually traded (lagged)
        benchmark_curve    : pd.Series  — optional benchmark equity curve
    """

    # ── Align indices ────────────────────────────────────────────────────
    common_idx = returns.index.intersection(positions.index)
    returns    = returns.loc[common_idx]
    positions  = positions.loc[common_idx]

    common_cols = returns.columns.intersection(positions.columns)
    returns     = returns[common_cols]
    positions   = positions[common_cols]

    # ── CRITICAL: lag positions by 1 day ─────────────────────────────────
    # pos[t-1] is used to compute PnL at time t.
    # Signals were computed at t using data through t-1 (already shifted in
    # momentum.py). Here we add one more lag so pos[t] generates PnL at t+1.
    # This models trading at the close of day t for the return on day t+1.
    positions_lagged = positions.shift(1)

    # ── Per-asset gross PnL ──────────────────────────────────────────────
    # PnL_i_t = pos_i_{t-1} * r_i_t
    asset_pnl = positions_lagged * returns

    # ── Portfolio gross returns ──────────────────────────────────────────
    daily_gross_returns = asset_pnl.sum(axis=1)

    # ── Transaction costs ────────────────────────────────────────────────
    # Costs are incurred when positions change (rebalancing)
    # Use positions (not lagged) to measure actual trades made at t
    daily_costs = compute_transaction_costs(
        positions=positions,
        cost_bps=config["transaction_cost"] * 10_000,
    )

    # ── Net daily returns ────────────────────────────────────────────────
    daily_net_returns = daily_gross_returns - daily_costs

    # ── Equity curves ────────────────────────────────────────────────────
    # Drop NaN rows at the start (warm-up period)
    valid_mask = daily_gross_returns.notna()

    equity_gross = (1 + daily_gross_returns[valid_mask]).cumprod()
    equity_net   = (1 + daily_net_returns[valid_mask]).cumprod()

    # ── Turnover ─────────────────────────────────────────────────────────
    from costs import compute_turnover
    daily_turnover = compute_turnover(positions)

    # ── Benchmark ────────────────────────────────────────────────────────
    benchmark_curve = None
    if benchmark_returns is not None:
        bench_aligned = benchmark_returns.reindex(equity_net.index).dropna()
        benchmark_curve = (1 + bench_aligned).cumprod()

    return {
        "equity_curve":        equity_gross,
        "equity_net":          equity_net,
        "daily_gross_returns": daily_gross_returns[valid_mask],
        "daily_net_returns":   daily_net_returns[valid_mask],
        "daily_costs":         daily_costs[valid_mask],
        "daily_turnover":      daily_turnover[valid_mask],
        "asset_pnl":           asset_pnl[valid_mask],
        "positions_lagged":    positions_lagged[valid_mask],
        "benchmark_curve":     benchmark_curve,
    }


# ─────────────────────────────────────────────
#  Walk-Forward Validation
# ─────────────────────────────────────────────

def walk_forward_backtest(
    returns: pd.DataFrame,
    signal_builder_fn,
    config: dict = CONFIG,
    train_years: int = 3,
    test_years:  int = 1,
) -> dict:
    """
    Walk-forward (out-of-sample rolling) validation of the strategy.

    Splits data into expanding training windows and fixed-length test windows.
    Parameters are estimated only on training data; signals applied to test data.

    Timeline example (train=3yr, test=1yr):
        Fold 1: Train 2010–2012, Test 2013
        Fold 2: Train 2010–2013, Test 2014
        Fold 3: Train 2010–2014, Test 2015
        ...

    Parameters
    ----------
    returns           : pd.DataFrame — full returns history
    signal_builder_fn : callable     — function(returns, config, ...) -> dict
    config            : dict         — strategy configuration
    train_years       : int          — minimum training period in years
    test_years        : int          — test window length in years

    Returns
    -------
    dict with keys:
        oos_returns   : pd.Series  — concatenated out-of-sample net returns
        oos_positions : pd.DataFrame — concatenated OOS positions
        fold_results  : list of dict — per-fold backtest results
    """
    trading_days_per_year = config["annualisation"]
    train_days = train_years * trading_days_per_year
    test_days  = test_years  * trading_days_per_year

    n_obs    = len(returns)
    fold_num = 0
    start    = train_days

    oos_net_returns = []
    oos_positions   = []
    fold_results    = []

    while start + test_days <= n_obs:
        fold_num += 1
        test_end = min(start + test_days, n_obs)

        # In-sample: expanding window from start of data
        train_data = returns.iloc[:start]

        # Out-of-sample: next test_days only
        test_data  = returns.iloc[start:test_end]

        train_end_date = train_data.index[-1].strftime("%Y-%m-%d")
        test_start     = test_data.index[0].strftime("%Y-%m-%d")
        test_end_date  = test_data.index[-1].strftime("%Y-%m-%d")

        print(f"  Fold {fold_num}: Train end {train_end_date} | "
              f"Test {test_start} → {test_end_date}")

        # Build signals on FULL data up to test period
        # (filter runs online so in-sample is naturally embedded)
        full_data_to_test_end = returns.iloc[:test_end]
        signals_dict = signal_builder_fn(
            full_data_to_test_end,
            config=config,
            estimate_params=True,
            insample_end=train_end_date,
        )

        # Extract only OOS positions
        oos_pos = signals_dict["positions"].loc[test_data.index]

        # Run backtest on OOS period only
        fold_result = run_backtest(
            returns=test_data,
            positions=oos_pos,
            config=config,
        )

        fold_results.append({
            "fold":         fold_num,
            "train_end":    train_end_date,
            "test_start":   test_start,
            "test_end":     test_end_date,
            "result":       fold_result,
        })

        oos_net_returns.append(fold_result["daily_net_returns"])
        oos_positions.append(oos_pos)

        start = test_end  # advance window

    # Concatenate all OOS periods
    oos_returns_series   = pd.concat(oos_net_returns).sort_index()
    oos_positions_concat = pd.concat(oos_positions).sort_index()

    return {
        "oos_returns":   oos_returns_series,
        "oos_positions": oos_positions_concat,
        "fold_results":  fold_results,
    }