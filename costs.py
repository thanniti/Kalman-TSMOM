"""
costs.py
--------
Transaction cost model for the TSMOM backtest.

Models two cost components:
    1. Proportional cost  — bid-ask spread, market impact (bps per trade)
    2. Turnover penalty   — computed from position changes

Applied AFTER returns are computed, subtracted from gross PnL each period.
"""

import numpy as np
import pandas as pd


def compute_turnover(positions: pd.DataFrame) -> pd.Series:
    """
    Compute daily portfolio turnover as sum of absolute position changes.

    Turnover_t = Σ_i |pos_i_t - pos_i_{t-1}|

    Parameters
    ----------
    positions : pd.DataFrame (T x N)

    Returns
    -------
    pd.Series (T,) — daily turnover
    """
    position_changes = positions.diff().abs()
    turnover = position_changes.sum(axis=1)
    return turnover


def compute_transaction_costs(
    positions: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.Series:
    """
    Compute daily transaction costs based on position changes.

    Cost_t = cost_bps * Σ_i |Δpos_i_t|

    Parameters
    ----------
    positions : pd.DataFrame (T x N) — position weights
    cost_bps  : float                 — one-way cost in basis points

    Returns
    -------
    pd.Series (T,) — daily transaction costs (as a fraction of portfolio)
    """
    cost_fraction = cost_bps / 10_000     # convert bps to decimal
    turnover      = compute_turnover(positions)
    costs         = turnover * cost_fraction

    return costs