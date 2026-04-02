"""
montecarlo.py
-------------
Monte Carlo simulation of forward equity curves using bootstrapped returns.

Method: Block Bootstrap (preserves autocorrelation structure in returns)
    - Draws random blocks of consecutive returns from historical distribution
    - Simulates N paths of length H days forward
    - Reports percentile fan chart and key risk metrics across paths

Why block bootstrap over parametric:
    - Daily returns are not normally distributed (fat tails, autocorrelation)
    - Block bootstrap preserves the actual return distribution and
      short-term serial dependence without assuming a parametric family
"""

import numpy as np
import pandas as pd


def block_bootstrap_paths(
    returns: pd.Series,
    n_simulations: int = 1000,
    horizon_days: int = 252,
    block_size: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate Monte Carlo paths via block bootstrap.

    Parameters
    ----------
    returns       : pd.Series  — historical daily returns to resample from
    n_simulations : int        — number of forward paths to simulate
    horizon_days  : int        — forecast horizon in trading days
    block_size    : int        — consecutive-day block length for bootstrap
    seed          : int        — random seed for reproducibility

    Returns
    -------
    pd.DataFrame (horizon_days x n_simulations) — simulated equity curves
    Each column is one path, starting at 1.0
    """
    rng     = np.random.default_rng(seed)
    returns = returns.dropna().values
    n_obs   = len(returns)

    paths = np.zeros((horizon_days, n_simulations))

    for sim in range(n_simulations):
        sim_returns = []
        while len(sim_returns) < horizon_days:
            # Draw a random block start index
            start = rng.integers(0, n_obs - block_size)
            block = returns[start: start + block_size]
            sim_returns.extend(block.tolist())

        sim_returns = np.array(sim_returns[:horizon_days])
        paths[:, sim] = np.cumprod(1 + sim_returns)

    return pd.DataFrame(paths)


def summarise_paths(paths: pd.DataFrame) -> pd.DataFrame:
    """
    Compute percentile fan chart statistics across all simulated paths.

    Returns
    -------
    pd.DataFrame with columns:
        p5, p25, p50 (median), p75, p95, mean
    """
    summary = pd.DataFrame({
        "p5":   paths.quantile(0.05, axis=1),
        "p25":  paths.quantile(0.25, axis=1),
        "p50":  paths.quantile(0.50, axis=1),
        "p75":  paths.quantile(0.75, axis=1),
        "p95":  paths.quantile(0.95, axis=1),
        "mean": paths.mean(axis=1),
    })
    return summary


def monte_carlo_risk_metrics(paths: pd.DataFrame) -> dict:
    """
    Compute risk metrics across all Monte Carlo paths at the end of the horizon.

    Parameters
    ----------
    paths : pd.DataFrame (T x N) — simulated equity curves

    Returns
    -------
    dict of summary statistics
    """
    terminal_values = paths.iloc[-1]           # terminal wealth for each path
    terminal_returns = terminal_values - 1.0   # total return for each path

    prob_loss      = (terminal_values < 1.0).mean()
    prob_gain_10   = (terminal_values > 1.10).mean()
    prob_gain_20   = (terminal_values > 1.20).mean()
    expected_value = terminal_values.mean()
    median_value   = terminal_values.median()

    # Max drawdown across all paths
    def path_max_dd(path_series: np.ndarray) -> float:
        equity  = path_series
        peak    = np.maximum.accumulate(equity)
        dd      = (equity / peak) - 1
        return dd.min()

    max_dds = paths.apply(path_max_dd, axis=0)

    return {
        "Probability of Loss (%)":       round(prob_loss * 100, 1),
        "Probability of >10% Gain (%)":  round(prob_gain_10 * 100, 1),
        "Probability of >20% Gain (%)":  round(prob_gain_20 * 100, 1),
        "Expected Terminal Value":        round(expected_value, 3),
        "Median Terminal Value":          round(median_value, 3),
        "Median Max Drawdown (%)":        round(max_dds.median() * 100, 2),
        "95th Pct Max Drawdown (%)":      round(max_dds.quantile(0.95) * 100, 2),
    }