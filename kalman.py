"""
kalman.py
---------
Adaptive Kalman Filter for Time-Series Momentum.

WHY STANDARD KALMAN ALWAYS FLATLINES
--------------------------------------
A standard Kalman filter with fixed Q and R converges to a constant steady-state
Kalman gain K* = sqrt(Q/R) (approximately). Once P converges, K stops changing.
No amount of parameter tuning changes this — it is a mathematical property.

THE CORRECT ADAPTIVE DESIGN: Time-Varying Observation Noise
------------------------------------------------------------
We make R_t time-varying by setting it proportional to realised return variance:

    R_t = λ * σ²_t    (σ²_t = recent realised variance)

Interpretation:
    - When markets are VOLATILE (σ²_t high): R_t large → K_t LOW
      → filter distrusts noisy observations → longer effective lookback
      → positions shrink automatically (crisis protection)

    - When markets are CALM (σ²_t low): R_t small → K_t HIGH
      → filter trusts observations more → shorter effective lookback
      → filter adapts faster to emerging trends

This produces GENUINELY time-varying K_t that responds to vol regimes —
exactly the adaptive lookback story we want to tell in an interview.

Signal Input: Monthly (21-day) cumulative returns, not daily returns.
    - Momentum is a medium-frequency phenomenon (1-12 months)
    - Using monthly obs reduces noise while preserving trend information
    - K_t now has a meaningful regime interpretation on this timescale

State Model:
    State:        μ_t = μ_{t-1} + w_t        w_t ~ N(0, Q)     [trend evolves slowly]
    Observation:  c_t = μ_t    + v_t        v_t ~ N(0, R_t)   [R_t = λ * σ²_t]

    c_t = 21-day cumulative return (rolling sum, shifted 1 day for bias prevention)
    σ²_t = EWMA variance of daily returns (shifted 1 day)

Bias prevention (full audit):
    c_t   computed from returns[t-21:t-1]  (shift(1) applied)
    σ²_t  computed from returns[t-1] backward (EWMA, shift(1) applied)
    μ_t   produced by update(c_t, R_t) at time t
    Signal shifted by 1 before entering backtest engine
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
#  Adaptive Kalman Filter (Time-Varying R_t)
# ─────────────────────────────────────────────

class AdaptiveKalmanFilter:
    """
    Kalman filter with time-varying observation noise R_t = lambda_r * sigma2_t.

    Parameters
    ----------
    q        : float  process noise variance (controls trend flexibility)
    lambda_r : float  scaling factor: R_t = lambda_r * sigma2_t
    mu_init  : float  initial trend estimate
    p_init   : float  initial error covariance (large = diffuse prior)
    """

    def __init__(
        self,
        q:        float = 1e-4,
        lambda_r: float = 1.0,
        mu_init:  float = 0.0,
        p_init:   float = 1.0,
    ):
        self.Q        = q
        self.lambda_r = lambda_r
        self.mu       = mu_init
        self.P        = p_init

        self._mus: list[float] = []
        self._Ps:  list[float] = []
        self._Ks:  list[float] = []
        self._Rs:  list[float] = []

    def update(self, observation: float, sigma2_t: float) -> float:
        """
        One-step predict + update with time-varying R_t.

        Parameters
        ----------
        observation : float  cumulative return c_t
        sigma2_t    : float  realised variance at time t (ex-ante, pre-shifted)

        Returns
        -------
        float  posterior trend estimate μ_t
        """
        # Time-varying observation noise
        R_t = max(self.lambda_r * sigma2_t, 1e-10)

        # ── Predict ──────────────────────────────────────────────────────
        P_pred = self.P + self.Q

        # ── Kalman Gain (time-varying because R_t varies) ─────────────────
        K_t = P_pred / (P_pred + R_t)

        # ── Update ────────────────────────────────────────────────────────
        innovation = observation - self.mu
        self.mu    = self.mu + K_t * innovation
        self.P     = (1 - K_t) * P_pred

        self._mus.append(self.mu)
        self._Ps.append(self.P)
        self._Ks.append(K_t)
        self._Rs.append(R_t)

        return self.mu

    def effective_lookback(self) -> float:
        """EMA-equivalent lookback from current Kalman gain."""
        if not self._Ks:
            return np.nan
        K = self._Ks[-1]
        if K <= 0 or K >= 1:
            return np.nan
        return (2.0 / K) - 1.0

    def reset(self) -> None:
        self.mu = 0.0
        self.P  = 1.0
        self._mus.clear()
        self._Ps.clear()
        self._Ks.clear()
        self._Rs.clear()

    @property
    def history(self) -> pd.DataFrame:
        return pd.DataFrame({
            "mu":           self._mus,
            "P":            self._Ps,
            "kalman_gain":  self._Ks,
            "R_t":          self._Rs,
            "eff_lookback": [(2/k)-1 if 0 < k < 1 else np.nan for k in self._Ks],
        })


# ─────────────────────────────────────────────
#  Multi-Asset Runner
# ─────────────────────────────────────────────

def run_kalman_filter(
    returns: pd.DataFrame,
    q:              float = 1e-4,
    lambda_r:       float = 1.0,
    momentum_window: int  = 63,    # lookback for cumulative return signal (days)
    ewma_halflife:   int  = 30,    # halflife for realised variance estimate
    per_asset_params: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the adaptive Kalman filter across all assets.

    Inputs to the filter (all bias-free via shift(1)):
        c_t     = rolling sum of returns over [t-window, t-1]   → momentum signal
        σ²_t    = EWMA variance of daily returns up to t-1      → obs noise scaling

    Output:
        μ_t     = filtered trend estimate, shifted 1 more time  → position at t+1

    Parameters
    ----------
    returns          : pd.DataFrame (T x N)
    q                : float  process noise
    lambda_r         : float  observation noise scaling (R_t = lambda_r * sigma2_t)
    momentum_window  : int    cumulative return window (63 = ~3 months)
    ewma_halflife    : int    EWMA halflife for variance estimation (days)
    per_asset_params : dict   optional per-ticker {'q':, 'lambda_r':}

    Returns
    -------
    signals      : pd.DataFrame (T x N)  Kalman trend μ_t (shifted)
    gains        : pd.DataFrame (T x N)  Kalman gain K_t
    eff_lookback : pd.DataFrame (T x N)  effective lookback (days)
    """

    # ── Pre-compute inputs (bias-free) ────────────────────────────────────

    # Cumulative return over [t-window, t-1] — the momentum signal
    # shift(1) ensures c_t does not include today's return
    cum_returns = (
        returns
        .rolling(window=momentum_window, min_periods=max(10, momentum_window // 3))
        .sum()
        .shift(1)
    )

    # EWMA realised variance — shifts(1) so σ²_t uses data up to t-1
    ewma_var = (
        returns
        .ewm(halflife=ewma_halflife, min_periods=10)
        .var()
        .shift(1)
    )

    signals      = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    gains        = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    eff_lookback = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)

    for ticker in returns.columns:
        params   = per_asset_params.get(ticker, {}) if per_asset_params else {}
        kf = AdaptiveKalmanFilter(
            q=params.get("q", q),
            lambda_r=params.get("lambda_r", lambda_r),
        )

        mus, ks, els = [], [], []

        c_series    = cum_returns[ticker].values
        var_series  = ewma_var[ticker].values

        for c_t, sigma2_t in zip(c_series, var_series):
            if np.isnan(c_t) or np.isnan(sigma2_t) or sigma2_t <= 0:
                mus.append(np.nan)
                ks.append(np.nan)
                els.append(np.nan)
            else:
                mu = kf.update(c_t, sigma2_t)
                mus.append(mu)
                ks.append(kf._Ks[-1])
                els.append(kf.effective_lookback())

        signals[ticker]      = mus
        gains[ticker]        = ks
        eff_lookback[ticker] = els

    # Final shift: position at t uses μ_{t-1}
    signals = signals.shift(1)

    return signals, gains, eff_lookback


# ─────────────────────────────────────────────
#  MLE: Estimate Q and lambda_r per Asset
# ─────────────────────────────────────────────

def estimate_noise_params(
    returns_series:   pd.Series,
    momentum_window:  int = 63,
    ewma_halflife:    int = 30,
    q_grid:           list | None = None,
    lambda_grid:      list | None = None,
) -> tuple[float, float]:
    """
    Estimate Q and lambda_r via log-likelihood grid search on in-sample data.

    Parameters
    ----------
    returns_series  : pd.Series  in-sample daily returns
    momentum_window : int        must match run_kalman_filter
    ewma_halflife   : int        must match run_kalman_filter

    Returns
    -------
    best_q, best_lambda_r : float, float
    """
    cum_ret = returns_series.rolling(window=momentum_window, min_periods=10).sum().shift(1)
    ewma_v  = returns_series.ewm(halflife=ewma_halflife, min_periods=10).var().shift(1)

    obs   = cum_ret.dropna()
    sigma = ewma_v.reindex(obs.index).dropna()
    obs   = obs.reindex(sigma.index)

    if len(obs) < 50:
        return 1e-4, 1.0

    obs_arr   = obs.values
    sigma_arr = sigma.values

    if q_grid is None:
        base_var = float(np.var(obs_arr))
        q_grid   = [base_var * f for f in [0.001, 0.005, 0.01, 0.05, 0.10, 0.25]]
    if lambda_grid is None:
        lambda_grid = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

    best_ll = -np.inf
    best_q  = q_grid[2]
    best_lr = lambda_grid[2]

    for q_val in q_grid:
        for lr_val in lambda_grid:
            ll = _log_likelihood(obs_arr, sigma_arr, q_val, lr_val)
            if np.isfinite(ll) and ll > best_ll:
                best_ll = ll
                best_q  = q_val
                best_lr = lr_val

    return best_q, best_lr


def _log_likelihood(
    observations: np.ndarray,
    sigma2s:      np.ndarray,
    q:            float,
    lambda_r:     float,
) -> float:
    """Innovations log-likelihood for adaptive Kalman model."""
    mu = 0.0
    P  = 1.0
    ll = 0.0
    n  = len(observations)

    for obs, sig2 in zip(observations, sigma2s):
        R_t    = max(lambda_r * sig2, 1e-12)
        P_pred = P + q
        S      = P_pred + R_t
        if S <= 0:
            return -np.inf
        innov  = obs - mu
        ll    -= 0.5 * (np.log(2 * np.pi * S) + (innov ** 2) / S)
        K      = P_pred / S
        mu     = mu + K * innov
        P      = (1 - K) * P_pred

    return ll / n