"""
metrics.py
----------
Comprehensive risk and performance analytics for the TSMOM strategy.

All metrics computed on the out-of-sample equity curve.
Follows industry-standard definitions used by quant funds.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ─────────────────────────────────────────────
#  Core Return Statistics
# ─────────────────────────────────────────────

def annualised_return(returns: pd.Series, ann_factor: int = 252) -> float:
    """Geometric annualised return."""
    n = len(returns.dropna())
    if n == 0:
        return np.nan
    total = (1 + returns.dropna()).prod()
    return float(total ** (ann_factor / n) - 1)


def annualised_vol(returns: pd.Series, ann_factor: int = 252) -> float:
    """Annualised volatility of returns."""
    return float(returns.dropna().std() * np.sqrt(ann_factor))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, ann_factor: int = 252) -> float:
    """Annualised Sharpe ratio (excess return / annualised vol)."""
    excess = returns - rf / ann_factor
    if excess.std() == 0:
        return np.nan
    return float((excess.mean() / excess.std()) * np.sqrt(ann_factor))


def sortino_ratio(returns: pd.Series, rf: float = 0.0, ann_factor: int = 252) -> float:
    """Sortino ratio — penalises only downside volatility."""
    excess    = returns - rf / ann_factor
    downside  = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return np.nan
    downside_vol = downside.std() * np.sqrt(ann_factor)
    ann_exc_ret  = excess.mean() * ann_factor
    return float(ann_exc_ret / downside_vol)


def calmar_ratio(returns: pd.Series, ann_factor: int = 252) -> float:
    """Calmar ratio = annualised return / max drawdown (absolute value)."""
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return float(annualised_return(returns, ann_factor) / abs(mdd))


# ─────────────────────────────────────────────
#  Drawdown Analysis
# ─────────────────────────────────────────────

def drawdown_series(returns: pd.Series) -> pd.Series:
    """
    Compute the drawdown series from a returns series.
    DD_t = (equity_t / running_max_t) - 1
    """
    equity   = (1 + returns.dropna()).cumprod()
    peak     = equity.cummax()
    drawdown = (equity / peak) - 1
    return drawdown


def max_drawdown(returns: pd.Series) -> float:
    """Maximum drawdown (negative value)."""
    return float(drawdown_series(returns).min())


def drawdown_table(returns: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """
    Identify the top-N worst drawdown periods with start, trough, recovery dates.

    Returns
    -------
    pd.DataFrame with columns:
        peak_date, trough_date, recovery_date, drawdown_pct, duration_days
    """
    dd = drawdown_series(returns)
    equity = (1 + returns.dropna()).cumprod()

    in_drawdown  = False
    peak_idx     = None
    trough_idx   = None
    trough_val   = 0.0
    drawdowns    = []

    for date, val in dd.items():
        if val < 0:
            if not in_drawdown:
                in_drawdown = True
                peak_idx    = date
                trough_val  = val
                trough_idx  = date
            elif val < trough_val:
                trough_val = val
                trough_idx = date
        else:
            if in_drawdown:
                drawdowns.append({
                    "peak_date":     peak_idx,
                    "trough_date":   trough_idx,
                    "recovery_date": date,
                    "drawdown_pct":  round(trough_val * 100, 2),
                    "duration_days": (date - peak_idx).days,
                })
                in_drawdown = False
                peak_idx    = None

    # Handle still-open drawdown at end of series
    if in_drawdown:
        drawdowns.append({
            "peak_date":     peak_idx,
            "trough_date":   trough_idx,
            "recovery_date": None,
            "drawdown_pct":  round(trough_val * 100, 2),
            "duration_days": (dd.index[-1] - peak_idx).days,
        })

    if not drawdowns:
        return pd.DataFrame()

    df = pd.DataFrame(drawdowns)
    df = df.sort_values("drawdown_pct").head(top_n).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
#  Risk Metrics
# ─────────────────────────────────────────────

def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
    method: str = "historical",
) -> float:
    """
    Value at Risk (VaR) — maximum expected loss at given confidence level.

    Parameters
    ----------
    returns    : pd.Series  — daily returns
    confidence : float      — confidence level (e.g. 0.95 = 95%)
    method     : str        — 'historical' or 'parametric'

    Returns
    -------
    float : VaR (negative value represents a loss)
    """
    clean = returns.dropna()
    if method == "historical":
        return float(np.percentile(clean, (1 - confidence) * 100))
    elif method == "parametric":
        mu  = clean.mean()
        sig = clean.std()
        return float(stats.norm.ppf(1 - confidence, mu, sig))
    else:
        raise ValueError(f"Unknown VaR method: {method}")


def conditional_var(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Conditional VaR (CVaR / Expected Shortfall).
    Average loss in the worst (1-confidence)% of scenarios.

    Returns
    -------
    float : CVaR (negative value)
    """
    clean = returns.dropna()
    var   = value_at_risk(clean, confidence)
    return float(clean[clean <= var].mean())


def beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Market beta of the strategy vs benchmark."""
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 2:
        return np.nan
    cov_matrix = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(cov_matrix[0, 1] / cov_matrix[1, 1])


def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    ann_factor: int = 252,
) -> pd.Series:
    """Rolling Sharpe ratio over a trailing window."""
    roll_mean = returns.rolling(window).mean()
    roll_std  = returns.rolling(window).std()
    return (roll_mean / roll_std * np.sqrt(ann_factor)).rename("rolling_sharpe")


# ─────────────────────────────────────────────
#  Monthly Returns Heatmap Data
# ─────────────────────────────────────────────

def monthly_returns_table(returns: pd.Series) -> pd.DataFrame:
    """
    Convert daily returns into a Year x Month matrix of monthly returns.
    Used for the tearsheet heatmap.

    Returns
    -------
    pd.DataFrame (years x 12 months) — monthly returns as percentages
    """
    monthly = (1 + returns).resample("ME").prod() - 1
    monthly.index = pd.to_datetime(monthly.index)

    table = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    table.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"]
    table.index.name = "Year"
    return round(table * 100, 2)


# ─────────────────────────────────────────────
#  Full Performance Summary
# ─────────────────────────────────────────────

def performance_summary(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    ann_factor: int = 252,
    var_levels: list[float] = [0.95, 0.99],
    label: str = "Strategy",
) -> pd.DataFrame:
    """
    Compute a complete performance and risk summary table.

    Parameters
    ----------
    returns           : pd.Series  — strategy daily net returns
    benchmark_returns : pd.Series  — optional benchmark returns
    ann_factor        : int        — trading days per year
    var_levels        : list       — VaR confidence levels to compute
    label             : str        — name shown in output

    Returns
    -------
    pd.DataFrame — metrics as rows, strategy (and optionally benchmark) as columns
    """
    def _metrics(rets: pd.Series, name: str) -> dict:
        clean = rets.dropna()
        m = {
            "Annualised Return (%)":  round(annualised_return(clean, ann_factor) * 100, 2),
            "Annualised Vol (%)":     round(annualised_vol(clean, ann_factor) * 100, 2),
            "Sharpe Ratio":           round(sharpe_ratio(clean, ann_factor=ann_factor), 3),
            "Sortino Ratio":          round(sortino_ratio(clean, ann_factor=ann_factor), 3),
            "Calmar Ratio":           round(calmar_ratio(clean, ann_factor), 3),
            "Max Drawdown (%)":       round(max_drawdown(clean) * 100, 2),
            "Hit Rate (%)":           round((clean > 0).mean() * 100, 2),
            "Skewness":               round(float(clean.skew()), 3),
            "Excess Kurtosis":        round(float(clean.kurtosis()), 3),
            "Best Day (%)":           round(clean.max() * 100, 2),
            "Worst Day (%)":          round(clean.min() * 100, 2),
        }
        for lvl in var_levels:
            m[f"VaR {int(lvl*100)}% (%)"]  = round(value_at_risk(clean, lvl)  * 100, 2)
            m[f"CVaR {int(lvl*100)}% (%)"] = round(conditional_var(clean, lvl) * 100, 2)
        return m

    strat_metrics = _metrics(returns, label)
    result = pd.DataFrame(strat_metrics, index=[label]).T

    if benchmark_returns is not None:
        bench_metrics = _metrics(benchmark_returns.reindex(returns.index), "Benchmark")
        result["Benchmark"] = bench_metrics.values()
        result.columns = [label, "Benchmark"]

    return result