"""
tearsheet.py
------------
Automated professional tearsheet generator for the TSMOM strategy.
Produces a multi-page PDF with equity curves, risk metrics, drawdowns,
monthly returns heatmap, rolling Sharpe, and Monte Carlo fan chart.
"""

import io
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from metrics import (
    drawdown_series, monthly_returns_table, rolling_sharpe, performance_summary
)
from montecarlo import block_bootstrap_paths, summarise_paths, monte_carlo_risk_metrics

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  Style Configuration
# ─────────────────────────────────────────────

DARK_BG    = "#0d1117"
PANEL_BG   = "#161b22"
ACCENT     = "#58a6ff"
GREEN      = "#3fb950"
RED        = "#f85149"
GOLD       = "#d29922"
TEXT_PRI   = "#e6edf3"
TEXT_SEC   = "#8b949e"
GRID_COLOR = "#21262d"

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    PANEL_BG,
    "axes.edgecolor":    GRID_COLOR,
    "axes.labelcolor":   TEXT_PRI,
    "axes.titlecolor":   TEXT_PRI,
    "xtick.color":       TEXT_SEC,
    "ytick.color":       TEXT_SEC,
    "grid.color":        GRID_COLOR,
    "grid.linewidth":    0.5,
    "text.color":        TEXT_PRI,
    "font.family":       "monospace",
    "legend.facecolor":  PANEL_BG,
    "legend.edgecolor":  GRID_COLOR,
    "legend.labelcolor": TEXT_PRI,
    "figure.dpi":        150,
})


# ─────────────────────────────────────────────
#  Helper Formatters
# ─────────────────────────────────────────────

def _pct_fmt(x, _):
    return f"{x:.0%}"

def _money_fmt(x, _):
    return f"${x:.2f}"


# ─────────────────────────────────────────────
#  Page 1: Equity Curve + Drawdown
# ─────────────────────────────────────────────

def _page_equity(
    pdf: PdfPages,
    net_returns: pd.Series,
    gross_returns: pd.Series,
    benchmark_returns: pd.Series | None,
    strategy_name: str,
) -> None:
    fig = plt.figure(figsize=(14, 10), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1.2, 1], hspace=0.08)

    # ── Top: Equity Curve ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    equity_net   = (1 + net_returns.dropna()).cumprod()
    equity_gross = (1 + gross_returns.dropna()).cumprod()

    ax1.plot(equity_net,   color=ACCENT, lw=1.8, label="Net of Costs", zorder=3)
    ax1.plot(equity_gross, color=ACCENT, lw=0.8, ls="--", alpha=0.5,
             label="Gross", zorder=2)

    if benchmark_returns is not None:
        bench = (1 + benchmark_returns.reindex(equity_net.index).dropna()).cumprod()
        ax1.plot(bench, color=TEXT_SEC, lw=1.2, ls=":", label="SPY Benchmark", zorder=1)

    ax1.fill_between(equity_net.index, 1, equity_net, alpha=0.08, color=ACCENT)
    ax1.axhline(1, color=TEXT_SEC, lw=0.5, ls="--")
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(_money_fmt))
    ax1.set_ylabel("Portfolio Value (log scale)", color=TEXT_SEC, fontsize=9)
    ax1.set_title(f"{strategy_name}  ·  Equity Curve", color=TEXT_PRI,
                  fontsize=13, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticklabels([])

    # ── Middle: Drawdown ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    dd  = drawdown_series(net_returns.dropna())
    ax2.fill_between(dd.index, 0, dd * 100, color=RED, alpha=0.7)
    ax2.plot(dd.index, dd * 100, color=RED, lw=0.8)
    ax2.set_ylabel("Drawdown (%)", color=TEXT_SEC, fontsize=9)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax2.grid(True, alpha=0.3)
    ax2.set_xticklabels([])

    # ── Bottom: Daily Returns ──────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    colors = [GREEN if r > 0 else RED for r in net_returns.dropna()]
    ax3.bar(net_returns.dropna().index, net_returns.dropna() * 100,
            color=colors, width=1, alpha=0.8)
    ax3.axhline(0, color=TEXT_SEC, lw=0.5)
    ax3.set_ylabel("Daily Ret (%)", color=TEXT_SEC, fontsize=9)
    ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax3.grid(True, alpha=0.3)

    pdf.savefig(fig, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
#  Page 2: Performance Summary Table
# ─────────────────────────────────────────────

def _page_metrics_table(
    pdf: PdfPages,
    summary_df: pd.DataFrame,
    strategy_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.axis("off")

    ax.set_title(f"{strategy_name}  ·  Performance Summary",
                 color=TEXT_PRI, fontsize=13, fontweight="bold", pad=20)

    col_labels  = summary_df.columns.tolist()
    row_labels  = summary_df.index.tolist()
    cell_values = summary_df.values.tolist()

    n_rows = len(row_labels)
    n_cols = len(col_labels)

    col_w  = 0.25
    row_h  = 0.72 / n_rows
    x_start = 0.05
    y_start = 0.88

    # Header
    for j, col in enumerate(col_labels):
        ax.text(x_start + 0.30 + j * col_w, y_start, col,
                color=ACCENT, fontsize=10, fontweight="bold",
                ha="center", va="center",
                transform=ax.transAxes)

    # Rows
    for i, (row_lbl, row_vals) in enumerate(zip(row_labels, cell_values)):
        y = y_start - (i + 1) * row_h
        bg_color = PANEL_BG if i % 2 == 0 else "#1c2128"
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_start - 0.02, y - row_h * 0.45), 0.97, row_h * 0.9,
            boxstyle="round,pad=0.01",
            facecolor=bg_color, edgecolor=GRID_COLOR, lw=0.3,
            transform=ax.transAxes, clip_on=False,
        ))
        ax.text(x_start, y, row_lbl, color=TEXT_SEC, fontsize=8.5,
                ha="left", va="center", transform=ax.transAxes)

        for j, val in enumerate(row_vals):
            # Colour positives green, negatives red for return/ratio rows
            color = TEXT_PRI
            try:
                fval = float(str(val).replace("%", ""))
                if "Return" in row_lbl or "Sharpe" in row_lbl or "Sortino" in row_lbl:
                    color = GREEN if fval > 0 else RED
                elif "Drawdown" in row_lbl or "VaR" in row_lbl or "CVaR" in row_lbl:
                    color = RED if fval < 0 else TEXT_PRI
            except Exception:
                pass

            ax.text(x_start + 0.30 + j * col_w, y, str(val),
                    color=color, fontsize=8.5, fontweight="bold",
                    ha="center", va="center", transform=ax.transAxes)

    pdf.savefig(fig, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
#  Page 3: Monthly Heatmap + Rolling Sharpe
# ─────────────────────────────────────────────

def _page_heatmap_rolling(
    pdf: PdfPages,
    net_returns: pd.Series,
    strategy_name: str,
) -> None:
    fig = plt.figure(figsize=(14, 10), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 1, height_ratios=[2, 1], hspace=0.35)

    # ── Monthly Returns Heatmap ───────────────────────────────────────
    ax1    = fig.add_subplot(gs[0])
    mtable = monthly_returns_table(net_returns)
    mtable = mtable.fillna(0)

    cmap = LinearSegmentedColormap.from_list(
        "rg", [RED, DARK_BG, GREEN], N=256
    )
    vmax = max(abs(mtable.values.max()), abs(mtable.values.min()))

    sns.heatmap(
        mtable, ax=ax1, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
        annot=True, fmt=".1f", annot_kws={"size": 7, "color": TEXT_PRI},
        linewidths=0.5, linecolor=DARK_BG,
        cbar_kws={"shrink": 0.5, "label": "Monthly Return (%)"},
    )
    ax1.set_title(f"{strategy_name}  ·  Monthly Returns (%)",
                  color=TEXT_PRI, fontsize=11, fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Year", color=TEXT_SEC, fontsize=9)
    ax1.tick_params(colors=TEXT_SEC, labelsize=8)

    # ── Rolling Sharpe ────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    rs  = rolling_sharpe(net_returns.dropna(), window=252)
    ax2.plot(rs.index, rs.values, color=GOLD, lw=1.2)
    ax2.fill_between(rs.index, 0, rs.values,
                     where=(rs.values > 0), color=GREEN, alpha=0.15)
    ax2.fill_between(rs.index, 0, rs.values,
                     where=(rs.values < 0), color=RED,   alpha=0.15)
    ax2.axhline(0, color=TEXT_SEC, lw=0.5, ls="--")
    ax2.axhline(1, color=GREEN,    lw=0.5, ls=":", alpha=0.5)
    ax2.set_title("Rolling 252-Day Sharpe Ratio",
                  color=TEXT_PRI, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Sharpe", color=TEXT_SEC, fontsize=9)
    ax2.grid(True, alpha=0.3)

    pdf.savefig(fig, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
#  Page 4: Kalman Filter Analysis
# ─────────────────────────────────────────────

def _page_kalman_analysis(
    pdf: PdfPages,
    kalman_gain: pd.DataFrame,
    eff_lookback: pd.DataFrame,
    strategy_name: str,
) -> None:
    fig = plt.figure(figsize=(14, 8), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 1, hspace=0.35)

    # ── Kalman Gain ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    for i, col in enumerate(kalman_gain.columns[:6]):      # show first 6 assets
        alpha = 0.8 if i == 0 else 0.4
        ax1.plot(kalman_gain[col].dropna(), lw=0.9, alpha=alpha, label=col)
    ax1.set_title(f"{strategy_name}  ·  Kalman Gain K_t (Adaptive Speed)",
                  color=TEXT_PRI, fontsize=11, fontweight="bold")
    ax1.set_ylabel("Kalman Gain", color=TEXT_SEC, fontsize=9)
    ax1.legend(fontsize=7, ncol=3, loc="upper right")
    ax1.grid(True, alpha=0.3)

    # ── Effective Lookback ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    for i, col in enumerate(eff_lookback.columns[:6]):
        alpha = 0.8 if i == 0 else 0.4
        ax2.plot(eff_lookback[col].dropna(), lw=0.9, alpha=alpha, label=col)
    ax2.set_title("Effective Lookback Window (Days) — Adaptive vs Fixed",
                  color=TEXT_PRI, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Equiv. EMA Lookback (days)", color=TEXT_SEC, fontsize=9)
    ax2.axhline(252, color=GOLD, lw=0.8, ls="--", alpha=0.6, label="12-month fixed")
    ax2.axhline(63,  color=RED,  lw=0.8, ls="--", alpha=0.6, label="3-month fixed")
    ax2.legend(fontsize=7, ncol=3, loc="upper right")
    ax2.grid(True, alpha=0.3)

    pdf.savefig(fig, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
#  Page 5: Monte Carlo Fan Chart
# ─────────────────────────────────────────────

def _page_montecarlo(
    pdf: PdfPages,
    net_returns: pd.Series,
    strategy_name: str,
    n_simulations: int = 1000,
    horizon_days:  int = 252,
) -> None:
    fig = plt.figure(figsize=(14, 8), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(1, 2, width_ratios=[3, 1], wspace=0.25)

    # ── Fan Chart ─────────────────────────────────────────────────────
    ax1   = fig.add_subplot(gs[0])
    paths = block_bootstrap_paths(
        net_returns, n_simulations, horizon_days, block_size=20
    )
    fan = summarise_paths(paths)
    x   = np.arange(horizon_days)

    ax1.fill_between(x, fan["p5"],  fan["p95"], alpha=0.15, color=ACCENT, label="5–95%")
    ax1.fill_between(x, fan["p25"], fan["p75"], alpha=0.30, color=ACCENT, label="25–75%")
    ax1.plot(x, fan["p50"],  color=ACCENT, lw=1.8, label="Median")
    ax1.plot(x, fan["mean"], color=GOLD,   lw=1.2, ls="--", label="Mean")
    ax1.axhline(1.0, color=TEXT_SEC, lw=0.8, ls="--")

    ax1.set_title(f"{strategy_name}  ·  Monte Carlo ({n_simulations:,} paths, {horizon_days//21}m horizon)",
                  color=TEXT_PRI, fontsize=11, fontweight="bold")
    ax1.set_xlabel("Trading Days Forward", color=TEXT_SEC, fontsize=9)
    ax1.set_ylabel("Portfolio Value", color=TEXT_SEC, fontsize=9)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Risk Metrics Table ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    mc_metrics = monte_carlo_risk_metrics(paths)

    ax2.set_title("MC Risk Metrics", color=TEXT_PRI, fontsize=10, fontweight="bold")
    y = 0.90
    for k, v in mc_metrics.items():
        color = RED if "Loss" in k or "Drawdown" in k else GREEN
        ax2.text(0.05, y, k,   transform=ax2.transAxes, color=TEXT_SEC, fontsize=7.5)
        ax2.text(0.95, y, str(v), transform=ax2.transAxes, color=color,
                 fontsize=8.5, fontweight="bold", ha="right")
        y -= 0.11

    pdf.savefig(fig, facecolor=DARK_BG, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────
#  Master Tearsheet Builder
# ─────────────────────────────────────────────

def generate_tearsheet(
    backtest_result: dict,
    signals_dict:    dict,
    net_returns:     pd.Series,
    benchmark_returns: pd.Series | None = None,
    strategy_name:   str = "Kalman TSMOM Strategy",
    output_path:     str = "tearsheet.pdf",
    config:          dict | None = None,
) -> str:
    """
    Generate the full multi-page PDF tearsheet.

    Parameters
    ----------
    backtest_result   : dict   — output from engine.run_backtest()
    signals_dict      : dict   — output from momentum.build_signals()
    net_returns       : pd.Series — daily net returns
    benchmark_returns : pd.Series — optional benchmark (e.g. SPY)
    strategy_name     : str
    output_path       : str    — path to save PDF
    config            : dict   — strategy config

    Returns
    -------
    str : path to saved PDF
    """
    from universe import CONFIG
    if config is None:
        config = CONFIG

    gross_returns = backtest_result["daily_gross_returns"]

    summary_df = performance_summary(
        returns=net_returns,
        benchmark_returns=benchmark_returns,
        ann_factor=config["annualisation"],
        var_levels=config["var_confidence"],
        label=strategy_name,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(str(output_path)) as pdf:
        # Cover metadata
        d = pdf.infodict()
        d["Title"]   = f"{strategy_name} — Backtest Tearsheet"
        d["Author"]  = "TSMOM Research Engine"
        d["Subject"] = "Quantitative Strategy Analysis"

        print("  Generating Page 1: Equity Curve & Drawdown...")
        _page_equity(pdf, net_returns, gross_returns, benchmark_returns, strategy_name)

        print("  Generating Page 2: Performance Metrics Table...")
        _page_metrics_table(pdf, summary_df, strategy_name)

        print("  Generating Page 3: Monthly Heatmap & Rolling Sharpe...")
        _page_heatmap_rolling(pdf, net_returns, strategy_name)

        print("  Generating Page 4: Kalman Filter Analysis...")
        _page_kalman_analysis(
            pdf,
            signals_dict["kalman_gain"],
            signals_dict["eff_lookback"],
            strategy_name,
        )

        print("  Generating Page 5: Monte Carlo Simulation...")
        _page_montecarlo(
            pdf, net_returns, strategy_name,
            n_simulations=config["mc_simulations"],
            horizon_days=config["mc_horizon"],
        )

    print(f"\n✅ Tearsheet saved to: {output_path}")
    return str(output_path)