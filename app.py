"""
app.py
------
Streamlit dashboard for the Kalman TSMOM strategy.

Run:
    cd tsmom_project
    streamlit run app.py

Features:
    - Sidebar controls for all strategy parameters
    - Live backtest re-run on parameter change (cached)
    - Equity curve, drawdown, rolling Sharpe
    - Monthly returns heatmap
    - Current positions table with signal bars
    - Kalman gain + effective lookback charts
    - Full risk metrics vs benchmark
    - Monte Carlo fan chart
    - Return distribution histogram
    - PDF tearsheet download button
"""

import sys
import warnings
import io
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# ─────────────────────────────────────────────
#  Page config — must be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Kalman TSMOM · Strategy Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* Main background */
  .stApp { background-color: #0a0c0f; }
  section[data-testid="stSidebar"] { background-color: #111318; border-right: 1px solid #1f2530; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #111318;
    border: 1px solid #1f2530;
    border-radius: 8px;
    padding: 14px 16px;
  }
  [data-testid="stMetricLabel"] { font-size: 10px !important; color: #64748b !important; letter-spacing: 0.6px; font-family: 'IBM Plex Mono', monospace; }
  [data-testid="stMetricValue"] { font-size: 22px !important; font-family: 'IBM Plex Mono', monospace; }
  [data-testid="stMetricDelta"] { font-size: 11px !important; font-family: 'IBM Plex Mono', monospace; }

  /* Headings */
  h1 { font-family: 'IBM Plex Mono', monospace !important; font-size: 18px !important; color: #e2e8f0 !important; }
  h2, h3 { font-family: 'IBM Plex Mono', monospace !important; font-size: 12px !important;
            color: #64748b !important; text-transform: uppercase; letter-spacing: 0.8px; }

  /* Dataframe */
  [data-testid="stDataFrame"] { border: 1px solid #1f2530; border-radius: 8px; }

  /* Sidebar labels */
  .stSlider label, .stSelectbox label, .stMultiSelect label, .stCheckbox label {
    font-size: 11px !important; color: #94a3b8 !important;
    font-family: 'IBM Plex Mono', monospace !important;
  }

  /* Divider */
  hr { border-color: #1f2530 !important; }

  /* Plotly charts background */
  .js-plotly-plot { border-radius: 8px; border: 1px solid #1f2530; }

  /* Button */
  .stDownloadButton > button {
    background: #1d3461 !important; color: #60a5fa !important;
    border: 1px solid #2d4a7a !important; border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 11px !important;
  }
  .stButton > button {
    background: #1a2030 !important; color: #94a3b8 !important;
    border: 1px solid #1f2530 !important; border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 11px !important;
    width: 100%;
  }
  .stButton > button:hover { border-color: #3b82f6 !important; color: #e2e8f0 !important; }

  /* Status */
  .stAlert { border-radius: 8px !important; font-family: 'IBM Plex Mono', monospace !important; }

  /* Info box */
  .info-box {
    background: #111318; border: 1px solid #1f2530; border-radius: 8px;
    padding: 12px 16px; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; color: #64748b; margin-bottom: 8px;
  }
</style>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Plotly theme
# ─────────────────────────────────────────────
PLOTLY_THEME = dict(
    paper_bgcolor="#111318",
    plot_bgcolor="#111318",
    font=dict(family="IBM Plex Mono", color="#64748b", size=10),
    xaxis=dict(gridcolor="#1f2530", linecolor="#1f2530", tickfont=dict(size=9)),
    yaxis=dict(gridcolor="#1f2530", linecolor="#1f2530", tickfont=dict(size=9)),
    margin=dict(l=48, r=16, t=28, b=36),
)
C = dict(net="#3b82f6", gross="#1d4ed8", spy="#475569",
         green="#22c55e", red="#ef4444", amber="#f59e0b",
         teal="#14b8a6", purple="#a78bfa", muted="#475569")

def apply_theme(fig, title="", height=300):
    fig.update_layout(**PLOTLY_THEME, height=height,
                      title=dict(text=title, font=dict(size=10, color="#64748b"), x=0),
                      showlegend=False)
    return fig

# ─────────────────────────────────────────────
#  Sidebar — Strategy Parameters
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙ Strategy Parameters")
    st.markdown("---")

    st.markdown("### Universe")
    start_year = st.selectbox("Start year", [2005, 2007, 2010, 2012], index=1)
    end_year   = st.selectbox("End year",   [2022, 2023, 2024], index=2)

    available_tickers = {
        "SPY — S&P 500":           "SPY",
        "QQQ — NASDAQ 100":        "QQQ",
        "IWM — Russell 2000":      "IWM",
        "EFA — MSCI EAFE":         "EFA",
        "EEM — MSCI EM":           "EEM",
        "MDY — S&P MidCap":        "MDY",
        "TLT — 20Y Treasury":      "TLT",
        "IEF — 7-10Y Treasury":    "IEF",
        "HYG — High Yield":        "HYG",
        "LQD — Investment Grade":  "LQD",
        "GLD — Gold":              "GLD",
        "SLV — Silver":            "SLV",
        "USO — Crude Oil":         "USO",
        "DBA — Agriculture":       "DBA",
        "DBC — Broad Commodity":   "DBC",
    }
    default_tickers = ["SPY — S&P 500","QQQ — NASDAQ 100","IWM — Russell 2000",
                       "EFA — MSCI EAFE","EEM — MSCI EM","MDY — S&P MidCap",
                       "TLT — 20Y Treasury","IEF — 7-10Y Treasury","HYG — High Yield",
                       "LQD — Investment Grade","GLD — Gold","SLV — Silver",
                       "USO — Crude Oil","DBA — Agriculture","DBC — Broad Commodity"]
    selected_labels = st.multiselect("Assets", list(available_tickers.keys()),
                                     default=default_tickers)
    selected_tickers = [available_tickers[l] for l in selected_labels]

    st.markdown("---")
    st.markdown("### Risk & Sizing")
    target_vol   = st.slider("Vol target (%)",  5, 30, 15, step=1) / 100
    max_leverage = st.slider("Max leverage (x)", 1.0, 5.0, 3.0, step=0.5)
    cost_bps     = st.slider("Transaction cost (bps)", 0, 20, 5, step=1)

    st.markdown("---")
    st.markdown("### Kalman Filter")
    mom_window1 = st.selectbox("Primary window", [21, 42, 63, 126, 252],
                                index=3, format_func=lambda x: f"{x}d (~{x//21}M)")
    mom_window2 = st.selectbox("Secondary window", [63, 126, 252],
                                index=2, format_func=lambda x: f"{x}d (~{x//21}M)")
    ewma_hl     = st.slider("EWMA halflife (days)", 10, 60, 21, step=5)
    use_dual    = st.checkbox("Dual-signal blend (50/50)", value=True)

    st.markdown("---")
    st.markdown("### Filters")
    use_trend      = st.checkbox("200-day trend filter", value=True)
    trend_window   = st.slider("Trend MA window", 100, 300, 200, step=25,
                                disabled=not use_trend)
    use_mle        = st.checkbox("MLE param estimation", value=True)
    insample_end   = st.selectbox("In-sample end", ["2013-12-31","2014-12-31",
                                   "2015-12-31","2016-12-31"], index=2)

    st.markdown("---")
    st.markdown("### Monte Carlo")
    mc_sims    = st.slider("Simulations", 200, 2000, 1000, step=200)
    mc_horizon = st.slider("Horizon (days)", 63, 504, 252, step=63)

    st.markdown("---")
    run_btn = st.button("▶  RUN BACKTEST")

# ─────────────────────────────────────────────
#  Build config from sidebar
# ─────────────────────────────────────────────
sidebar_config = {
    "start_date":               f"{start_year}-01-01",
    "end_date":                 f"{end_year}-12-31",
    "target_vol":               target_vol,
    "max_leverage":             max_leverage,
    "transaction_cost":         cost_bps / 10_000,
    "vol_lookback":             60,
    "min_history":              252,
    "kalman_q":                 1e-4,
    "kalman_lambda_r":          1.0,
    "kalman_momentum_window":   mom_window1,
    "kalman_momentum_window2":  mom_window2,
    "kalman_estimate_params":   use_mle,
    "kalman_insample_end":      insample_end,
    "use_dual_signal":          use_dual,
    "use_trend_filter":         use_trend,
    "trend_filter_window":      trend_window,
    "ewma_halflife":            ewma_hl,
    "annualisation":            252,
    "rf_rate":                  0.0,
    "var_confidence":           [0.95, 0.99],
    "mc_simulations":           mc_sims,
    "mc_horizon":               mc_horizon,
}

# ─────────────────────────────────────────────
#  Cached backtest runner
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_pipeline(tickers: tuple, config_key: str, config: dict):
    """
    Full pipeline: data → signals → backtest → metrics.
    Cached by (tickers, config_key) so re-runs only happen on param change.
    config_key is a deterministic string hash of config for cache invalidation.
    """
    from fetch       import download_prices, align_prices, compute_returns
    from momentum import build_signals
    from engine  import run_backtest
    from metrics     import (performance_summary, drawdown_table,
                                   drawdown_series, monthly_returns_table,
                                   rolling_sharpe, value_at_risk, conditional_var)
    from montecarlo  import block_bootstrap_paths, summarise_paths, monte_carlo_risk_metrics

    # ── 1. Data ──────────────────────────────────────────────────────────
    prices_raw = download_prices(
        tickers=list(tickers),
        start=config["start_date"],
        end=config["end_date"],
        use_cache=True,
    )
    prices  = align_prices(prices_raw)
    returns = compute_returns(prices)

    common = prices.columns.intersection(returns.columns)
    prices  = prices[common]
    returns = returns[common]

    # ── 2. Signals ────────────────────────────────────────────────────────
    signals_dict = build_signals(
        returns=returns,
        prices=prices,
        config=config,
        estimate_params=False,
    )
    positions = signals_dict["positions"]

    # ── 3. Backtest ───────────────────────────────────────────────────────
    benchmark_returns = returns.get("SPY")
    result = run_backtest(
        returns=returns,
        positions=positions,
        config=config,
        benchmark_returns=benchmark_returns,
    )

    net_rets   = result["daily_net_returns"]
    gross_rets = result["daily_gross_returns"]

    # ── 4. Metrics ────────────────────────────────────────────────────────
    summary = performance_summary(
        returns=net_rets,
        benchmark_returns=benchmark_returns,
        ann_factor=config["annualisation"],
        var_levels=config["var_confidence"],
        label="Kalman TSMOM",
    )

    dd_series  = drawdown_series(net_rets)
    roll_sh    = rolling_sharpe(net_rets, window=252)
    monthly_tbl = monthly_returns_table(net_rets)
    dd_tbl     = drawdown_table(net_rets, top_n=5)

    # ── 5. Monte Carlo ────────────────────────────────────────────────────
    mc_paths  = block_bootstrap_paths(
        net_rets,
        n_simulations=config["mc_simulations"],
        horizon_days=config["mc_horizon"],
    )
    mc_fan    = summarise_paths(mc_paths)
    mc_risk   = monte_carlo_risk_metrics(mc_paths)

    # ── 6. Equity curves ──────────────────────────────────────────────────
    equity_net   = (1 + net_rets).cumprod()
    equity_gross = (1 + gross_rets).cumprod()
    equity_bench = None
    if benchmark_returns is not None:
        b = benchmark_returns.reindex(net_rets.index).dropna()
        equity_bench = (1 + b).cumprod()

    return {
        "returns":       net_rets,
        "gross_returns": gross_rets,
        "equity_net":    equity_net,
        "equity_gross":  equity_gross,
        "equity_bench":  equity_bench,
        "benchmark_returns": benchmark_returns,
        "positions":     positions,
        "signals_dict":  signals_dict,
        "summary":       summary,
        "dd_series":     dd_series,
        "roll_sharpe":   roll_sh,
        "monthly_tbl":   monthly_tbl,
        "dd_table":      dd_tbl,
        "mc_fan":        mc_fan,
        "mc_risk":       mc_risk,
        "prices":        prices,
        "returns_full":  returns,
        "result":        result,
    }

# ─────────────────────────────────────────────
#  Session state: trigger initial run
# ─────────────────────────────────────────────
if "data" not in st.session_state or run_btn:
    st.session_state["config"]     = sidebar_config
    st.session_state["tickers"]    = tuple(selected_tickers)
    st.session_state["config_key"] = str(sorted(sidebar_config.items()))

# ─────────────────────────────────────────────
#  Run pipeline (with spinner)
# ─────────────────────────────────────────────
config_key = str(sorted(sidebar_config.items()))

with st.spinner("Running Kalman TSMOM pipeline…"):
    try:
        data = run_pipeline(
            tickers=tuple(selected_tickers),
            config_key=config_key,
            config=sidebar_config,
        )
        st.session_state["data"]  = data
        st.session_state["error"] = None
    except Exception as e:
        st.session_state["error"] = str(e)

if st.session_state.get("error"):
    st.error(f"Pipeline error: {st.session_state['error']}")
    st.stop()

data = st.session_state["data"]

# ─────────────────────────────────────────────
#  Extract results
# ─────────────────────────────────────────────
net_rets     = data["returns"]
equity_net   = data["equity_net"]
equity_gross = data["equity_gross"]
equity_bench = data["equity_bench"]
bench_rets   = data["benchmark_returns"]
positions    = data["positions"]
signals_dict = data["signals_dict"]
summary      = data["summary"]
dd_series    = data["dd_series"]
roll_sh      = data["roll_sharpe"]
monthly_tbl  = data["monthly_tbl"]
dd_tbl       = data["dd_table"]
mc_fan       = data["mc_fan"]
mc_risk      = data["mc_risk"]
prices       = data["prices"]
result       = data["result"]
kalman_gain  = signals_dict["kalman_gain"]
eff_lookback = signals_dict["eff_lookback"]

# Extract summary values
def get_metric(key, col=0):
    try:
        return float(str(summary.iloc[summary.index.get_loc(key), col]).replace('%',''))
    except:
        return np.nan

ann_ret   = get_metric("Annualised Return (%)")
ann_vol   = get_metric("Annualised Vol (%)")
sharpe    = get_metric("Sharpe Ratio")
sortino   = get_metric("Sortino Ratio")
calmar    = get_metric("Calmar Ratio")
max_dd    = get_metric("Max Drawdown (%)")
hit_rate  = get_metric("Hit Rate (%)")

# Benchmark metrics
b_ret     = get_metric("Annualised Return (%)", 1) if summary.shape[1] > 1 else np.nan
b_sharpe  = get_metric("Sharpe Ratio", 1) if summary.shape[1] > 1 else np.nan
b_mdd     = get_metric("Max Drawdown (%)", 1) if summary.shape[1] > 1 else np.nan

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
col_title, col_info = st.columns([3, 1])
with col_title:
    st.markdown(
        f"# 📈 Kalman TSMOM Strategy Dashboard",
    )
    st.markdown(
        f"<div class='info-box'>"
        f"Universe: {len(selected_tickers)} assets · "
        f"Period: {sidebar_config['start_date']} → {sidebar_config['end_date']} · "
        f"Vol target: {target_vol*100:.0f}% · "
        f"Max leverage: {max_leverage:.1f}x · "
        f"Costs: {cost_bps}bps/side · "
        f"Kalman: Adaptive R_t = λ·σ²_t"
        f"</div>",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────
#  METRIC CARDS
# ─────────────────────────────────────────────
m1,m2,m3,m4,m5,m6,m7 = st.columns(7)

m1.metric("Ann. Return",  f"{ann_ret:+.1f}%",
          f"SPY {b_ret:+.1f}%" if not np.isnan(b_ret) else None)
m2.metric("Sharpe Ratio", f"{sharpe:.2f}",
          f"SPY {b_sharpe:.2f}" if not np.isnan(b_sharpe) else None)
m3.metric("Sortino Ratio",f"{sortino:.2f}")
m4.metric("Max Drawdown", f"{max_dd:.1f}%",
          f"SPY {b_mdd:.1f}%" if not np.isnan(b_mdd) else None)
m5.metric("Ann. Vol",     f"{ann_vol:.1f}%",   f"target {target_vol*100:.0f}%")
m6.metric("Hit Rate",     f"{hit_rate:.1f}%")
m7.metric("Calmar Ratio", f"{calmar:.2f}")

st.markdown("---")

# ─────────────────────────────────────────────
#  EQUITY CURVE + POSITIONS
# ─────────────────────────────────────────────
col_eq, col_pos = st.columns([2, 1])

with col_eq:
    st.markdown("### Equity Curve")

    # Toggle: linear vs log scale
    eq_scale = st.radio("Y-axis", ["Linear", "Log"], index=0,
                        horizontal=True, label_visibility="collapsed")

    fig = go.Figure()

    # Convert to % growth for linear scale — much more readable
    if eq_scale == "Linear":
        y_net   = (equity_net / equity_net.iloc[0] - 1) * 100
        y_gross = (equity_gross / equity_gross.iloc[0] - 1) * 100
        y_label = "Total Return (%)"
        y_fmt   = ".0f"
        y_sfx   = "%"
    else:
        y_net   = equity_net
        y_gross = equity_gross
        y_label = "Portfolio Value ($)"
        y_fmt   = ".2f"
        y_sfx   = ""

    fig.add_trace(go.Scatter(
        x=y_net.index, y=y_net.values,
        name="Strategy (net)",
        line=dict(color=C["net"], width=2),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.06)",
        hovertemplate="%{x|%Y-%m-%d}<br>Net: %{y:,.1f}" + y_sfx + "<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=y_gross.index, y=y_gross.values,
        name="Gross",
        line=dict(color="#4d7cc7", width=1, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}<br>Gross: %{y:,.1f}" + y_sfx + "<extra></extra>",
    ))
    if equity_bench is not None:
        if eq_scale == "Linear":
            y_bench = (equity_bench / equity_bench.iloc[0] - 1) * 100
        else:
            y_bench = equity_bench
        fig.add_trace(go.Scatter(
            x=y_bench.index, y=y_bench.values,
            name="SPY",
            line=dict(color="#64748b", width=1.2, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>SPY: %{y:,.1f}" + y_sfx + "<extra></extra>",
        ))

    yaxis_cfg = dict(
        title=dict(text=y_label, font=dict(size=10, color="#64748b"), standoff=8),
        tickfont=dict(size=11, color="#94a3b8"),
        gridcolor="#1a2030",
        ticksuffix=y_sfx,
        nticks=7,
        zeroline=True,
        zerolinecolor="#2a3040",
        zerolinewidth=1,
    )
    if eq_scale == "Log":
        yaxis_cfg["type"] = "log"
        yaxis_cfg["tickformat"] = "$.1f"
        yaxis_cfg.pop("ticksuffix", None)
        yaxis_cfg.pop("nticks", None)
        yaxis_cfg["dtick"] = 0.301   # log10(2) — ticks at ×2 intervals only

    fig.update_layout(
        paper_bgcolor="#111318",
        plot_bgcolor="#111318",
        font=dict(family="IBM Plex Mono", color="#64748b", size=10),
        height=300,
        margin=dict(l=72, r=16, t=16, b=48),
        hovermode="x unified",
        showlegend=True,
        legend=dict(
            orientation="h",
            x=0.5, xanchor="center",
            y=1.08, yanchor="bottom",
            font=dict(size=11, color="#94a3b8"),
            bgcolor="rgba(0,0,0,0)",
            itemsizing="constant",
            traceorder="normal",
        ),
        xaxis=dict(
            gridcolor="#1a2030",
            tickfont=dict(size=11, color="#94a3b8"),
            showline=False,
        ),
        yaxis=yaxis_cfg,
    )
    st.plotly_chart(fig, use_container_width=True)

with col_pos:
    st.markdown("### Current Positions")
    # Latest non-null positions
    latest_pos = positions.dropna(how="all").iloc[-1]
    latest_sig = signals_dict["norm_signal"].dropna(how="all").iloc[-1]
    latest_vol = signals_dict["vol"].dropna(how="all").iloc[-1]

    pos_df = pd.DataFrame({
        "Ticker":   latest_pos.index,
        "Signal":   [round(float(latest_sig.get(t, np.nan)), 3) for t in latest_pos.index],
        "Position": [round(float(latest_pos[t]) * 100, 1) for t in latest_pos.index],
        "Vol (%)":  [round(float(latest_vol.get(t, np.nan)) * 100, 1) for t in latest_pos.index],
    }).dropna()
    pos_df = pos_df.sort_values("Position", ascending=False)

    # Colour-coded position bars via plotly
    fig2 = go.Figure(go.Bar(
        x=pos_df["Position"],
        y=pos_df["Ticker"],
        orientation="h",
        marker_color=[C["green"] if v >= 0 else C["red"] for v in pos_df["Position"]],
        text=[f"{v:+.1f}%" for v in pos_df["Position"]],
        textposition="outside",
        textfont=dict(size=9),
    ))
    fig2.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis', 'margin']}, height=260,
        title=dict(text="Position weights (%)", font=dict(size=10,color="#64748b"),x=0),
        xaxis=dict(title=None, ticksuffix="%", gridcolor="#1f2530"),
        yaxis=dict(title=None, gridcolor="#1f2530"),
        margin=dict(l=40, r=60, t=28, b=20),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
#  DRAWDOWN + ROLLING SHARPE
# ─────────────────────────────────────────────
col_dd, col_rs = st.columns(2)

with col_dd:
    st.markdown("### Drawdown")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd_series.index, y=dd_series.values * 100,
        fill="tozeroy", fillcolor="rgba(239,68,68,0.12)",
        line=dict(color=C["red"], width=1),
        name="Drawdown",
        hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=185,
        title=dict(text=f"Max DD: {max_dd:.1f}%", font=dict(size=10,color="#64748b"),x=0),
        yaxis=dict(ticksuffix="%", gridcolor="#1f2530"),
        xaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_rs:
    st.markdown("### Rolling Sharpe (252d)")
    rs_clean = roll_sh.dropna()
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=5,   fillcolor="rgba(34,197,94,0.04)",  line_width=0)
    fig.add_hrect(y0=-5, y1=0,  fillcolor="rgba(239,68,68,0.04)",  line_width=0)
    fig.add_hline(y=0, line=dict(color="#334155", width=0.8, dash="dot"))
    fig.add_hline(y=1, line=dict(color="#1a3a20", width=0.5, dash="dot"))
    fig.add_trace(go.Scatter(
        x=rs_clean.index, y=rs_clean.values,
        line=dict(color=C["amber"], width=1.2),
        fill="tozeroy", fillcolor="rgba(245,158,11,0.06)",
        name="Rolling Sharpe",
        hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=185,
        title=dict(text="Annualised (trailing 252d)", font=dict(size=10,color="#64748b"),x=0),
        yaxis=dict(gridcolor="#1f2530"),
        xaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  MONTHLY HEATMAP
# ─────────────────────────────────────────────
st.markdown("### Monthly Returns (%)")

if not monthly_tbl.empty:
    mtbl = monthly_tbl.copy()

    # Add YTD column
    def ytd(row):
        vals = row.dropna() / 100
        return round(((1 + vals).prod() - 1) * 100, 2)
    mtbl["YTD"] = mtbl.apply(ytd, axis=1)

    fig = go.Figure(go.Heatmap(
        z=mtbl.values,
        x=list(mtbl.columns),
        y=[str(y) for y in mtbl.index],
        colorscale=[[0,"rgba(239,68,68,0.85)"], [0.5,"rgba(30,40,55,0.9)"], [1,"rgba(34,197,94,0.85)"]],
        zmid=0,
        text=[[f"{v:+.1f}" if not np.isnan(v) else "" for v in row] for row in mtbl.values],
        texttemplate="%{text}",
        textfont=dict(size=9, family="IBM Plex Mono"),
        hovertemplate="%{y} %{x}: %{z:.1f}%<extra></extra>",
        showscale=True,
        colorbar=dict(thickness=8, len=0.8, tickfont=dict(size=8), ticksuffix="%"),
    ))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis', 'margin']}, height=max(220, len(mtbl) * 22 + 60),
        title=dict(text="Net of transaction costs", font=dict(size=10,color="#64748b"),x=0),
        xaxis=dict(side="top", gridcolor="#1f2530"),
        yaxis=dict(autorange="reversed", gridcolor="#1f2530"),
        margin=dict(l=48, r=80, t=48, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  KALMAN GAIN + EFFECTIVE LOOKBACK
# ─────────────────────────────────────────────
st.markdown("### Kalman Filter — Adaptive Lookback Analysis")
col_kg, col_el = st.columns(2)

palette = [C["net"], C["teal"], C["amber"], C["purple"], C["green"], C["red"]]

with col_kg:
    fig = go.Figure()
    for i, ticker in enumerate(kalman_gain.columns[:6]):
        series = kalman_gain[ticker].dropna()
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values,
            name=ticker,
            line=dict(color=palette[i % len(palette)], width=1.0 if i == 0 else 0.7),
            opacity=1.0 if i == 0 else 0.6,
            hovertemplate=f"{ticker}: %{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=230, showlegend=True,
        title=dict(text="K_t — high during vol spikes (2008, 2020) = shorter lookback",
                   font=dict(size=10,color="#64748b"),x=0),
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h", x=0, y=1.12),
        yaxis=dict(range=[0,1], gridcolor="#1f2530"),
        xaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_el:
    fig = go.Figure()
    for i, ticker in enumerate(eff_lookback.columns[:6]):
        series = eff_lookback[ticker].dropna()
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values,
            name=ticker,
            line=dict(color=palette[i % len(palette)], width=1.0 if i == 0 else 0.7),
            opacity=1.0 if i == 0 else 0.6,
        ))
    # Reference lines
    fig.add_hline(y=252, line=dict(color=C["amber"], width=0.8, dash="dot"),
                  annotation_text="12M", annotation_font_size=8)
    fig.add_hline(y=63,  line=dict(color=C["red"],   width=0.8, dash="dot"),
                  annotation_text="3M",  annotation_font_size=8)
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=230, showlegend=True,
        title=dict(text="Effective lookback window (days) — adaptive vs fixed",
                   font=dict(size=10,color="#64748b"),x=0),
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h", x=0, y=1.12),
        yaxis=dict(range=[0, 300], gridcolor="#1f2530"),
        xaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  RISK METRICS TABLE + DISTRIBUTION
# ─────────────────────────────────────────────
st.markdown("### Risk Analytics")
col_rm, col_dist = st.columns([1, 1])

with col_rm:
    st.markdown("#### Performance Summary")
    display_summary = summary.copy()
    display_summary.columns = [c.replace("Kalman TSMOM", "Strategy") for c in display_summary.columns]
    st.dataframe(
        display_summary.style
            .format("{:.2f}")
            .background_gradient(cmap="RdYlGn", axis=1, subset=pd.IndexSlice[:, :])
            .set_properties(**{"font-family": "IBM Plex Mono", "font-size": "11px"}),
        use_container_width=True,
        height=400,
    )

with col_dist:
    st.markdown("#### Daily Return Distribution")
    bins = np.linspace(net_rets.min(), net_rets.max(), 60)
    hist, edges = np.histogram(net_rets.dropna(), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    colors  = [C["green"] if c > 0 else C["red"] for c in centers]
    fig = go.Figure(go.Bar(
        x=centers * 100, y=hist,
        marker_color=colors, marker_line_width=0,
        hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
    ))
    # Normal overlay
    mu  = net_rets.mean()
    sig = net_rets.std()
    x_norm = np.linspace(net_rets.min(), net_rets.max(), 200)
    y_norm = np.exp(-0.5*((x_norm-mu)/sig)**2) / (sig*np.sqrt(2*np.pi))
    y_norm = y_norm * len(net_rets) * (bins[1]-bins[0])
    fig.add_trace(go.Scatter(
        x=x_norm*100, y=y_norm,
        line=dict(color=C["amber"], width=1.2, dash="dot"),
        name="Normal",
    ))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=380,
        title=dict(text=f"μ={mu*100:.3f}%  σ={sig*100:.2f}%  skew={net_rets.skew():.2f}  kurt={net_rets.kurtosis():.1f}",
                   font=dict(size=10,color="#64748b"),x=0),
        xaxis=dict(ticksuffix="%", gridcolor="#1f2530"),
        yaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  MONTE CARLO + DRAWDOWN TABLE
# ─────────────────────────────────────────────
st.markdown("### Monte Carlo & Drawdowns")
col_mc, col_dd2 = st.columns([3, 2])

with col_mc:
    st.markdown(f"#### {mc_sims:,} Paths · {mc_horizon}d Horizon")
    x = list(range(len(mc_fan)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=mc_fan["p95"], fill=None,
        line=dict(color="rgba(59,130,246,0)"), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=mc_fan["p5"], fill="tonexty",
        fillcolor="rgba(59,130,246,0.07)", line=dict(color="rgba(59,130,246,0)"),
        name="5–95%"))
    fig.add_trace(go.Scatter(x=x, y=mc_fan["p75"], fill=None,
        line=dict(color="rgba(59,130,246,0)"), showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=mc_fan["p25"], fill="tonexty",
        fillcolor="rgba(59,130,246,0.14)", line=dict(color="rgba(59,130,246,0)"),
        name="25–75%"))
    fig.add_trace(go.Scatter(x=x, y=mc_fan["p50"],
        line=dict(color=C["net"], width=1.5), name="Median"))
    fig.add_trace(go.Scatter(x=x, y=mc_fan["mean"],
        line=dict(color=C["amber"], width=1, dash="dot"), name="Mean"))
    fig.add_hline(y=1.0, line=dict(color="#334155", width=0.8, dash="dot"))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=280, showlegend=True,
        title=dict(text="Block-bootstrap Monte Carlo · Forward equity paths",
                   font=dict(size=10,color="#64748b"),x=0),
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h"),
        xaxis=dict(title="Trading Days", gridcolor="#1f2530"),
        yaxis=dict(title="Portfolio Value", tickformat="$.3f", gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_dd2:
    st.markdown("#### MC Risk + Top Drawdowns")
    # MC metrics
    mc_df = pd.DataFrame(list(mc_risk.items()), columns=["Metric", "Value"])
    st.dataframe(mc_df.style.set_properties(**{"font-family":"IBM Plex Mono","font-size":"11px"}),
                 use_container_width=True, height=160, hide_index=True)

    # Drawdown table
    if not dd_tbl.empty:
        dd_display = dd_tbl.copy()
        for col in ["peak_date","trough_date","recovery_date"]:
            if col in dd_display.columns:
                dd_display[col] = dd_display[col].astype(str).str[:10]
        st.dataframe(
            dd_display.style.set_properties(**{"font-family":"IBM Plex Mono","font-size":"10px"}),
            use_container_width=True, height=200, hide_index=True,
        )

# ─────────────────────────────────────────────
#  ASSET-LEVEL ANALYSIS
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("### Asset-Level Deep Dive")

selected_asset = st.selectbox(
    "Select asset",
    options=list(prices.columns),
    index=0,
)

col_a1, col_a2, col_a3 = st.columns(3)

with col_a1:
    # Price + signal overlay
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    price_series = prices[selected_asset].dropna()
    fig.add_trace(go.Scatter(
        x=price_series.index, y=price_series.values,
        name="Price", line=dict(color=C["muted"], width=1),
    ), secondary_y=False)
    sig_series = signals_dict["norm_signal"][selected_asset].dropna() if selected_asset in signals_dict["norm_signal"] else pd.Series()
    if not sig_series.empty:
        fig.add_trace(go.Scatter(
            x=sig_series.index, y=sig_series.values,
            name="Signal", line=dict(color=C["net"], width=1),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
        ), secondary_y=True)
    fig.update_layout(**PLOTLY_THEME, height=220,
        title=dict(text=f"{selected_asset} — Price & Kalman Signal",
                   font=dict(size=10,color="#64748b"),x=0),
        showlegend=True,
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h"),
    )
    fig.update_yaxes(title_text="Price ($)", secondary_y=False, gridcolor="#1f2530")
    fig.update_yaxes(title_text="Signal", secondary_y=True, gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

with col_a2:
    # Position over time
    if selected_asset in positions.columns:
        pos_series = positions[selected_asset].dropna()
        fig = go.Figure(go.Scatter(
            x=pos_series.index, y=pos_series.values * 100,
            fill="tozeroy", fillcolor="rgba(59,130,246,0.07)",
            line=dict(color=C["net"], width=1),
        ))
        fig.add_hline(y=0, line=dict(color="#334155", width=0.5))
        fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=220,
            title=dict(text=f"{selected_asset} — Position Weight (%)",
                       font=dict(size=10,color="#64748b"),x=0),
            yaxis=dict(ticksuffix="%", gridcolor="#1f2530"),
            xaxis=dict(gridcolor="#1f2530"),
        )
        st.plotly_chart(fig, use_container_width=True)

with col_a3:
    # Kalman gain for this asset
    if selected_asset in kalman_gain.columns:
        kg_series = kalman_gain[selected_asset].dropna()
        el_series = eff_lookback[selected_asset].dropna()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(
            x=kg_series.index, y=kg_series.values,
            name="K_t", line=dict(color=C["teal"], width=1.2),
        ), secondary_y=False)
        fig.add_trace(go.Scatter(
            x=el_series.index, y=el_series.values,
            name="Eff. lookback", line=dict(color=C["amber"], width=0.8, dash="dot"),
        ), secondary_y=True)
        fig.update_layout(**PLOTLY_THEME, height=220,
            title=dict(text=f"{selected_asset} — Kalman Gain & Lookback",
                       font=dict(size=10,color="#64748b"),x=0),
            showlegend=True,
            legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h"),
        )
        fig.update_yaxes(title_text="K_t", secondary_y=False,
                         range=[0,1], gridcolor="#1f2530")
        fig.update_yaxes(title_text="Days", secondary_y=True, gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  TURNOVER + LEVERAGE
# ─────────────────────────────────────────────
st.markdown("### Portfolio Dynamics")
col_to, col_lev = st.columns(2)

with col_to:
    turnover = result["daily_turnover"].dropna()
    roll_to  = turnover.rolling(21).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=turnover.index, y=turnover.values,
        marker_color="rgba(59,130,246,0.2)", name="Daily turnover"))
    fig.add_trace(go.Scatter(x=roll_to.index, y=roll_to.values,
        line=dict(color=C["net"], width=1.2), name="21d MA"))
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=200, showlegend=True,
        title=dict(text=f"Daily Turnover — avg {turnover.mean():.3f}",
                   font=dict(size=10,color="#64748b"),x=0),
        legend=dict(font=dict(size=9), bgcolor="rgba(0,0,0,0)", orientation="h"),
        xaxis=dict(gridcolor="#1f2530"), yaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_lev:
    gross_lev = positions.abs().sum(axis=1).dropna()
    fig = go.Figure(go.Scatter(
        x=gross_lev.index, y=gross_lev.values,
        fill="tozeroy", fillcolor="rgba(245,158,11,0.07)",
        line=dict(color=C["amber"], width=1),
        name="Gross leverage",
    ))
    fig.add_hline(y=max_leverage, line=dict(color=C["red"], width=0.8, dash="dot"),
                  annotation_text=f"Cap {max_leverage:.1f}x", annotation_font_size=8)
    fig.update_layout(**{k: v for k, v in PLOTLY_THEME.items() if k not in ['xaxis', 'yaxis']}, height=200,
        title=dict(text=f"Gross Leverage — avg {gross_lev.mean():.2f}x",
                   font=dict(size=10,color="#64748b"),x=0),
        yaxis=dict(ticksuffix="x", gridcolor="#1f2530"),
        xaxis=dict(gridcolor="#1f2530"),
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
#  TEARSHEET DOWNLOAD
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("### Export")

col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 2])

with col_dl1:
    if st.button("📄 Generate PDF Tearsheet"):
        with st.spinner("Generating tearsheet…"):
            try:
                from tearsheet import generate_tearsheet
                import tempfile, os
                with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                    tmp_path = f.name
                generate_tearsheet(
                    backtest_result=result,
                    signals_dict=signals_dict,
                    net_returns=net_rets,
                    benchmark_returns=bench_rets,
                    strategy_name="Kalman TSMOM",
                    output_path=tmp_path,
                    config=sidebar_config,
                )
                with open(tmp_path, "rb") as f:
                    pdf_bytes = f.read()
                os.unlink(tmp_path)
                st.session_state["pdf_bytes"] = pdf_bytes
                st.success("Tearsheet ready!")
            except Exception as e:
                st.error(f"Tearsheet error: {e}")

with col_dl2:
    if "pdf_bytes" in st.session_state:
        st.download_button(
            label="⬇ Download PDF",
            data=st.session_state["pdf_bytes"],
            file_name="kalman_tsmom_tearsheet.pdf",
            mime="application/pdf",
        )

with col_dl3:
    # Export returns as CSV
    csv_buf = io.StringIO()
    export_df = pd.DataFrame({
        "net_returns":   net_rets,
        "gross_returns": data["gross_returns"],
        "equity_net":    equity_net,
    })
    export_df.to_csv(csv_buf)
    st.download_button(
        label="⬇ Download Returns CSV",
        data=csv_buf.getvalue(),
        file_name="kalman_tsmom_returns.csv",
        mime="text/csv",
    )

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;font-family:IBM Plex Mono;font-size:10px;color:#334155;padding:8px'>"
    "KALMAN TSMOM · Adaptive Time-Series Momentum · "
    f"Backtest: {sidebar_config['start_date']} → {sidebar_config['end_date']} · "
    "All signals bias-free (shift(1) applied) · "
    "Admiralty Harbour Capital Research"
    "</div>",
    unsafe_allow_html=True,
)