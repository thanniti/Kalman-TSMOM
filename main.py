"""
main.py
-------
Entry point for the Kalman-TSMOM backtest pipeline.

Run: python main.py

Pipeline:
    1. Load and align multi-asset price/return data
    2. Build Kalman-filtered TSMOM signals (bias-free)
    3. Run backtest engine with transaction costs
    4. Compute risk & performance metrics
    5. Generate professional PDF tearsheet
"""

import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from universe import CONFIG
from fetch    import load_data
from momentum import build_signals
from engine  import run_backtest
from metrics     import performance_summary, drawdown_table
from tearsheet import generate_tearsheet


def main():
    print("=" * 60)
    print("  KALMAN TIME-SERIES MOMENTUM — BACKTEST ENGINE")
    print("=" * 60)

    # ── 1. Load Data ─────────────────────────────────────────────────
    print("\n[1/5] Loading market data...")
    prices, returns = load_data(CONFIG)
    print(f"      Universe: {list(returns.columns)}")
    print(f"      Period  : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"      Shape   : {returns.shape}")

    # ── 2. Build Signals ─────────────────────────────────────────────
    print("\n[2/5] Building Kalman-filtered TSMOM signals...")
    signals_dict = build_signals(
        returns=returns,
        prices=prices,                   # needed for 200-day trend filter
        config=CONFIG,
        estimate_params=False,
    )
    positions = signals_dict["positions"]
    print(f"      Signal start: {positions.dropna(how='all').index[0].date()}")
    avg_leverage = positions.abs().sum(axis=1).dropna().mean()
    print(f"      Average gross leverage: {avg_leverage:.2f}x")

    # ── 3. Run Backtest ──────────────────────────────────────────────
    print("\n[3/5] Running backtest engine...")
    benchmark_returns = returns.get("SPY")    # use SPY as benchmark if available

    result = run_backtest(
        returns=returns,
        positions=positions,
        config=CONFIG,
        benchmark_returns=benchmark_returns,
    )

    net_returns   = result["daily_net_returns"]
    gross_returns = result["daily_gross_returns"]

    print(f"      Backtest period: {net_returns.index[0].date()} → "
          f"{net_returns.index[-1].date()}")
    print(f"      Total observations: {len(net_returns)}")
    print(f"      Avg daily turnover: {result['daily_turnover'].mean():.3f}")

    # ── 4. Risk & Performance Metrics ───────────────────────────────
    print("\n[4/5] Computing risk & performance metrics...")

    summary = performance_summary(
        returns=net_returns,
        benchmark_returns=benchmark_returns,
        ann_factor=CONFIG["annualisation"],
        var_levels=CONFIG["var_confidence"],
        label="Kalman TSMOM",
    )

    print("\n" + "─" * 50)
    print(summary.to_string())
    print("─" * 50)

    dd_tbl = drawdown_table(net_returns, top_n=5)
    if not dd_tbl.empty:
        print("\nTop 5 Drawdown Periods:")
        print(dd_tbl.to_string(index=False))

    # ── 5. Generate Tearsheet ────────────────────────────────────────
    print("\n[5/5] Generating PDF tearsheet...")
    output_path = generate_tearsheet(
        backtest_result=result,
        signals_dict=signals_dict,
        net_returns=net_returns,
        benchmark_returns=benchmark_returns,
        strategy_name="Kalman TSMOM",
        output_path="output/kalman_tsmom_tearsheet.pdf",
        config=CONFIG,
    )

    print("\n" + "=" * 60)
    print("  BACKTEST COMPLETE")
    print(f"  Tearsheet: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()