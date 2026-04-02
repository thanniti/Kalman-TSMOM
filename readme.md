# Kalman Filter Time-Series Momentum (TSMOM) Strategy

A professional-grade quantitative backtesting framework implementing adaptive
Time-Series Momentum using an online Kalman Filter for lookback optimisation.

---

## Strategy Overview

**Core Idea:**  
Time-Series Momentum (TSMOM) — go long assets with positive trend, short those 
with negative trend. Unlike cross-sectional momentum, each asset's signal is 
independent (its own past performance predicts its own future performance).

**Innovation:**  
Instead of a fixed lookback window (12-1 months as in Moskowitz et al. 2012),
we use an **online Kalman Filter** to adaptively estimate the latent trend μ_t.
The Kalman Gain K_t automatically adjusts the effective lookback:
- High K → fast adaptation (short lookback) in trending regimes
- Low  K → slow adaptation (long lookback) in mean-reverting / noisy regimes

---

## Model

**State equation:**    μ_t = μ_{t-1} + w_t     (w_t ~ N(0, Q))  
**Observation eq:**    r_t = μ_t    + v_t     (v_t ~ N(0, R))  

**Position sizing:**   pos_i_t = (σ_target / σ_i_t) × tanh(s_i_t)  

Where s_i_t = μ_i_t / σ_i_t is the vol-normalised signal.

---

## Look-Ahead Bias Prevention (Full Audit)

| Step | Data Used | Enforcement |
|------|-----------|-------------|
| Kalman filter | Returns[0..t-1] | Online update, `shift(1)` applied |
| Vol estimate  | Returns[0..t-1] | Rolling window, `shift(1)` applied |
| Position t    | Signal[t], Vol[t] | Both already use only t-1 data |
| PnL at t      | pos[t-1] × r[t]   | Extra `shift(1)` in engine.py |
| Costs at t    | Δpos[t]           | Applied after PnL, same period |

No future information enters at any step.

---

## Universe

15 liquid ETFs across 4 asset classes:

| Class | Tickers |
|-------|---------|
| Equity | SPY, QQQ, IWM, EFA, EEM |
| Fixed Income | TLT, IEF, HYG |
| Commodities | GLD, SLV, USO, DBA |
| FX | FXE, FXY, FXB |

---

## Project Structure

```
tsmom_project/
├── data/
│   ├── universe.py      # Asset universe & config
│   └── fetch.py         # Data download, alignment, validation
├── signals/
│   ├── kalman.py        # Online Kalman Filter implementation
│   └── momentum.py      # Signal construction & vol scaling
├── backtest/
│   ├── engine.py        # Bias-free backtest loop + walk-forward
│   └── costs.py         # Transaction cost model
├── risk/
│   ├── metrics.py       # Full performance & risk analytics
│   └── montecarlo.py    # Block-bootstrap Monte Carlo simulation
├── report/
│   └── tearsheet.py     # Automated 5-page PDF tearsheet
├── main.py              # Entry point
└── requirements.txt
```

---

## Installation & Usage

```bash
pip install -r requirements.txt
python main.py
```

Output: `output/kalman_tsmom_tearsheet.pdf`

---

## Tearsheet Contents

1. **Equity Curve** — gross vs net, vs SPY benchmark, drawdown, daily returns
2. **Performance Table** — Sharpe, Sortino, Calmar, VaR 95/99, CVaR, hit rate
3. **Monthly Heatmap** — year × month returns matrix + rolling 252-day Sharpe
4. **Kalman Analysis** — Kalman gain K_t and effective lookback over time
5. **Monte Carlo** — 1,000-path block-bootstrap fan chart + risk probability table

---

## Key References

- Moskowitz, T., Ooi, Y.H., Pedersen, L.H. (2012). *Time Series Momentum.* JFE.
- Harvey, A.C. (1990). *Forecasting, Structural Time Series Models and the Kalman Filter.* Cambridge.
- Welch, G., Bishop, G. (2006). *An Introduction to the Kalman Filter.*