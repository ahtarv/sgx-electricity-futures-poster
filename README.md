# Regime-Dependent Fuel Pass-Through and Forward Risk Premiums in SGX Electricity Futures

Atharv Kamlesh Patil  
Department of Information Technology, D.J. Sanghvi College of Engineering (DJSCE), Mumbai  
atharvkpatil@gmail.com

Submitted to: Track 2 - Statistics (Applied Statistics and Analytics / Predictive Analytics in Business)

---

## Overview

This project investigates the statistical relationship between upstream natural gas benchmarks, half-hourly USEP spot electricity prices, and SGX quarterly base-load electricity futures across 1,673 trading days from January 2018 to September 2024.

Three sequential hypotheses are tested:

1. Whether upstream gas benchmarks correlate with SGX electricity futures at or above rho = 0.60
2. Whether SGX futures embed a statistically significant forward risk premium over realized spot prices
3. Whether regime-conditioned trading rules survive strict out-of-sample evaluation after transaction costs

---

## Repository Structure

```
QuantFusion2027/
│
├── data/
│   ├── emc_usep_halfhourly.csv        Half-hourly USEP spot prices (SGD/MWh), EMC
│   ├── sgx_electricity_futures.csv    Daily SGX EF front-quarter settlements (SGD/MWh)
│   └── macro_benchmarks.csv           Daily gas and oil benchmarks (Henry Hub, Brent, IMF EU/LNG, TTF)
│
├── scripts/
│   ├── ingest_data.py                 Merges and cleans all three raw data sources
│   └── run_analysis.py                Runs H1, H2, H3 analysis and generates all outputs
│
├── outputs/
│   ├── analysis_daily_panel.csv       Final merged daily panel used in all analysis
│   ├── metrics_summary.json           All computed statistics for H1, H2, H3
│   ├── fig1_timeseries_gas_futures_spikes.png
│   ├── fig2_rolling_corr_60d.png
│   ├── fig3_regime_risk_premium_boxplots.png
│   └── fig4_oos_cum_pnl_costs.png
│
├── main.tex                           Abstract submitted to the conference (LaTeX)
└── README.md
```

---

## Data Sources

| Series | Source | Frequency | Coverage |
|---|---|---|---|
| USEP spot (SGD/MWh) | Energy Market Company (EMC), Singapore | Half-hourly (48 periods/day) | 2018-01-30 to 2024-09-30 |
| SGX EF front-quarter futures (SGD/MWh) | Singapore Exchange (SGX) | Daily settlement | 2018-01-30 to 2024-09-30 |
| Henry Hub natural gas (USD/MMBtu) | FRED / EIA | Daily | 2018-01-30 to 2024-09-30 |
| Brent crude (USD/bbl) | FRED / EIA | Daily | 2018-01-30 to 2024-09-30 |
| IMF EU/LNG gas index (USD/MMBtu) | IMF Primary Commodity Prices | Monthly, forward-filled | 2018-01-30 to 2024-09-30 |
| TTF gas futures (EUR/MWh) | Investing.com | Daily | 2018-01-30 to 2024-09-30 |
| USD/SGD FX rate | FRED | Daily | 2018-01-30 to 2024-09-30 |

---

## Methodology

### Sample Split

- Total: 1,673 trading days
- In-sample: 1,173 days (January 2018 to September 2022)
- Out-of-sample: 500 days (October 2022 to September 2024)
- Completed delivery quarters for RP estimation: 27

### H1 - Fuel Pass-Through

Pearson correlations computed at both price levels and log returns. Rolling 60-day correlations track time-variation. Benchmark threshold: rho >= 0.60.

### H2 - Forward Risk Premium

Ex-post RP defined as futures settlement minus realized mean spot over the delivery quarter. OLS regression of RP on gas levels, Brent, spot volatility, and time-to-maturity. Standard errors estimated with Newey-West HAC (lags 10 and 50) and quarter-clustered.

### H3 - Regime Partitioning and OOS Backtest

Depth-2 regression tree fit on in-sample data using daily gas return volatility (sigma_g_hh) and intraday spot volatility (sigma_s) as splitting variables. OOS walk-forward backtest: take short position when regime predicts positive RP, flat otherwise. Net returns computed at 0, 10, 15, and 25 bps per-trade transaction costs.

---

## Key Results

### H1 - Correlations (price levels, N = 1,673)

| Benchmark | rho (level) | R2 | rho (return) | Roll-60 pct >= 0.60 |
|---|---|---|---|---|
| IMF EU/LNG Gas (USD/MMBtu) | 0.809 | 0.654 | -0.013 | 31.8% |
| Brent Crude (SGD/bbl) | 0.740 | 0.548 | 0.131 | 45.3% |
| Brent Crude (USD/bbl) | 0.732 | 0.537 | 0.133 | 45.3% |
| TTF Gas Futures (EUR/MWh) | 0.782 | 0.611 | 0.062 | 26.0% |
| Henry Hub (USD/MMBtu) | 0.593 | 0.352 | -0.005 | 16.8% |

IMF EU/LNG and Brent exceed the rho = 0.60 threshold. Henry Hub falls just below at 0.593. Return-level correlations collapse to near zero for all gas benchmarks, confirming pass-through is a structural long-run cost relationship, not a short-horizon price discovery mechanism.

### H2 - Forward Risk Premium (27 quarters)

| Statistic | Value |
|---|---|
| Mean RP | -3.16 SGD/MWh |
| Median RP | +7.95 SGD/MWh |
| Std RP | 81.35 SGD/MWh |
| Newey-West t (lag 50) | -0.25 |
| Newey-West p (lag 50) | 0.80 |
| Quarter-clustered t | -0.21 |
| Quarter-clustered p | 0.83 |
| Regression R2 | 0.045 |

The mean RP is not statistically distinguishable from zero. Brent crude is the only marginally significant regressor (NW-50 t = 1.75, p = 0.080). SGX futures are not systematically overpriced on average.

### H3 - Regime Tree

The depth-2 tree splits on gas return volatility (sigma_g_hh) and intraday spot volatility (sigma_s):

```
sigma_g_hh <= 0.47
    sigma_g_hh <= 0.39  ->  Regime 1: Calm          (314 days, mean RP = -35.1 SGD/MWh)
    sigma_g_hh >  0.39  ->  Regime 2: Mid-Gas-Vol   ( 79 days, mean RP = -108.1 SGD/MWh)
sigma_g_hh >  0.47
    sigma_s <= 52.92    ->  Regime 3: Fuel-Stress    (694 days, mean RP =  -0.7 SGD/MWh)
    sigma_s >  52.92    ->  Regime 4: Grid-Spike     (586 days, mean RP = +25.2 SGD/MWh)
```

Grid-Spike is the only regime with a positive mean RP. It is defined by high gas volatility and large intraday spot swings (sigma_s > 52.92 SGD/MWh, corresponding to the in-sample Q95 USEP threshold of 392.15 SGD/MWh).

### H3 - OOS Backtest (500 days, October 2022 to September 2024)

Daily rebalancing rule (short when regime predicts positive RP):

| Transaction Cost | Cumulative Return | Sharpe | Max Drawdown |
|---|---|---|---|
| 0 bps | 27.5% | 0.93 | -19.7% |
| 10 bps | 17.2% | 0.61 | -25.1% |
| 15 bps | 12.4% | 0.45 | -27.9% |
| 25 bps | 3.3% | 0.12 | -33.1% |

Weekly rebalancing rule (lower turnover):

| Transaction Cost | Cumulative Return | Sharpe | Max Drawdown |
|---|---|---|---|
| 0 bps | 22.8% | 0.84 | -19.7% |
| 10 bps | 18.4% | 0.69 | -19.7% |
| 15 bps | 16.3% | 0.62 | -19.7% |
| 25 bps | 12.2% | 0.47 | -21.5% |

Always-short benchmark at 25 bps: cumulative return 81.1%, Sharpe 1.62. The benchmark's higher return reflects a persistent post-crisis mean-reversion trend in SGX futures that the regime rule partially exits. The regime model's value is in drawdown control and interpretability, not raw return maximization.

---

## Figures

### Fig 1 - SGX Futures, USEP Spot, and Fuel Benchmarks (2018-2024)

![Fig 1](outputs/fig1_timeseries_gas_futures_spikes.png)

Full-sample time series of SGX front-quarter futures and daily mean USEP spot on the left axis, with Brent crude (USD/bbl) and Henry Hub x10 (USD/MMBtu x10) on the right axis. Red dots mark grid-spike days where 4 or more half-hourly periods exceed the in-sample Q95 USEP threshold. The 2021-2022 energy crisis period is visible as a sharp co-movement across all series.

### Fig 2 - Rolling 60-Day Correlation vs. 0.60 Benchmark

![Fig 2](outputs/fig2_rolling_corr_60d.png)

Rolling 60-day Pearson correlation between IMF EU/LNG gas (rho = 0.809 full-sample) and Brent SGD (rho = 0.740 full-sample) against SGX futures. The red dashed line marks the H1 threshold at rho = 0.60. Both series cross the threshold repeatedly in both directions, demonstrating that the strong full-sample correlation is driven by shared trend periods and weakens substantially during market stress.

### Fig 3 - Regime Risk Premium Boxplots (In-Sample vs. Out-of-Sample)

![Fig 3](outputs/fig3_regime_risk_premium_boxplots.png)

Distribution of ex-post RP across the four regimes, split by in-sample (blue) and out-of-sample (orange). Grid-Spike (R4) has a large positive in-sample median RP that disappears out-of-sample, shifting to slightly negative. Fuel-Stress (R3) is stable near zero in both periods. Calm (R1) and Mid-Gas-Vol (R2) have only 2 and 6 OOS days respectively, so their OOS boxes are near-flat.

### Fig 4 - OOS Cumulative PnL Across Transaction Cost Levels

![Fig 4](outputs/fig4_oos_cum_pnl_costs.png)

Walk-forward cumulative returns for the daily regime-conditioned short rule at 0, 10, 15, and 25 bps, plus the always-short benchmark at 25 bps (dotted). The regime rule earns most of its return in the first six months (October 2022 to March 2023) during post-crisis mean reversion, then flattens. At 25 bps the daily rule ends at 3.3%. The always-short benchmark ends at 81.1% due to a persistent downward trend in futures prices that the regime rule partially avoids by going flat on low-premium days.

---

## How to Run

Install dependencies:

```
pip install pandas numpy scipy statsmodels scikit-learn matplotlib
```

Ingest and clean data:

```
python scripts/ingest_data.py
```

Run full analysis and regenerate all outputs:

```
python scripts/run_analysis.py
```

All outputs are written to the `outputs/` directory.

---

## Notes

- The zero-volume share for the SGX front-quarter contract is 59.5%, reflecting thin liquidity. The 25 bps transaction cost assumption is a lower bound for realistic execution.
- Level correlations between trending financial series can be spurious. The near-zero return correlations for gas benchmarks confirm that the level relationship is structural (long-run cost pass-through) rather than a short-horizon trading signal.
- The in-sample Grid-Spike RP of +57.7 SGD/MWh did not persist OOS (OOS mean = -4.6 SGD/MWh), which explains the sharp Sharpe decay at higher transaction costs for the daily rule.
