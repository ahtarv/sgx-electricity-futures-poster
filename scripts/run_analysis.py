"""QuantFusion 2027 (Track 2: Statistics) - Full H1, H2, H3 Pipeline & Poster Figures."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.tree import DecisionTreeRegressor, export_text

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def quarter_end_date(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(1)


def quarter_start_date(year: int, month: int) -> pd.Timestamp:
    # SGX EF quarter codes: com_mm in {3, 6, 9, 12} -> Q1, Q2, Q3, Q4
    start_month = month - 2
    return pd.Timestamp(year=year, month=start_month, day=1)


def prepare_daily_spot(emc_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    emc = pd.read_csv(emc_path, parse_dates=["date"], low_memory=False)
    emc["year"] = emc["date"].dt.year
    emc["quarter"] = emc["date"].dt.quarter
    emc["delivery_quarter"] = emc["year"].astype(str) + "Q" + emc["quarter"].astype(str)

    daily = (
        emc.groupby("date", as_index=False)
        .agg(
            s_bar=("usep_sgd_mwh", "mean"),
            sigma_s=("usep_sgd_mwh", "std"),
            demand_mean=("demand_mw", "mean"),
            n_periods=("usep_sgd_mwh", "count"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    q_realized = (
        daily.assign(delivery_quarter=daily["date"].dt.year.astype(str) + "Q" + daily["date"].dt.quarter.astype(str))
        .groupby("delivery_quarter", as_index=False)
        .agg(s_bar_q_realized=("s_bar", "mean"), q_days=("s_bar", "count"))
    )
    return emc, daily.merge(
        q_realized,
        left_on=daily["date"].dt.year.astype(str) + "Q" + daily["date"].dt.quarter.astype(str),
        right_on="delivery_quarter",
        how="left",
    ).drop(columns=["delivery_quarter"])


def prepare_front_quarter_futures(sgx_path: Path) -> pd.DataFrame:
    sgx = pd.read_csv(sgx_path, parse_dates=["date"])
    ef = sgx[(sgx["com"] == "EF") & (sgx["com_mm"].isin([3, 6, 9, 12])) & (sgx["settle"] > 0)].copy()
    ef["q_num"] = (ef["com_mm"] // 3).astype(int)
    ef["delivery_quarter"] = ef["com_yy"].astype(int).astype(str) + "Q" + ef["q_num"].astype(str)
    ef["delivery_start"] = [
        quarter_start_date(int(y), int(m)) for y, m in zip(ef["com_yy"], ef["com_mm"])
    ]
    ef["delivery_end"] = [
        quarter_end_date(int(y), int(m)) for y, m in zip(ef["com_yy"], ef["com_mm"])
    ]

    # Compute contract-level log return BEFORE stitching to prevent roll jump artifacts
    ef = ef.sort_values(["series", "date"]).reset_index(drop=True)
    ef["r_f_contract"] = ef.groupby("series")["settle"].transform(lambda s: np.log(s / s.shift(1)))

    # Select Q+1 (front unstarted quarter: delivery_start > date) so S_bar_{T,realized} is strictly future
    pre_deliv = ef[ef["delivery_start"] > ef["date"]].copy()
    pre_deliv["tau_mat"] = (pre_deliv["delivery_start"] - pre_deliv["date"]).dt.days
    front = (
        pre_deliv.sort_values(["date", "delivery_start"])
        .groupby("date", as_index=False)
        .first()
        .sort_values("date")
        .reset_index(drop=True)
    )
    front["is_roll_day"] = front["series"] != front["series"].shift(1)
    front.loc[front.index[0], "is_roll_day"] = False

    # Also compute overall liquidity stats across all EF contracts on each day
    ef_liq = (
        ef.groupby("date", as_index=False)
        .agg(ef_total_vol=("volume", "sum"), ef_total_oi=("open_interest", "sum"))
    )
    front = front.merge(ef_liq, on="date", how="left")
    return front


def prepare_macro(macro_path: Path, trading_dates: pd.Series) -> pd.DataFrame:
    macro = pd.read_csv(macro_path, parse_dates=["date"]).sort_values("date")
    cal = pd.DataFrame({"date": pd.to_datetime(sorted(trading_dates.unique()))})
    full = pd.merge(cal, macro, on="date", how="outer").sort_values("date").ffill()
    full = full[full["date"].isin(cal["date"])].sort_values("date").reset_index(drop=True)

    # Prefer FRED spot series; fallback to Yahoo if missing
    if "DHHNGSP" in full.columns and full["DHHNGSP"].notna().sum() > 200:
        full["gas_hh_usd"] = full["DHHNGSP"]
    elif "YF_NG_USD" in full.columns:
        full["gas_hh_usd"] = full["YF_NG_USD"]

    if "DCOILBRENTEU" in full.columns and full["DCOILBRENTEU"].notna().sum() > 200:
        full["brent_usd"] = full["DCOILBRENTEU"]
    elif "YF_BRENT_USD" in full.columns:
        full["brent_usd"] = full["YF_BRENT_USD"]

    if "DEXSIUS" in full.columns and full["DEXSIUS"].notna().sum() > 200:
        full["usd_sgd"] = full["DEXSIUS"]
    elif "YF_USDSGD" in full.columns:
        full["usd_sgd"] = full["YF_USDSGD"]

    if "YF_TTF_EUR_MWH" in full.columns:
        full["ttf_eur"] = full["YF_TTF_EUR_MWH"]
    if "PNGASEUUSDM" in full.columns:
        full["eu_gas_imf_usd"] = full["PNGASEUUSDM"]

    full["gas_hh_sgd"] = full["gas_hh_usd"] * full["usd_sgd"]
    full["brent_sgd"] = full["brent_usd"] * full["usd_sgd"]
    return full


def max_drawdown(returns: pd.Series) -> float:
    cum = np.exp(returns.cumsum())
    peak = cum.cummax()
    dd = (cum / peak) - 1.0
    return float(dd.min())


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    std = returns.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float((returns.mean() / std) * np.sqrt(periods_per_year))


def run_pipeline() -> dict:
    emc, spot_daily = prepare_daily_spot(DATA_DIR / "emc_usep_halfhourly.csv")
    front = prepare_front_quarter_futures(DATA_DIR / "sgx_electricity_futures.csv")

    # Quarter realized spot average
    q_realized = (
        spot_daily.assign(
            delivery_quarter=spot_daily["date"].dt.year.astype(str)
            + "Q"
            + spot_daily["date"].dt.quarter.astype(str)
        )
        .groupby("delivery_quarter", as_index=False)
        .agg(s_bar_q_realized=("s_bar", "mean"), q_days=("s_bar", "count"))
    )

    macro = prepare_macro(DATA_DIR / "macro_benchmarks.csv", front["date"])
    df = (
        front.merge(spot_daily[["date", "s_bar", "sigma_s", "demand_mean"]], on="date", how="inner")
        .merge(macro, on="date", how="inner")
        .merge(q_realized, on="delivery_quarter", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Keep only rows whose delivery quarter is completed in our spot dataset (q_days >= 80)
    df = df[df["q_days"] >= 80].copy().reset_index(drop=True)

    # Choose primary gas/fuel proxy & compute returns / rolling vols
    df["r_f"] = df["r_f_contract"].fillna(0.0)
    for col, ret_col in [
        ("gas_hh_usd", "r_hh_usd"),
        ("gas_hh_sgd", "r_hh_sgd"),
        ("brent_usd", "r_brent_usd"),
        ("brent_sgd", "r_brent_sgd"),
        ("ttf_eur", "r_ttf"),
        ("eu_gas_imf_usd", "r_eu_imf"),
    ]:
        if col in df.columns:
            df[ret_col] = np.log(df[col] / df[col].shift(1))

    df["sigma_g_hh"] = df["r_hh_usd"].rolling(20).std() * np.sqrt(252)
    df["sigma_g_brent"] = df["r_brent_usd"].rolling(20).std() * np.sqrt(252)
    if "r_ttf" in df.columns and df["r_ttf"].notna().sum() > 100:
        df["sigma_g_ttf"] = df["r_ttf"].rolling(20).std() * np.sqrt(252)

    df["rp"] = df["settle"] - df["s_bar_q_realized"]

    # Strict chronological split on delivery_quarter boundary (~70/30)
    quarters_ordered = df["delivery_quarter"].drop_duplicates().tolist()
    cum_counts = df.groupby("delivery_quarter")["date"].count().reindex(quarters_ordered).cumsum()
    target_n = int(0.70 * len(df))
    split_q_idx = int(np.searchsorted(cum_counts.values, target_n))
    split_q_idx = max(1, min(split_q_idx, len(quarters_ordered) - 2))
    train_quarters = set(quarters_ordered[: split_q_idx + 1])

    df["is_train"] = df["delivery_quarter"].isin(train_quarters)
    train_end_date = df.loc[df["is_train"], "date"].max()

    # In-sample 95th percentile threshold for half-hourly USEP spikes (no lookahead!)
    q95_train = float(emc.loc[emc["date"] <= train_end_date, "usep_sgd_mwh"].quantile(0.95))
    spike_daily = (
        emc.assign(is_spike=(emc["usep_sgd_mwh"] > q95_train).astype(int))
        .groupby("date", as_index=False)["is_spike"]
        .sum()
        .rename(columns={"is_spike": "spike_t"})
    )
    df = df.merge(spike_daily, on="date", how="left")
    df["spike_t"] = df["spike_t"].fillna(0).astype(int)

    # Drop initial rolling NaNs
    df_model = df.dropna(subset=["sigma_g_hh", "sigma_s", "rp", "gas_hh_usd", "brent_usd"]).copy().reset_index(drop=True)

    # ------------------------------------------------------------------
    # H1: Baseline Fuel Pass-Through (Levels, Returns, Lags, Rolling 60d)
    # ------------------------------------------------------------------
    h1_results = {}
    fuel_candidates = [
        ("gas_hh_usd", "r_hh_usd", "Henry Hub (USD/MMBtu)"),
        ("gas_hh_sgd", "r_hh_sgd", "Henry Hub (SGD/MMBtu)"),
        ("brent_usd", "r_brent_usd", "Brent Crude (USD/bbl)"),
        ("brent_sgd", "r_brent_sgd", "Brent Crude (SGD/bbl)"),
        ("eu_gas_imf_usd", "r_eu_imf", "IMF EU/LNG Gas (USD/MMBtu)"),
        ("ttf_eur", "r_ttf", "TTF Gas Futures (EUR/MWh)"),
    ]
    for lvl_col, ret_col, label in fuel_candidates:
        if lvl_col not in df_model.columns or df_model[lvl_col].notna().sum() < 100:
            continue
        sub = df_model.dropna(subset=[lvl_col, "settle"])
        rho_lvl, p_lvl = stats.pearsonr(sub[lvl_col], sub["settle"])
        sub_r = df_model.dropna(subset=[ret_col, "r_f"])
        rho_ret, p_ret = stats.pearsonr(sub_r[ret_col], sub_r["r_f"])
        lags = {}
        for d in [0, 1, 2, 5]:
            s_lag = sub_r[ret_col].shift(d)
            valid = s_lag.notna() & sub_r["r_f"].notna()
            r_d, _ = stats.pearsonr(s_lag[valid], sub_r.loc[valid, "r_f"])
            lags[f"lag_{d}"] = float(r_d)
        roll60 = sub[lvl_col].rolling(60).corr(sub["settle"]).dropna()
        h1_results[lvl_col] = {
            "label": label,
            "n": int(len(sub)),
            "rho_level": float(rho_lvl),
            "r2_level": float(rho_lvl ** 2),
            "p_level": float(p_lvl),
            "rho_return": float(rho_ret),
            "p_return": float(p_ret),
            "return_lags": lags,
            "roll60_mean": float(roll60.mean()),
            "roll60_median": float(roll60.median()),
            "roll60_pct_ge_060": float((roll60 >= 0.60).mean() * 100.0),
        }

    # ------------------------------------------------------------------
    # H2: Forward Risk Premium + Newey-West HAC (lag 50) & Quarter-Clustered
    # ------------------------------------------------------------------
    rp_series = df_model["rp"]
    const_only = sm.OLS(rp_series, np.ones((len(rp_series), 1)))
    res_mean_nw = const_only.fit(cov_type="HAC", cov_kwds={"maxlags": 50})
    res_mean_cl = const_only.fit(cov_type="cluster", cov_kwds={"groups": df_model["delivery_quarter"]})

    X_h2 = sm.add_constant(df_model[["gas_hh_usd", "brent_usd", "sigma_s", "tau_mat"]])
    ols_h2 = sm.OLS(rp_series, X_h2)
    fit_nw50 = ols_h2.fit(cov_type="HAC", cov_kwds={"maxlags": 50})
    fit_nw10 = ols_h2.fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    fit_cl = ols_h2.fit(cov_type="cluster", cov_kwds={"groups": df_model["delivery_quarter"]})

    h2_results = {
        "mean_rp_sgd_mwh": float(rp_series.mean()),
        "median_rp_sgd_mwh": float(rp_series.median()),
        "std_rp_sgd_mwh": float(rp_series.std(ddof=1)),
        "mean_t_nw50": float(res_mean_nw.tvalues.iloc[0]),
        "mean_p_nw50": float(res_mean_nw.pvalues.iloc[0]),
        "mean_t_cluster_q": float(res_mean_cl.tvalues.iloc[0]),
        "mean_p_cluster_q": float(res_mean_cl.pvalues.iloc[0]),
        "r2": float(fit_nw50.rsquared),
        "params": {k: float(v) for k, v in fit_nw50.params.items()},
        "t_nw10": {k: float(v) for k, v in fit_nw10.tvalues.items()},
        "t_nw50": {k: float(v) for k, v in fit_nw50.tvalues.items()},
        "p_nw50": {k: float(v) for k, v in fit_nw50.pvalues.items()},
        "t_cluster_q": {k: float(v) for k, v in fit_cl.tvalues.items()},
        "p_cluster_q": {k: float(v) for k, v in fit_cl.pvalues.items()},
    }

    # ------------------------------------------------------------------
    # H3: Interpretable Regime Tree (IS Only) + Walk-Forward OOS Survival
    # ------------------------------------------------------------------
    features = ["sigma_g_hh", "sigma_s", "spike_t"]
    train_df = df_model[df_model["is_train"]].copy()
    test_df = df_model[~df_model["is_train"]].copy()

    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=30, random_state=42)
    tree.fit(train_df[features], train_df["rp"])

    df_model["leaf_id"] = tree.apply(df_model[features])
    leaf_means = train_df.assign(leaf_id=tree.apply(train_df[features])).groupby("leaf_id")["rp"].mean().to_dict()
    df_model["rp_hat"] = df_model["leaf_id"].map(leaf_means)

    # Human-readable regime naming matched directly to the tree feature profile
    leaf_stats_is = (
        df_model[df_model["is_train"]]
        .groupby("leaf_id")
        .agg(
            n=("rp", "count"),
            mean_rp=("rp", "mean"),
            mean_sig_g=("sigma_g_hh", "mean"),
            mean_sig_s=("sigma_s", "mean"),
            mean_spike=("spike_t", "mean"),
        )
    )
    regime_names = {}
    # Assign names deterministically from (mean_sig_g, mean_sig_s) profile
    ordered_leaves = leaf_stats_is.sort_values(["mean_sig_g", "mean_sig_s"]).index.tolist()
    if len(ordered_leaves) == 4:
        # Lowest sig_g -> Calm; next sig_g -> Mid Gas-Vol; high sig_g + low sig_s -> Fuel-Stress; high sig_g + high sig_s -> Grid-Spike
        by_sig_s = leaf_stats_is.loc[ordered_leaves[2:]].sort_values("mean_sig_s").index.tolist()
        regime_names[ordered_leaves[0]] = "Regime 1: Calm"
        regime_names[ordered_leaves[1]] = "Regime 2: Mid-Gas-Vol"
        regime_names[by_sig_s[0]] = "Regime 3: Fuel-Stress"
        regime_names[by_sig_s[1]] = "Regime 4: Grid-Spike"
    else:
        for idx_l, lid in enumerate(ordered_leaves):
            regime_names[lid] = f"Regime {idx_l + 1}"
    df_model["regime"] = df_model["leaf_id"].map(regime_names)

    regime_breakdown = []
    for split_name, sub_df in [("Full", df_model), ("In-Sample", df_model[df_model["is_train"]]), ("Out-of-Sample", df_model[~df_model["is_train"]])]:
        for reg, g in sub_df.groupby("regime"):
            rho_gf = float(stats.pearsonr(g["gas_hh_usd"], g["settle"])[0]) if len(g) >= 5 and g["gas_hh_usd"].std() > 0 and g["settle"].std() > 0 else np.nan
            rho_bf = float(stats.pearsonr(g["brent_usd"], g["settle"])[0]) if len(g) >= 5 and g["brent_usd"].std() > 0 and g["settle"].std() > 0 else np.nan
            regime_breakdown.append({
                "split": split_name,
                "regime": reg,
                "days": int(len(g)),
                "rho_hh_f": rho_gf,
                "rho_brent_f": rho_bf,
                "mean_rp": float(g["rp"].mean()),
                "std_rp": float(g["rp"].std(ddof=1)) if len(g) > 1 else 0.0,
                "mean_sigma_g": float(g["sigma_g_hh"].mean()),
                "mean_sigma_s": float(g["sigma_s"].mean()),
                "mean_spike": float(g["spike_t"].mean()),
            })

    # Walk-forward OOS backtest across buffer_threshold and cost grid
    oos = df_model[~df_model["is_train"]].copy().reset_index(drop=True)
    buffer_val = 0.0
    oos["w_daily"] = np.where(oos["rp_hat"] > buffer_val, -1.0, 0.0)
    oos["w_always_short"] = -1.0

    # Weekly rebalance robustness (update signal only every 5 trading days)
    w_weekly = np.zeros(len(oos))
    curr_w = 0.0
    for i in range(len(oos)):
        if i % 5 == 0:
            curr_w = float(oos.loc[i, "w_daily"])
        w_weekly[i] = curr_w
    oos["w_weekly"] = w_weekly

    backtest_summary = {}
    for strat_name, w_col in [
        ("daily_rp_gt_0", "w_daily"),
        ("weekly_rp_gt_0", "w_weekly"),
        ("always_short_benchmark", "w_always_short"),
    ]:
        w_prev = oos[w_col].shift(1).fillna(0.0)
        turnover = (oos[w_col] - w_prev).abs()
        roll_events = ((oos["is_roll_day"]) & (w_prev.abs() > 0)).astype(float)
        gross_ret = w_prev * oos["r_f"]
        strat_dict = {
            "pct_days_short": float((oos[w_col] < 0).mean() * 100.0),
            "avg_daily_turnover": float(turnover.mean()),
            "n_trades_or_rolls": int((turnover > 0).sum() + roll_events.sum()),
            "gross_cum_return_pct": float((np.exp(gross_ret.sum()) - 1.0) * 100.0),
            "gross_sharpe": sharpe_ratio(gross_ret),
            "gross_max_dd_pct": float(max_drawdown(gross_ret) * 100.0),
            "by_cost_bps": {},
        }
        for bps in [0, 10, 15, 25]:
            c = bps / 10_000.0
            net_ret = gross_ret - c * turnover - (2.0 * c) * roll_events
            oos[f"net_{strat_name}_{bps}bps"] = net_ret
            strat_dict["by_cost_bps"][str(bps)] = {
                "cum_return_pct": float((np.exp(net_ret.sum()) - 1.0) * 100.0),
                "sharpe": sharpe_ratio(net_ret),
                "max_dd_pct": float(max_drawdown(net_ret) * 100.0),
            }
        backtest_summary[strat_name] = strat_dict

    # Liquidity & Data Diagnostics
    zero_vol_front_pct = float((df_model["volume"].fillna(0) == 0).mean() * 100.0)
    zero_vol_all_ef_pct = float((df_model["ef_total_vol"].fillna(0) == 0).mean() * 100.0)
    flat_settle_pct = float((df_model["r_f"] == 0).mean() * 100.0)

    summary = {
        "sample": {
            "start_date": str(df_model["date"].min().date()),
            "end_date": str(df_model["date"].max().date()),
            "total_trading_days": int(len(df_model)),
            "in_sample_days": int(df_model["is_train"].sum()),
            "in_sample_end": str(train_end_date.date()),
            "oos_days": int((~df_model["is_train"]).sum()),
            "oos_start": str(oos["date"].min().date()),
            "n_completed_quarters": int(df_model["delivery_quarter"].nunique()),
            "q95_usep_train_sgd_mwh": q95_train,
            "zero_vol_front_contract_pct": zero_vol_front_pct,
            "zero_vol_all_ef_pct": zero_vol_all_ef_pct,
            "flat_settle_return_pct": flat_settle_pct,
        },
        "h1_correlations": h1_results,
        "h2_risk_premium": h2_results,
        "h3_tree_rules": export_text(tree, feature_names=features),
        "h3_regime_breakdown": regime_breakdown,
        "h3_oos_backtest": backtest_summary,
    }

    with open(OUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    df_model.to_csv(OUT_DIR / "analysis_daily_panel.csv", index=False)

    generate_figures(df_model, oos, tree, features, h1_results)
    return summary


def generate_figures(
    df_model: pd.DataFrame,
    oos: pd.DataFrame,
    tree: DecisionTreeRegressor,
    features: list[str],
    h1_results: dict,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Time series of SGX EF Futures, Gas/Brent, and Spot Spikes
    fig, ax1 = plt.subplots(figsize=(11, 4.8), dpi=160)
    ax1.plot(df_model["date"], df_model["settle"], color="#1f4e79", lw=1.6, label="SGX EF Front-Quarter Settle (SGD/MWh)")
    ax1.plot(df_model["date"], df_model["s_bar"], color="#7f8c8d", lw=0.8, alpha=0.65, label="Daily Mean USEP Spot (SGD/MWh)")
    spike_days = df_model[df_model["spike_t"] >= 4]
    ax1.scatter(spike_days["date"], spike_days["s_bar"], color="#c0392b", s=14, zorder=4, label="Grid-Spike Days (>=4 half-hrs > Q95)")
    ax1.set_ylabel("Electricity Price (SGD/MWh)")
    ax1.set_title("SGX Electricity Futures vs. USEP Spot Spikes & Upstream Fuel Benchmarks")

    ax2 = ax1.twinx()
    ax2.plot(df_model["date"], df_model["brent_usd"], color="#d35400", lw=1.2, ls="--", alpha=0.85, label="Brent Crude (USD/bbl, right)")
    ax2.plot(df_model["date"], df_model["gas_hh_usd"] * 10, color="#27ae60", lw=1.1, ls=":", alpha=0.9, label="Henry Hub \u00d710 (USD/MMBtu \u00d710, right axis)")
    ax2.set_ylabel("Fuel Benchmark (Brent USD/bbl; Henry Hub USD/MMBtu \u00d710)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_timeseries_gas_futures_spikes.png")
    plt.close(fig)

    # Fig 2: Rolling 60-day correlation (IMF EU/LNG & Brent SGD vs SGX Futures)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=160)
    r60_imf = df_model["eu_gas_imf_usd"].rolling(60).corr(df_model["settle"])
    r60_br_sgd = df_model["brent_sgd"].rolling(60).corr(df_model["settle"])
    imf_full = h1_results["eu_gas_imf_usd"]["rho_level"]
    br_sgd_full = h1_results["brent_sgd"]["rho_level"]
    ax.plot(df_model["date"], r60_imf, color="#1f4e79", lw=1.4, label=f"60d Corr(IMF EU/LNG Gas, EF) | Full-sample \u03c1={imf_full:.3f}")
    ax.plot(df_model["date"], r60_br_sgd, color="#d35400", lw=1.5, label=f"60d Corr(Brent SGD, EF) | Full-sample \u03c1={br_sgd_full:.3f}")
    ax.axhline(0.60, color="#c0392b", ls="--", lw=1.2, label="H1 Threshold (\u03c1 = 0.60)")
    ax.axhline(0.0, color="#555555", lw=0.7, alpha=0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Rolling 60-Day Pearson \u03c1")
    ax.set_title("Regime Breakdown in Fuel Pass-Through: Rolling 60-Day Correlation vs. 0.60 Benchmark")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_rolling_corr_60d.png")
    plt.close(fig)

    # Fig 3: Regime Risk Premium Boxplots (IS vs OOS)
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
    # Short display names for x-axis — consistent with abstract's 4-regime description
    regime_display = {
        "Regime 1: Calm": "Calm\n(R1)",
        "Regime 2: Mid-Gas-Vol": "Mid-Gas-Vol\n(R2)",
        "Regime 3: Fuel-Stress": "Fuel-Stress\n(R3)",
        "Regime 4: Grid-Spike": "Grid-Spike\n(R4)",
    }
    regimes = sorted(df_model["regime"].unique())
    data_is = [df_model.loc[(df_model["is_train"]) & (df_model["regime"] == r), "rp"].values for r in regimes]
    data_oos = [df_model.loc[(~df_model["is_train"]) & (df_model["regime"] == r), "rp"].values for r in regimes]

    pos_is = np.arange(len(regimes)) * 2.4
    pos_oos = pos_is + 0.85
    bp1 = ax.boxplot(data_is, positions=pos_is, widths=0.65, patch_artist=True, showfliers=False)
    bp2 = ax.boxplot(data_oos, positions=pos_oos, widths=0.65, patch_artist=True, showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor("#5b9bd5")
    for b in bp2["boxes"]:
        b.set_facecolor("#ed7d31")
    ax.axhline(0.0, color="#333333", ls="--", lw=0.9)
    ax.set_xticks((pos_is + pos_oos) / 2.0)
    ax.set_xticklabels([regime_display.get(r, r) for r in regimes], fontsize=8.5)
    ax.set_ylabel("Ex-Post Forward Risk Premium (SGD/MWh)")
    ax.set_title("Decision-Tree Regime Partition: Forward Risk Premium by Regime (4 Regimes, Depth-2 Tree)\nIn-Sample vs. Out-of-Sample")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["In-Sample (Tree Fit)", "Out-of-Sample"], loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_regime_risk_premium_boxplots.png")
    plt.close(fig)

    # Fig 4: OOS Cumulative Net PnL across transaction cost levels + Always-Short Benchmark
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
    for bps, col in [(0, "#1f4e79"), (10, "#27ae60"), (15, "#d35400"), (25, "#c0392b")]:
        col_name = f"net_daily_rp_gt_0_{bps}bps"
        cum_pct = (np.exp(oos[col_name].cumsum()) - 1.0) * 100.0
        lbl = "Regime Rule Gross (0 bps)" if bps == 0 else f"Regime Rule Net ({bps} bps)"
        ax.plot(oos["date"], cum_pct, lw=1.6, color=col, label=lbl)
    bench_cum = (np.exp(oos["net_always_short_benchmark_25bps"].cumsum()) - 1.0) * 100.0
    ax.plot(oos["date"], bench_cum, lw=1.3, ls=":", color="#555555", label="Always-Short Benchmark Net (25 bps)")
    ax.axhline(0.0, color="#444444", lw=0.8, ls="--")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Out-of-Sample Regime-Conditioned Short Futures Strategy Across Liquidity Costs")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_oos_cum_pnl_costs.png")
    plt.close(fig)


if __name__ == "__main__":
    res = run_pipeline()
    print("=== SAMPLE SUMMARY ===")
    print(json.dumps(res["sample"], indent=2))
    print("\n=== H1 CORRELATIONS ===")
    for k, v in res["h1_correlations"].items():
        print(f"{v['label']}: N={v['n']}, rho_lvl={v['rho_level']:.3f} (R2={v['r2_level']:.3f}), rho_ret={v['rho_return']:.3f}, roll60>=0.60={v['roll60_pct_ge_060']:.1f}%")
    print("\n=== H2 RISK PREMIUM ===")
    print(json.dumps(res["h2_risk_premium"], indent=2))
    print("\n=== H3 TREE RULES ===")
    print(res["h3_tree_rules"])
    print("\n=== H3 REGIME BREAKDOWN ===")
    print(pd.DataFrame(res["h3_regime_breakdown"]).to_string(index=False))
    print("\n=== H3 OOS BACKTEST ===")
    print(json.dumps(res["h3_oos_backtest"], indent=2))
