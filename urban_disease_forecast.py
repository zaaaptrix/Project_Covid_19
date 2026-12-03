"""
Urban Infectious Disease Spread Forecasting & Public Health Planning
=====================================================================
Lightweight, fast ML + Epidemiological pipeline using:
1. CORD-19 (Allen Institute for AI / Kaggle) streamed metadata (~15-30 MB slice,
   no 20 GB full download) for NLP extraction of epidemiological priors (R0,
   incubation period) and urban transmission drivers.
2. NYC DOHMH public urban COVID-19 daily surveillance time series (~200 KB)
   for training/evaluating ML forecasting models and hospital capacity planning.
"""

from __future__ import annotations

import codecs
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.integrate import solve_ivp
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

CORD19_METADATA_URL = (
    "https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2022-06-02/metadata.csv"
)
NYC_COVID_DAILY_URL = (
    "https://raw.githubusercontent.com/nychealth/coronavirus-data/master/trends/data-by-day.csv"
)

CORD19_CACHE_PATH = DATA_DIR / "cord19_urban_sample.csv"
NYC_CACHE_PATH = DATA_DIR / "nyc_covid_daily.csv"

URBAN_KEYWORDS = (
    "urban",
    "city",
    "cities",
    "metropolitan",
    "population density",
    "public transport",
    "transit",
    "mobility",
    "reproduction number",
    "r0",
    "incubation",
    "lockdown",
    "social distancing",
    "transmission",
)

NYC_POPULATION = 8_336_817


# ---------------------------------------------------------------------------
# 1. Lightweight Data Ingestion (Zero 20 GB Download)
# ---------------------------------------------------------------------------
def stream_cord19_urban_sample(
    url: str = CORD19_METADATA_URL,
    cache_path: Path = CORD19_CACHE_PATH,
    max_scan_rows: int = 150_000,
    max_keep_rows: int = 6_000,
) -> pd.DataFrame:
    """Stream CORD-19 metadata.csv over HTTP and keep 2020+ urban/epi-relevant papers."""
    if cache_path.exists():
        print(f"[CORD-19] Loading cached sample from {cache_path.name}...")
        return pd.read_csv(cache_path)

    print(
        f"[CORD-19] Streaming up to {max_scan_rows:,} metadata rows from AI2 S3 "
        "(no 20 GB download)..."
    )
    kept_rows: List[Dict[str, str]] = []
    scanned = 0

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        lines = codecs.iterdecode(resp.iter_lines(), "utf-8", errors="replace")
        reader = csv.DictReader(lines)
        for row in reader:
            scanned += 1
            pub_time = (row.get("publish_time") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            title = (row.get("title") or "").strip()
            if pub_time.startswith(("2020", "2021", "2022")) and len(abstract) >= 80:
                blob = f"{title} {abstract}".lower()
                if any(kw in blob for kw in URBAN_KEYWORDS):
                    kept_rows.append(
                        {
                            "cord_uid": row.get("cord_uid", ""),
                            "title": title,
                            "abstract": abstract,
                            "publish_time": pub_time,
                            "journal": row.get("journal", ""),
                            "source_x": row.get("source_x", ""),
                        }
                    )
            if scanned >= max_scan_rows or len(kept_rows) >= max_keep_rows:
                break

    df = pd.DataFrame(kept_rows)
    df.to_csv(cache_path, index=False)
    print(
        f"[CORD-19] Scanned {scanned:,} rows -> saved {len(df):,} relevant papers "
        f"to {cache_path.name}"
    )
    return df


def load_urban_case_data(
    url: str = NYC_COVID_DAILY_URL,
    cache_path: Path = NYC_CACHE_PATH,
) -> pd.DataFrame:
    """Download lightweight NYC urban COVID-19 daily case & hospitalization data."""
    if cache_path.exists():
        print(f"[Urban Data] Loading cached NYC daily cases from {cache_path.name}...")
        df = pd.read_csv(cache_path)
    else:
        print("[Urban Data] Downloading NYC DOHMH daily surveillance CSV (~200 KB)...")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        cache_path.write_bytes(resp.content)
        df = pd.read_csv(cache_path)

    df["date"] = pd.to_datetime(df["date_of_interest"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    for col in ["CASE_COUNT", "HOSPITALIZED_COUNT", "DEATH_COUNT"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# 2. NLP Extraction from CORD-19 Abstracts
# ---------------------------------------------------------------------------
R0_PATTERN = re.compile(
    r"(?:basic reproduct(?:ion|ive) number|reproduct(?:ion|ive) number|\bR0\b|\bR_0\b)"
    r"(?:\s*\([^)]{0,20}\))?\s*"
    r"(?:was|is|of|estimated at|estimated to be|ranged from|between|approx\.?|=|:|~|≈)?\s*"
    r"(\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
INCUBATION_PATTERN = re.compile(
    r"incubation period(?:\s*\([^)]{0,20}\))?\s*"
    r"(?:was|is|of|estimated at|mean|median|average|ranged from|between)?\s*"
    r"(?:of|at|about|approximately)?\s*(\d+(?:\.\d+)?)\s*(?:days|day|d\b)",
    flags=re.IGNORECASE,
)
SERIAL_PATTERN = re.compile(
    r"serial interval\s*(?:was|is|of|estimated at|mean|median|average)?\s*"
    r"(?:of|at|about|approximately)?\s*(\d+(?:\.\d+)?)\s*(?:days|day|d\b)",
    flags=re.IGNORECASE,
)


def extract_cord19_epidemiology(cord_df: pd.DataFrame) -> Dict[str, object]:
    """Extract empirical R0, incubation period, serial interval, and top TF-IDF terms."""
    r0_vals: List[float] = []
    inc_vals: List[float] = []
    ser_vals: List[float] = []

    texts = (cord_df["title"].fillna("") + ". " + cord_df["abstract"].fillna("")).tolist()
    for text in texts:
        for m in R0_PATTERN.findall(text):
            val = float(m)
            if 0.8 <= val <= 8.5:
                r0_vals.append(val)
        for m in INCUBATION_PATTERN.findall(text):
            val = float(m)
            if 1.5 <= val <= 16.0:
                inc_vals.append(val)
        for m in SERIAL_PATTERN.findall(text):
            val = float(m)
            if 1.5 <= val <= 14.0:
                ser_vals.append(val)

    # Fallback epidemiological consensus if sample yields too few regex hits
    median_r0 = float(np.median(r0_vals)) if len(r0_vals) >= 3 else 2.8
    median_inc = float(np.median(inc_vals)) if len(inc_vals) >= 3 else 5.2
    median_ser = float(np.median(ser_vals)) if len(ser_vals) >= 3 else 4.8

    # TF-IDF to rank top urban transmission terms in CORD-19 abstracts
    candidate_phrases = [
        "population density",
        "public health",
        "social distancing",
        "public transport",
        "urban",
        "mobility",
        "lockdown",
        "transmission",
        "hospitalization",
        "mortality",
        "reproduction number",
        "incubation",
        "contact tracing",
        "quarantine",
        "air pollution",
        "household",
    ]
    vec = TfidfVectorizer(
        vocabulary=candidate_phrases,
        ngram_range=(1, 2),
        lowercase=True,
    )
    tfidf_mat = vec.fit_transform(cord_df["abstract"].fillna(""))
    mean_scores = np.asarray(tfidf_mat.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    top_terms = sorted(
        zip(terms, mean_scores), key=lambda x: x[1], reverse=True
    )[:10]

    # Monthly publication surge in CORD-19
    pub_dates = pd.to_datetime(cord_df["publish_time"], errors="coerce")
    monthly_counts = (
        pub_dates.dropna()
        .dt.to_period("M")
        .value_counts()
        .sort_index()
    )
    monthly_counts = monthly_counts[
        (monthly_counts.index >= "2019-12") & (monthly_counts.index <= "2022-06")
    ]

    return {
        "r0_samples": r0_vals,
        "incubation_samples": inc_vals,
        "serial_samples": ser_vals,
        "median_r0": round(median_r0, 2),
        "median_incubation_days": round(median_inc, 2),
        "median_serial_days": round(median_ser, 2),
        "top_urban_terms": top_terms,
        "monthly_pub_counts": monthly_counts,
    }


# ---------------------------------------------------------------------------
# 3. Feature Engineering & Urban Spread ML Forecasting
# ---------------------------------------------------------------------------
def build_forecasting_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create strictly causal lag, rolling, growth, and calendar features."""
    work = df.copy()

    # Focus on the main urban wave timeline (Mar 2020 - Mar 2023) for clear forecasting
    work = work[(work["date"] >= "2020-03-01") & (work["date"] <= "2023-03-31")].copy()
    work = work.sort_values("date").reset_index(drop=True)

    # Smooth 7-day target noise slightly or predict raw daily CASE_COUNT with lag signals
    c = work["CASE_COUNT"]
    h = work["HOSPITALIZED_COUNT"]

    work["cases_lag_1"] = c.shift(1)
    work["cases_lag_2"] = c.shift(2)
    work["cases_lag_3"] = c.shift(3)
    work["cases_lag_7"] = c.shift(7)
    work["cases_lag_14"] = c.shift(14)

    work["roll_mean_7"] = c.shift(1).rolling(7).mean()
    work["roll_mean_14"] = c.shift(1).rolling(14).mean()
    work["roll_std_7"] = c.shift(1).rolling(7).std()

    prev_week_mean = c.shift(8).rolling(7).mean()
    work["growth_rate_7d"] = (work["roll_mean_7"] - prev_week_mean) / (prev_week_mean + 10.0)
    work["hosp_lag_7"] = h.shift(7)
    work["day_of_week"] = work["date"].dt.dayofweek
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)

    feature_cols = [
        "cases_lag_1",
        "cases_lag_2",
        "cases_lag_3",
        "cases_lag_7",
        "cases_lag_14",
        "roll_mean_7",
        "roll_mean_14",
        "roll_std_7",
        "growth_rate_7d",
        "hosp_lag_7",
        "day_of_week",
        "is_weekend",
    ]
    work = work.dropna(subset=feature_cols + ["CASE_COUNT"]).reset_index(drop=True)
    return work, feature_cols


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression forecasting metrics."""
    y_pred_clipped = np.clip(y_pred, 0, None)
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_clipped)))
    r2 = float(r2_score(y_true, y_pred_clipped))
    mask = y_true > 50
    mape = float(
        np.mean(np.abs((y_true[mask] - y_pred_clipped[mask]) / y_true[mask])) * 100
    ) if np.any(mask) else 0.0
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_%": round(mape, 2), "R2": round(r2, 4)}


def train_and_compare_models(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    test_days: int = 90,
) -> Dict[str, object]:
    """Chronological train/test split and multi-model comparison."""
    split_idx = len(feat_df) - test_days
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df["CASE_COUNT"].values
    X_test, y_test = test_df[feature_cols], test_df["CASE_COUNT"].values

    models = {
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    results = {}
    predictions = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, None)
        results[name] = evaluate_predictions(y_test, pred)
        predictions[name] = pred
        trained_models[name] = model

    best_name = min(results, key=lambda k: results[k]["RMSE"])
    return {
        "train_df": train_df,
        "test_df": test_df,
        "results": results,
        "predictions": predictions,
        "trained_models": trained_models,
        "best_model_name": best_name,
    }


def recursive_14day_forecast(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    model,
    horizon: int = 14,
) -> pd.DataFrame:
    """Generate a 14-day ahead recursive urban case forecast."""
    history = feat_df[["date", "CASE_COUNT", "HOSPITALIZED_COUNT"]].tail(21).copy()
    last_hosp = float(history["HOSPITALIZED_COUNT"].tail(7).mean())
    forecasts = []

    for step in range(1, horizon + 1):
        next_date = history["date"].iloc[-1] + pd.Timedelta(days=1)
        c = history["CASE_COUNT"].values
        roll_7 = float(np.mean(c[-7:]))
        roll_14 = float(np.mean(c[-14:]))
        roll_std_7 = float(np.std(c[-7:], ddof=1))
        prev_week = float(np.mean(c[-14:-7]))
        growth_7 = (roll_7 - prev_week) / (prev_week + 10.0)
        dow = next_date.dayofweek

        row_dict = {
            "cases_lag_1": c[-1],
            "cases_lag_2": c[-2],
            "cases_lag_3": c[-3],
            "cases_lag_7": c[-7],
            "cases_lag_14": c[-14],
            "roll_mean_7": roll_7,
            "roll_mean_14": roll_14,
            "roll_std_7": roll_std_7,
            "growth_rate_7d": growth_7,
            "hosp_lag_7": last_hosp,
            "day_of_week": dow,
            "is_weekend": int(dow >= 5),
        }
        X_next = pd.DataFrame([row_dict])[feature_cols]
        pred_cases = float(max(0.0, model.predict(X_next)[0]))

        forecasts.append({"date": next_date, "predicted_cases": pred_cases})
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [{"date": next_date, "CASE_COUNT": pred_cases, "HOSPITALIZED_COUNT": last_hosp}]
                ),
            ],
            ignore_index=True,
        )

    return pd.DataFrame(forecasts)


# ---------------------------------------------------------------------------
# 4. CORD-19 Informed SEIR Compartmental Simulator & Public Health Planning
# ---------------------------------------------------------------------------
def simulate_seir_scenarios(
    r0: float,
    incubation_days: float,
    population: int = NYC_POPULATION,
    days: int = 220,
    infectious_days: float = 7.0,
) -> Dict[str, pd.DataFrame]:
    """Simulate baseline & NPI-mitigated urban epidemic curves using CORD-19 priors."""
    sigma = 1.0 / incubation_days
    gamma = 1.0 / infectious_days

    # Initial urban seed: 1,500 exposed, 500 infectious
    e0, i0, r0_init = 1500.0, 500.0, 0.0
    s0 = float(population) - e0 - i0 - r0_init
    t_eval = np.arange(0, days + 1)

    scenarios = {
        f"Baseline (No NPI, R0={r0:.2f})": 1.0,
        f"Moderate NPI (-25% Rt={r0 * 0.75:.2f})": 0.75,
        f"Strong Urban NPI (-45% Rt={r0 * 0.55:.2f})": 0.55,
    }

    outputs: Dict[str, pd.DataFrame] = {}
    for label, factor in scenarios.items():
        beta = (r0 * factor) * gamma

        def seir_ode(_t: float, y: List[float]) -> List[float]:
            s, e, i, _r = y
            ds = -beta * s * i / population
            de = beta * s * i / population - sigma * e
            di = sigma * e - gamma * i
            dr = gamma * i
            return [ds, de, di, dr]

        sol = solve_ivp(seir_ode, (0, days), [s0, e0, i0, r0_init], t_eval=t_eval)
        s_arr, e_arr, i_arr, r_arr = sol.y
        daily_new_cases = np.maximum(0.0, sigma * e_arr)
        # Planning ratios: ~4.5% of active infectious require hospital, ~1.1% ICU
        hosp_demand = 0.045 * i_arr
        icu_demand = 0.011 * i_arr

        outputs[label] = pd.DataFrame(
            {
                "day": t_eval,
                "susceptible": s_arr,
                "exposed": e_arr,
                "infectious": i_arr,
                "recovered": r_arr,
                "daily_new_infections": daily_new_cases,
                "hospital_beds_needed": hosp_demand,
                "icu_beds_needed": icu_demand,
            }
        )
    return outputs


# ---------------------------------------------------------------------------
# 5. Visualization Suite (4 Clean Viva-Ready Figures)
# ---------------------------------------------------------------------------
def generate_visualizations(
    epi_info: Dict[str, object],
    ml_out: Dict[str, object],
    forecast_14d: pd.DataFrame,
    seir_out: Dict[str, pd.DataFrame],
    urban_df: pd.DataFrame,
) -> None:
    """Create 4 clear, publication-ready charts in outputs/."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # --- Figure 1: CORD-19 NLP Insights ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    terms, scores = zip(*epi_info["top_urban_terms"])
    axes[0].barh(list(terms)[::-1], list(scores)[::-1], color="#2b6cb0")
    axes[0].set_title("Top Urban & Epi Drivers in CORD-19 Abstracts (TF-IDF)")
    axes[0].set_xlabel("Mean TF-IDF Relevance Score")

    r0_samples = epi_info["r0_samples"]
    if len(r0_samples) >= 3:
        axes[1].hist(r0_samples, bins=12, color="#dd6b20", edgecolor="white", alpha=0.85)
        axes[1].axvline(
            epi_info["median_r0"],
            color="#1a202c",
            linestyle="--",
            linewidth=2,
            label=f"Median R0 = {epi_info['median_r0']}",
        )
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, f"Median R0 = {epi_info['median_r0']}", ha="center", va="center")
    axes[1].set_title(
        f"CORD-19 Extracted R0 Distribution (n={len(r0_samples)} papers)\n"
        f"Median Incubation: {epi_info['median_incubation_days']} days"
    )
    axes[1].set_xlabel("Basic Reproduction Number (R0)")
    axes[1].set_ylabel("Article Count")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_cord19_epidemiology_nlp.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: ML Model Comparison & 14-Day Forecast ---
    test_df = ml_out["test_df"]
    best_name = ml_out["best_model_name"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1]})

    axes[0].plot(
        test_df["date"],
        test_df["CASE_COUNT"],
        label="Actual NYC Daily Cases",
        color="#1a202c",
        linewidth=2,
    )
    colors = {
        "Ridge Regression": "#3182ce",
        "Random Forest": "#38a169",
        "Gradient Boosting": "#e53e3e",
    }
    for name, pred in ml_out["predictions"].items():
        rmse = ml_out["results"][name]["RMSE"]
        axes[0].plot(
            test_df["date"],
            pred,
            label=f"{name} (RMSE={rmse:.0f})",
            linestyle="--" if name != best_name else "-",
            alpha=0.85,
            color=colors.get(name, "#718096"),
        )
    axes[0].plot(
        forecast_14d["date"],
        forecast_14d["predicted_cases"],
        label=f"14-Day Forecast ({best_name})",
        color="#805ad5",
        linewidth=2.5,
        marker="o",
        markersize=3.5,
    )
    axes[0].set_title("Urban Daily Case Forecasting: Held-Out Test & 14-Day Horizon")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Daily Confirmed Cases")
    axes[0].legend(fontsize=8.5)
    axes[0].tick_params(axis="x", rotation=25)

    model_names = list(ml_out["results"].keys())
    rmses = [ml_out["results"][m]["RMSE"] for m in model_names]
    maes = [ml_out["results"][m]["MAE"] for m in model_names]
    x = np.arange(len(model_names))
    w = 0.35
    axes[1].bar(x - w / 2, rmses, width=w, label="RMSE", color="#e53e3e")
    axes[1].bar(x + w / 2, maes, width=w, label="MAE", color="#3182ce")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=9)
    axes[1].set_title("Model Error Comparison (Lower = Better)")
    axes[1].set_ylabel("Cases / Day")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_model_comparison_forecast.png", dpi=160)
    plt.close(fig)

    # --- Figure 3: SEIR Urban Intervention Scenarios ---
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = ["#c53030", "#d69e2e", "#2f855a"]
    for (label, sim_df), col in zip(seir_out.items(), palette):
        peak_val = sim_df["daily_new_infections"].max()
        peak_day = int(sim_df.loc[sim_df["daily_new_infections"].idxmax(), "day"])
        ax.plot(
            sim_df["day"],
            sim_df["daily_new_infections"] / 1000.0,
            label=f"{label} | Peak: {peak_val:,.0f}/day (Day {peak_day})",
            linewidth=2.3,
            color=col,
        )
    ax.set_title(
        "CORD-19 Parameterized Urban SEIR Simulation: Flattening the Curve\n"
        f"(Population = {NYC_POPULATION:,}, Incubation = {epi_info['median_incubation_days']}d)"
    )
    ax.set_xlabel("Days Since Urban Outbreak Seed")
    ax.set_ylabel("Daily New Infections (Thousands)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_seir_intervention_planning.png", dpi=160)
    plt.close(fig)

    # --- Figure 4: Public Health Capacity & ICU Bed Planning ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Historical urban cases vs hospitalizations (empirical ratio)
    sub = urban_df[(urban_df["date"] >= "2020-03-01") & (urban_df["date"] <= "2023-03-31")]
    axes[0].plot(sub["date"], sub["CASE_COUNT"].rolling(7).mean(), label="7d Avg Cases", color="#3182ce")
    ax2 = axes[0].twinx()
    ax2.plot(
        sub["date"],
        sub["HOSPITALIZED_COUNT"].rolling(7).mean(),
        label="7d Avg Hospitalized",
        color="#dd6b20",
        alpha=0.85,
    )
    axes[0].set_title("NYC Empirical Cases vs. Hospital Admissions")
    axes[0].set_ylabel("Daily Cases", color="#3182ce")
    ax2.set_ylabel("Daily Hospitalizations", color="#dd6b20")
    axes[0].tick_params(axis="x", rotation=25)

    # Right: Simulated ICU bed demand under interventions vs NYC baseline ICU capacity (~1,800 surge beds)
    icu_threshold = 2500
    for (label, sim_df), col in zip(seir_out.items(), palette):
        axes[1].plot(
            sim_df["day"],
            sim_df["icu_beds_needed"],
            label=label.split(" (")[0],
            color=col,
            linewidth=2.2,
        )
    axes[1].axhline(
        icu_threshold,
        color="#1a202c",
        linestyle="--",
        linewidth=1.8,
        label=f"Urban ICU Surge Capacity ({icu_threshold:,} beds)",
    )
    axes[1].set_title("Public Health Planning: Projected Urban ICU Bed Demand")
    axes[1].set_xlabel("Simulation Day")
    axes[1].set_ylabel("Active ICU Beds Required")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_public_health_capacity.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("URBAN INFECTIOUS DISEASE FORECASTING & PUBLIC HEALTH PLANNING")
    print("=" * 72)

    # Step 1: Stream CORD-19 sample & extract NLP priors
    cord_df = stream_cord19_urban_sample()
    epi_info = extract_cord19_epidemiology(cord_df)

    print("\n--- CORD-19 NLP Epidemiological Priors ---")
    print(f"Urban-relevant CORD-19 papers analyzed : {len(cord_df):,}")
    print(f"Extracted R0 samples                   : {len(epi_info['r0_samples'])} -> Median R0 = {epi_info['median_r0']}")
    print(f"Extracted Incubation samples           : {len(epi_info['incubation_samples'])} -> Median = {epi_info['median_incubation_days']} days")
    print("Top Urban Drivers (TF-IDF)             :", ", ".join(t for t, _ in epi_info["top_urban_terms"][:6]))

    # Step 2: Load NYC Urban Time-Series & Train ML Forecasters
    urban_df = load_urban_case_data()
    feat_df, feature_cols = build_forecasting_features(urban_df)
    ml_out = train_and_compare_models(feat_df, feature_cols, test_days=90)

    print("\n--- Urban ML Forecasting Benchmark (90-Day Held-Out Test) ---")
    metrics_df = pd.DataFrame(ml_out["results"]).T
    print(metrics_df.to_string())
    best_name = ml_out["best_model_name"]
    print(f"\nBest Forecasting Model: {best_name}")

    # Step 3: 14-Day Ahead Forecast & Hospital Planning
    best_model = ml_out["trained_models"][best_name]
    forecast_14d = recursive_14day_forecast(feat_df, feature_cols, best_model, horizon=14)
    avg_hosp_ratio = float(
        (feat_df["HOSPITALIZED_COUNT"].sum()) / max(feat_df["CASE_COUNT"].sum(), 1.0)
    )
    forecast_14d["est_hospitalizations"] = (
        forecast_14d["predicted_cases"] * avg_hosp_ratio
    ).round(1)
    forecast_14d["est_icu_beds"] = (forecast_14d["est_hospitalizations"] * 0.22).round(1)

    print("\n--- Next 14-Day Urban Forecast Summary ---")
    print(
        f"Projected 14-day total cases           : {forecast_14d['predicted_cases'].sum():,.0f}"
    )
    print(
        f"Projected 14-day hospital admissions   : {forecast_14d['est_hospitalizations'].sum():,.0f}"
    )

    # Step 4: CORD-19 Informed SEIR Intervention Planning
    seir_out = simulate_seir_scenarios(
        r0=float(epi_info["median_r0"]),
        incubation_days=float(epi_info["median_incubation_days"]),
    )
    print("\n--- SEIR Public Health Intervention Summary ---")
    for label, sim_df in seir_out.items():
        peak_inf = sim_df["daily_new_infections"].max()
        peak_icu = sim_df["icu_beds_needed"].max()
        print(f"{label:42s} | Peak Cases/day: {peak_inf:10,.0f} | Peak ICU: {peak_icu:8,.0f}")

    # Step 5: Save Metrics & Charts
    summary_payload = {
        "cord19_papers_analyzed": int(len(cord_df)),
        "cord19_median_r0": epi_info["median_r0"],
        "cord19_median_incubation_days": epi_info["median_incubation_days"],
        "best_ml_model": best_name,
        "ml_metrics": ml_out["results"],
        "empirical_nyc_hosp_ratio": round(avg_hosp_ratio, 4),
    }
    (OUTPUT_DIR / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2))
    forecast_14d.to_csv(OUTPUT_DIR / "forecast_14day.csv", index=False)

    generate_visualizations(epi_info, ml_out, forecast_14d, seir_out, urban_df)
    print(f"\nSaved all charts & reports to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
