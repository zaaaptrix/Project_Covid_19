# Urban Infectious Disease Spread Forecasting & Public Health Planning

**Machine Learning Lab (UCS071) — IIIT Sonepat**  
**Course Project:** *Forecast the Spread of Infectious Diseases Like COVID-19 in Urban Areas for Better Public Health Planning*

---

## Overview
Downloading the full 20+ GB CORD-19 archive is impractical for a lightweight lab setup, and CORD-19 mainly contains scholarly articles rather than daily city case counts. This project pairs both sources efficiently:

1. **CORD-19 Literature Mining (NLP):** Streams `metadata.csv` over HTTP from AI2's S3 release, filters **6,000** urban-epidemiology abstracts (~3 MB cached), and extracts top urban spread terms (TF-IDF) along with empirical priors (**Median $R_0 = 2.00$**, **Median Incubation $= 5.5\text{ days}$**).
2. **Urban Time-Series Forecasting:** Uses causal lag, rolling, growth, and calendar features on **NYC DOHMH** daily surveillance data (chronological 90-day test split) to compare **Ridge Regression**, **Random Forest**, and **Gradient Boosting**, followed by a 14-day ahead forecast.
3. **SEIR Policy & ICU Capacity Simulation:** Plugs the CORD-19 priors into an urban SEIR model ($N = 8,336,817$) to evaluate how transmission reductions flatten the curve and keep ICU bed demand below surge capacity.

---

## Results Summary

### ML Forecasting Benchmark (90-Day Held-Out Test)
| Model | MAE | RMSE | MAPE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression | 271.93 | 350.23 | 39.00% | 0.8033 |
| Random Forest | 148.85 | 228.27 | 14.76% | 0.9164 |
| **Gradient Boosting (Best)** | **148.62** | **220.51** | **14.29%** | **0.9220** |

### SEIR Public Health Planning ($R_0 = 2.00$, Incubation $= 5.5\text{ d}$)
| Scenario | Effective $R_t$ | Peak Daily Infections | Peak ICU Beds |
| :--- | :---: | :---: | :---: |
| Baseline (No Restrictions) | 2.00 | 105,925 / day | 7,815 beds |
| Moderate Measures (-25%) | 1.50 | 42,647 / day | 3,236 beds |
| **Strong Urban Measures (-45%)** | **1.10** | **834 / day** | **61 beds** |

---

## Repository Structure
- `urban_disease_forecast.py` — End-to-end Python pipeline (data streaming, NLP, ML training, SEIR simulation, and plots).
- `Urban_COVID19_Forecasting.ipynb` — Self-contained Google Colab / Jupyter notebook.
- `Project_Report.pdf` — Formatted project report.
- `outputs/` — Generated plots (`01_*.png` to `04_*.png`), `forecast_14day.csv`, and `metrics_summary.json`.
- `requirements.txt` — Python dependencies.

---

## How to Run

### Google Colab
Upload `Urban_COVID19_Forecasting.ipynb` to Google Colab and click **Runtime → Run all**.

### Local Python
```bash
pip install -r requirements.txt
python urban_disease_forecast.py
```

---

## Resources
- **Git Repo:** https://github.com/zaaaptrix/Project_Covid_19.git
- **Dataset:** https://www.kaggle.com/datasets/allen-institute-for-ai/CORD-19-research-challenge
