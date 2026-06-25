# GUM-Compliant PM2.5 Sensor Calibration using ML Ensemble

> **Research paper submitted to MAPAN: Journal of Metrology Society of India (Springer) — Under Peer Review (March 2025)**

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-Academic-green)]()

---

## Overview

Low-cost optical particle counters (OPCs) like the Plantower PMS5003 offer affordable PM2.5 monitoring but produce metrologically invalid raw output. This project addresses a **critical gap in existing research**: no prior ML calibration study provides GUM-compliant uncertainty quantification — without which, calibrated OPC data cannot be used for regulatory compliance or formal comparison with WHO guidelines.

This work:
- Builds a **5-model ML ensemble** (Random Forest, XGBoost, LightGBM, CatBoost, Nyström-Ridge) for PM2.5 calibration
- Produces the **first GUM-compliant 7-component uncertainty budget** for ML-calibrated OPC systems
- Validates model physics using **SHAP analysis** against κ-Köhler hygroscopic growth theory
- Achieves **R²=0.877, RMSE=1.868 µg/m³** — 31.9% improvement over uncalibrated sensor

---

## Key Results

| Model | RMSE (µg/m³) | MAE (µg/m³) | R² | Improvement |
|-------|-------------|------------|-----|-------------|
| Uncalibrated | 2.742 | 2.104 | 0.736 | — |
| Linear Regression | 2.518 | 1.888 | 0.777 | +8.2% |
| Random Forest | 1.911 | 1.425 | 0.872 | +30.3% |
| **XGBoost** | **1.868** | **1.354** | **0.877** | **+31.9%** |
| LightGBM | 2.053 | 1.448 | 0.852 | +25.1% |
| CatBoost | 2.137 | 1.521 | 0.840 | +22.0% |
| NNLS Ensemble | 2.101 | 1.648 | 0.845 | +23.3% |

**Uncertainty Coverage:** Empirical coverage 99.8% at k=2 (nominal 95.45%) — conservative and safe for regulatory use.

**Edge Deployment:** 89 µs inference time, 400 MB memory — Raspberry Pi compatible.

---

## Dataset

**QUANT Dataset** (publicly available)
- Duration: December 2019 – October 2022 (~3 years)
- Locations: Manchester, London, York (UK AURN monitoring sites)
- Reference instrument: Met One BAM-1020 (U=5% at k=2, MCERTS certified)
- Sensors: Plantower PMS5003, Alphasense OPC-N3, Sensirion SPS30
- Raw observations: 324,693 → After QC: **16,955 observations**

> Dataset available at: [QUANT Dataset](https://doi.org/10.5281/zenodo.6998019)

---

## Project Structure

```
pm25-calibration-ml/
├── README.md
├── requirements.txt
├── src/
│   ├── 01_data_loading.py        # Load and merge QUANT CSV files
│   ├── 02_preprocessing.py       # 5-stage quality control pipeline
│   ├── 03_feature_engineering.py # 21 features: base, interaction, temporal, rolling
│   ├── 04_train_test_split.py    # Chronological split (no data leakage)
│   ├── 05_models.py              # All 5 ML models + NNLS ensemble
│   ├── 06_uncertainty.py         # GUM 7-component uncertainty budget
│   ├── 07_shap_analysis.py       # SHAP interpretability
│   └── 08_evaluation.py          # RMSE, MAE, MBE, R² metrics
└── results/
    └── model_comparison.md       # Full performance table
```

---

## Installation

```bash
git clone https://github.com/anirudhpratapsingh/pm25-calibration-ml.git
cd pm25-calibration-ml
pip install -r requirements.txt
```

---

## Usage

```bash
# Step 1: Load data
python src/01_data_loading.py

# Step 2: Preprocess and QC
python src/02_preprocessing.py

# Step 3: Engineer features
python src/03_feature_engineering.py

# Step 4: Train all models and evaluate
python src/05_models.py

# Step 5: Compute GUM uncertainty
python src/06_uncertainty.py

# Step 6: SHAP analysis
python src/07_shap_analysis.py
```

---

## Feature Engineering (21 Features)

| Category | Features |
|----------|----------|
| Base (8) | pm25_sensor, temperature, rh, dew_point, pm10_sensor, pressure, NO₂, O₃ |
| Interaction (5) | rh_sq, rh×pm25, T×RH, pm_ratio, pm25_roll_std |
| Temporal Cyclic (6) | hour_sin/cos, dow_sin/cos, doy_sin/cos |
| Rolling Stats (2) | pm25_roll24, pm25_roll72 |

---

## GUM Uncertainty Components

| Component | Type | Description |
|-----------|------|-------------|
| u_A1 | A | RF tree variance (300 trees) |
| u_A2 | A | Stratified model residual SD per decile |
| u_B,ref | B | Reference instrument uncertainty (5% at k=2) |
| u_B,T | B | Temperature sensitivity |
| u_B,RH | B | Humidity sensitivity |
| u_drift | B | Sensor long-term drift |
| u_feat | B | Feature measurement uncertainty |

Combined: `U = 2 × √(Σuᵢ²)` at k=2 for ~95% coverage

---

## Authors

- **Anirudh Pratap Singh** (2022UCM2363) — NSUT Delhi
- Vishal Yadav (2022UCM2368) — NSUT Delhi
- Kavita (2022UCM2339) — NSUT Delhi

Supervised by **Dr. Savita Yadav**, NSUT Delhi

---

## Citation

If you use this work, please cite:

```
Singh, A.P., Yadav, V., Kavita. (2025). GUM-Compliant PM2.5 Measurement 
Calibration for Low-Cost Optical Particle Counters. 
MAPAN: Journal of Metrology Society of India (Springer). Under Review.
```
