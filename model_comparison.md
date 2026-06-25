# Model Performance Results

## Calibration Accuracy (Chronological Test Set — Year 3)

| Model | RMSE (µg/m³) | MAE (µg/m³) | MBE (µg/m³) | R² | Improvement |
|-------|-------------|------------|------------|-----|-------------|
| Uncalibrated | 2.742 | 2.104 | +0.067 | 0.736 | — |
| Linear Regression | 2.518 | 1.888 | +0.181 | 0.777 | +8.2% |
| Random Forest | 1.911 | 1.425 | +0.196 | 0.872 | +30.3% |
| **XGBoost** | **1.868** | **1.354** | **+0.000** | **0.877** | **+31.9%** |
| LightGBM | 2.053 | 1.448 | +0.066 | 0.852 | +25.1% |
| CatBoost | 2.137 | 1.521 | +0.096 | 0.840 | +22.0% |
| NNLS Ensemble | 2.101 | 1.648 | +0.795 | 0.845 | +23.3% |

## NNLS Ensemble Weights
- RF = 0.860, XGB = 0.000, LGBM = 0.079, CAT = 0.000, NYS = 0.061

## Uncertainty Coverage
- Nominal coverage (k=2): 95.45%
- Empirical coverage: **99.8%** — conservative and safe for regulatory use
- Under-coverage in any concentration bin: **0%**

## Minimum Detectable Concentration (MDC)
- MDC = **44 µg/m³** — EU AQD Data Quality Objective met above this threshold

## Computational Efficiency
- Inference time: **89 µs** per observation
- Memory usage: **~400 MB** — Raspberry Pi deployable
