import numpy as np

def compute_gum_uncertainty(rf, ensemble_predict, X_test, y_test, val_res, y_val,
                             test_df, X_test_sc):
    """
    GUM-compliant 7-component uncertainty budget (JCGM 100:2008).

    Type A (statistical):
        u_A1 — RF tree variance
        u_A2 — Stratified model residual SD per concentration decile

    Type B (non-statistical):
        u_B_ref   — Reference instrument uncertainty (BAM-1020: 5% at k=2)
        u_B_T     — Temperature sensitivity
        u_B_RH    — Humidity sensitivity
        u_drift   — Sensor long-term drift
        u_feat    — Feature measurement uncertainty
    """

    # --- Type A: RF Tree Variance ---
    u_A1 = np.std([tree.predict(X_test_sc) for tree in rf.estimators_], axis=0)

    # --- Type A: Stratified Residual SD ---
    bins = np.percentile(y_val, np.linspace(0, 100, 11))
    bin_idx = np.digitize(y_val, bins) - 1
    bin_idx = np.clip(bin_idx, 0, 9)
    bin_stds = np.array([val_res[bin_idx == i].std() if (bin_idx == i).sum() > 0
                         else val_res.std() for i in range(10)])
    test_bin_idx = np.digitize(ensemble_predict(X_test_sc), bins) - 1
    test_bin_idx = np.clip(test_bin_idx, 0, 9)
    u_A2 = bin_stds[test_bin_idx]

    # --- Type B: Reference Instrument (BAM-1020, U=5% at k=2) ---
    u_B_ref = 0.025 * y_test

    # --- Type B: Temperature Sensitivity (~0.1% per degree, 0.5°C uncertainty) ---
    preds = ensemble_predict(X_test_sc)
    u_B_T = np.abs(np.gradient(preds, test_df['temperature'].values)) * 0.5

    # --- Type B: Humidity Sensitivity (2% RH uncertainty) ---
    u_B_RH = np.abs(np.gradient(preds, test_df['rh'].values)) * 2.0

    # --- Type B: Sensor Drift (linear regression on test-period residuals) ---
    test_days = (test_df.index - test_df.index[0]).days.values
    p_drift   = np.polyfit(test_days, preds - y_test, 1)
    u_drift   = np.abs(p_drift[0]) * test_days * 0.5

    # --- Type B: Feature Measurement Uncertainty ---
    u_feat = np.abs(np.gradient(preds, test_df['pm10_sensor'].values)) * 0.05 * test_df['pm10_sensor'].values

    # --- Combined Standard Uncertainty ---
    u_c = np.sqrt(u_A1**2 + u_A2**2 + u_B_ref**2 + u_B_T**2 + u_B_RH**2 + u_drift**2 + u_feat**2)

    # --- Expanded Uncertainty (k=2, ~95% coverage) ---
    U = 2 * u_c

    print(f"Mean expanded uncertainty U (k=2): {U.mean():.3f} µg/m³")
    print(f"Empirical coverage at k=2: {np.mean(np.abs(preds - y_test) <= U):.1%}")

    return u_c, U
