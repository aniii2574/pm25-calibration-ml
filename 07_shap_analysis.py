import numpy as np
import shap


def run_shap_analysis(xgb, rf, lgbm, X_test_sc, feat_labels):
    """SHAP feature importance for XGBoost, Random Forest, LightGBM."""

    # Random sample of 3000 test observations
    shap_idx = np.random.choice(len(X_test_sc), 3000, replace=False)
    X_shap   = X_test_sc[shap_idx]

    # Extract SHAP values from tree-based models
    shap_xgb  = shap.TreeExplainer(xgb).shap_values(X_shap)
    shap_rf   = shap.TreeExplainer(rf).shap_values(X_shap)
    shap_lgbm = shap.TreeExplainer(lgbm).shap_values(X_shap)

    # Summary plots
    shap.summary_plot(shap_xgb, X_shap, feature_names=feat_labels,
                      plot_type='dot', max_display=14)

    return shap_xgb, shap_rf, shap_lgbm
