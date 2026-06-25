import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import lightgbm as lgb_module
from catboost import CatBoostRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from scipy.optimize import nnls


def train_all_models(X_train, y_train, X_val, y_val, X_test):

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    # --- Random Forest ---
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=18, min_samples_leaf=5,
        max_features='sqrt', n_jobs=-1, random_state=42
    )
    rf.fit(X_train_sc, y_train)
    preds_rf = rf.predict(X_test_sc)

    # --- XGBoost ---
    xgb = XGBRegressor(
        n_estimators=800, learning_rate=0.05, max_depth=7,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        early_stopping_rounds=50, random_state=42, eval_metric='rmse'
    )
    xgb.fit(X_train_sc, y_train, eval_set=[(X_val_sc, y_val)])
    preds_xgb = xgb.predict(X_test_sc)

    # --- LightGBM ---
    lgbm = LGBMRegressor(
        n_estimators=800, learning_rate=0.05, max_depth=7, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1
    )
    lgbm.fit(
        X_train_sc, y_train,
        eval_set=[(X_val_sc, y_val)],
        callbacks=[
            lgb_module.early_stopping(50, verbose=False),
            lgb_module.log_evaluation(100)
        ]
    )
    preds_lgbm = lgbm.predict(X_test_sc)

    # --- CatBoost ---
    cat = CatBoostRegressor(
        iterations=600, learning_rate=0.05, depth=7,
        l2_leaf_reg=3.0, random_seed=42,
        verbose=100, early_stopping_rounds=50
    )
    cat.fit(X_train_sc, y_train, eval_set=(X_val_sc, y_val))
    preds_cat = cat.predict(X_test_sc)

    # --- Nyström-Ridge (GPR Surrogate) ---
    nys_gpr = make_pipeline(
        Nystroem(kernel='rbf', gamma=0.1, n_components=500, random_state=42),
        RidgeCV(alphas=[0.1, 1, 10, 100])
    )
    nys_gpr.fit(X_train_sc, y_train)
    preds_nys = nys_gpr.predict(X_test_sc)

    # --- NNLS Stacking Ensemble ---
    meta_X = np.column_stack([
        rf.predict(X_val_sc),
        xgb.predict(X_val_sc),
        lgbm.predict(X_val_sc),
        cat.predict(X_val_sc),
        nys_gpr.predict(X_val_sc)
    ])
    meta_coef, _ = nnls(meta_X, y_val)
    meta_coef = meta_coef / meta_coef.sum()

    print(f"NNLS weights: RF={meta_coef[0]:.3f}, XGB={meta_coef[1]:.3f}, "
          f"LGBM={meta_coef[2]:.3f}, CAT={meta_coef[3]:.3f}, NYS={meta_coef[4]:.3f}")

    def ensemble_predict(X):
        return (meta_coef[0] * rf.predict(X) +
                meta_coef[1] * xgb.predict(X) +
                meta_coef[2] * lgbm.predict(X) +
                meta_coef[3] * cat.predict(X) +
                meta_coef[4] * nys_gpr.predict(X))

    preds_ensemble = ensemble_predict(X_test_sc)

    return {
        'rf': preds_rf, 'xgb': preds_xgb, 'lgbm': preds_lgbm,
        'cat': preds_cat, 'nys': preds_nys, 'ensemble': preds_ensemble
    }, {
        'rf': rf, 'xgb': xgb, 'lgbm': lgbm,
        'cat': cat, 'nys_gpr': nys_gpr
    }, scaler
