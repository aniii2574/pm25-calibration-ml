import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mbe  = np.mean(y_pred - y_true)
    r2   = r2_score(y_true, y_pred)
    return rmse, mae, mbe, r2


def print_all_results(y_test, predictions_dict):
    print(f"\n{'Model':<20} {'RMSE':>8} {'MAE':>8} {'MBE':>8} {'R²':>8} {'Improvement':>12}")
    print("-" * 68)

    baseline_rmse, _, _, _ = calculate_metrics(y_test, predictions_dict['uncalibrated'])

    for name, preds in predictions_dict.items():
        rmse, mae, mbe, r2 = calculate_metrics(y_test, preds)
        improvement = ((baseline_rmse - rmse) / baseline_rmse * 100) if name != 'uncalibrated' else 0
        sign = '+' if improvement > 0 else ''
        print(f"{name:<20} {rmse:>8.3f} {mae:>8.3f} {mbe:>+8.3f} {r2:>8.3f} {sign}{improvement:>10.1f}%")
