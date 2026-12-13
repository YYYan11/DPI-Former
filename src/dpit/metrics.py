from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=np.float64).reshape(-1)
    prediction = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with equal shape.")
    residual = prediction - truth
    denominator = np.square(truth - truth.mean()).sum()
    r2 = float("nan") if denominator <= 0 else 1.0 - float(np.square(residual).sum() / denominator)
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    mae = float(np.mean(np.abs(residual)))
    rrmse = float(rmse / max(abs(float(truth.mean())), 1e-12))
    return {"r2": r2, "rmse": rmse, "mae": mae, "rrmse": rrmse}
