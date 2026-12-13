import numpy as np

from dpit.metrics import regression_metrics


def test_regression_metrics_perfect_prediction() -> None:
    metrics = regression_metrics(np.asarray([1.0, 2.0, 4.0]), np.asarray([1.0, 2.0, 4.0]))
    assert metrics["r2"] == 1.0
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
