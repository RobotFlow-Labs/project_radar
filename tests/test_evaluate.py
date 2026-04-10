import numpy as np

from anima_radar.evaluate import add_awgn_at_snr, evaluate_predictions


def test_awgn_changes_signal() -> None:
    x = np.ones((10, 10), dtype=np.float32)
    y = add_awgn_at_snr(x, snr_db=7)
    assert y.shape == x.shape
    assert not np.array_equal(x, y)


def test_evaluate_predictions_bounds() -> None:
    y_true = np.array([0, 1, 2, 2, 1, 0])
    y_pred = np.array([0, 1, 0, 2, 1, 2])
    m = evaluate_predictions(y_true, y_pred, num_classes=3)
    assert 0.0 <= m.accuracy <= 1.0
    assert 0.0 <= m.precision_macro <= 1.0
    assert 0.0 <= m.recall_macro <= 1.0
    assert 0.0 <= m.f1_macro <= 1.0
    assert 0.0 <= m.false_positive_rate_macro <= 1.0
