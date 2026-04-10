import numpy as np

from anima_radar.config import load_config
from anima_radar.infer import predict_from_iq


def test_predict_from_iq_smoke_cpu() -> None:
    cfg = load_config("configs/default.toml")
    samples = int(cfg.data.outdoor.sample_rate_hz * 2.5)
    iq = (np.random.default_rng(1).normal(size=samples) + 1j * np.random.default_rng(2).normal(size=samples)).astype(np.complex64)

    out = predict_from_iq(iq, cfg=cfg, scenario="outdoor", backend="cpu")
    assert out.logits.ndim == 2
    assert out.probabilities.shape == out.logits.shape
    assert len(out.pred_labels) == out.logits.shape[0]
