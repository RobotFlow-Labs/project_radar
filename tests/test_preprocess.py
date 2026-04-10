import numpy as np

from anima_radar.data import WindowSpec, build_batch


def test_build_batch_shape() -> None:
    spec = WindowSpec(
        sample_rate_hz=6000,
        window_seconds=2.0,
        overlap_seconds=1.0,
        stft_fft_size=256,
        stft_hop_length=64,
        target_height=128,
        target_width=32,
    )
    iq = (np.random.default_rng(11).normal(size=15000) + 1j * np.random.default_rng(12).normal(size=15000)).astype(np.complex64)
    x = build_batch(iq, spec)
    assert x.ndim == 4
    assert x.shape[1:] == (1, 128, 32)
