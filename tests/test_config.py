from anima_radar.config import load_config


def test_load_config_defaults() -> None:
    cfg = load_config("configs/default.toml")
    assert cfg.project.codename == "RADAR"
    assert cfg.training.lr == 0.001
    assert cfg.compute.backend in {"auto", "mlx", "cuda", "cpu"}
    assert cfg.data.outdoor.target_height == 400
