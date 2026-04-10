from __future__ import annotations

import importlib


def test_cli_import_does_not_require_mlx() -> None:
    cli = importlib.import_module("anima_radar.__main__")
    parser = cli.build_parser()
    assert parser.prog == "anima_radar"
