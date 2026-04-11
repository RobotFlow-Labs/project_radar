"""CLI entrypoint for RADAR bootstrap operations."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .config import load_config
from .device import BackendSelectionError
from .device import backend_report
from .evaluate import add_awgn_at_snr
from .infer import predict_from_iq


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anima_radar")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info")

    smoke = sub.add_parser("smoke")
    smoke.add_argument("--scenario", default="outdoor", choices=["indoor", "outdoor"])

    parity = sub.add_parser("parity-check")
    parity.add_argument("--height", type=int, default=400)
    parity.add_argument("--width", type=int, default=59)
    parity.add_argument("--classes", type=int, default=7)

    snr = sub.add_parser("snr-noise")
    snr.add_argument("--snr", type=float, default=7.0)

    sweep = sub.add_parser("snr-sweep")
    sweep.add_argument("--scenario", default="indoor", choices=["indoor", "outdoor"])
    sweep.add_argument("--snr", nargs="+", type=float, default=[0.0, 5.0, 7.0, 9.0, 13.0])
    sweep.add_argument("--classes", type=int, default=None)
    return parser


def cmd_info(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    report = backend_report(args.backend)
    payload = {
        "project": cfg.project.model_dump(),
        "paper": cfg.paper.model_dump(),
        "backend": report,
        "yolo26": cfg.yolo26.model_dump(),
    }
    print(json.dumps(payload, indent=2))


def cmd_smoke(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    spec = cfg.data.indoor if args.scenario == "indoor" else cfg.data.outdoor

    samples = int(spec.sample_rate_hz * max(2.5, spec.window_seconds + spec.overlap_seconds))
    iq = np.random.default_rng(42).normal(size=samples) + 1j * np.random.default_rng(7).normal(size=samples)
    iq = iq.astype(np.complex64)

    out = predict_from_iq(iq, cfg=cfg, scenario=args.scenario, backend=args.backend)
    print(
        json.dumps(
            {
                "backend": out.backend,
                "num_windows": int(out.logits.shape[0]),
                "num_classes": int(out.logits.shape[1]),
                "pred_labels_preview": out.pred_labels[: min(3, len(out.pred_labels))],
            },
            indent=2,
        )
    )


def cmd_parity(args: argparse.Namespace) -> None:
    try:
        from .parity import compare_torch_mlx
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("mlx"):
            raise BackendSelectionError(
                "parity-check requires MLX; install optional deps with `pip install .[mlx]`."
            ) from exc
        raise

    x = np.random.default_rng(17).normal(size=(2, 1, args.height, args.width)).astype(np.float32)
    try:
        report = compare_torch_mlx(
            batch_nchw=x,
            input_height=args.height,
            input_width=args.width,
            num_classes=args.classes,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("mlx"):
            raise BackendSelectionError(
                "parity-check requires MLX; install optional deps with `pip install .[mlx]`."
            ) from exc
        raise
    print(json.dumps(report.__dict__, indent=2))


def cmd_snr_noise(args: argparse.Namespace) -> None:
    x = np.random.default_rng(3).normal(size=(2, 1, 400, 59)).astype(np.float32)
    y = add_awgn_at_snr(x, args.snr)
    print(
        json.dumps(
            {
                "snr_db": args.snr,
                "input_power": float(np.mean(x**2)),
                "output_power": float(np.mean(y**2)),
            },
            indent=2,
        )
    )


def cmd_snr_sweep(args: argparse.Namespace) -> None:
    from .evaluate import evaluate_predictions

    num_classes = args.classes if args.classes else (43 if args.scenario == "indoor" else 7)
    rng = np.random.default_rng(123)
    y_true = rng.integers(0, num_classes, size=512)
    base_logits = rng.normal(size=(512, num_classes)).astype(np.float32)

    rows = []
    for snr_db in args.snr:
        noisy = add_awgn_at_snr(base_logits, snr_db, rng=rng)
        y_pred = noisy.argmax(axis=1)
        m = evaluate_predictions(y_true, y_pred, num_classes)
        rows.append({
            "snr_db": snr_db,
            "accuracy": m.accuracy,
            "precision_macro": m.precision_macro,
            "recall_macro": m.recall_macro,
            "f1_macro": m.f1_macro,
            "fpr_macro": m.false_positive_rate_macro,
        })
    print(json.dumps({"scenario": args.scenario, "metrics": rows}, indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "info":
            cmd_info(args)
        elif args.command == "smoke":
            cmd_smoke(args)
        elif args.command == "parity-check":
            cmd_parity(args)
        elif args.command == "snr-noise":
            cmd_snr_noise(args)
        elif args.command == "snr-sweep":
            cmd_snr_sweep(args)
        else:  # pragma: no cover
            raise RuntimeError(f"Unknown command: {args.command}")
    except BackendSelectionError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
