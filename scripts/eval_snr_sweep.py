#!/usr/bin/env python3
"""Synthetic SNR evaluation utility for RADAR."""

from __future__ import annotations

import argparse
import json

import numpy as np

from anima_radar.evaluate import add_awgn_at_snr, evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["indoor", "outdoor"], default="indoor")
    parser.add_argument("--snr", nargs="+", type=float, default=[0, 5, 7, 9, 13])
    parser.add_argument("--classes", type=int, default=None)
    args = parser.parse_args()

    num_classes = args.classes if args.classes else (43 if args.scenario == "indoor" else 7)
    rng = np.random.default_rng(123)

    y_true = rng.integers(0, num_classes, size=512)
    base_logits = rng.normal(size=(512, num_classes)).astype(np.float32)

    rows = []
    for snr_db in args.snr:
        noisy_logits = add_awgn_at_snr(base_logits, snr_db, rng=rng)
        y_pred = noisy_logits.argmax(axis=1)
        m = evaluate_predictions(y_true, y_pred, num_classes)
        rows.append(
            {
                "snr_db": snr_db,
                "accuracy": m.accuracy,
                "precision_macro": m.precision_macro,
                "recall_macro": m.recall_macro,
                "f1_macro": m.f1_macro,
                "fpr_macro": m.false_positive_rate_macro,
            }
        )

    print(json.dumps({"scenario": args.scenario, "metrics": rows}, indent=2))


if __name__ == "__main__":
    main()
