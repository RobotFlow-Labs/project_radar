<p align="center">
  <img src="assets/hero.png" alt="project_radar Hero" width="100%">
</p>

# ANIMA RADAR - Wave 10 WARDOG

Paper: uDopplerTag: CNN-Based Drone Recognition via Cooperative Micro-Doppler Tagging  
ArXiv: https://arxiv.org/abs/2601.08042  
Tier: T4 (Score 34/50)

## What This Module Does
- Recreates the paper's micro-Doppler CNN pipeline (radar I/Q -> STFT -> CNN classification).
- Provides dual-compute execution paths (`mlx`, `cuda`, `cpu`).
- Prepares integration hooks for YOLO26-based visual priors in ANIMA anti-UAV stacks.

## Verification Status
- Paper: verified present and readable.
- Public code: not released by authors.
- Public paper dataset: not released.
- Independent citations/reproductions: not yet visible.

Proceeding mode: `VERIFIED-WITH-RISKS`.

## Quick Start
```bash
# install editable package
uv pip install -e ".[dev]"
# optional MLX backend
uv pip install -e ".[mlx]"

# show config + backend resolution
python3 -m anima_radar --backend auto info

# smoke inference on synthetic IQ
python3 -m anima_radar --backend auto smoke --scenario outdoor

# torch/mlx parity check
python3 -m anima_radar --backend auto parity-check

# synthetic SNR utility
python3 -m anima_radar --backend auto snr-noise --snr 7
python3 scripts/eval_snr_sweep.py --scenario indoor --snr 0 5 7 9 13
```

## Dataset Check
```bash
bash scripts/download_data.sh --check
# optional (gated) placeholder downloader
RADAR_DOWNLOAD_GATE=OPEN bash scripts/download_data.sh --download
```

## Project Structure
- `PRD.md`: module-level product and verification plan.
- `ASSETS.md`: paper assets, dataset status, and reproducibility status.
- `prds/`: 7 PRDs for phased implementation.
- `tasks/`: granular task breakdown (`tasks/INDEX.md`).
- `src/anima_radar/`: current bootstrap code.
- `tests/`: unit tests.

## Notes
- This project does not modify shared datasets.
- YOLO26 is treated as the visual prior standard for downstream fusion.
