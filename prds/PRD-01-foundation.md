# PRD-01: Foundation, Config, and Radar Data Pipeline

> Module: RADAR | Priority: P0
> Depends on: None
> Status: [x] In progress

## Objective
Establish a reproducible, paper-aligned foundation for configuration, backend selection, and micro-Doppler preprocessing from raw I/Q signals.

## Context (from paper)
The paper's model consumes spectrogram representations built from baseband radar I/Q data and uses strict indoor/outdoor windowing protocols.

Paper references:
- Section II: Radar acquisition context at 3.35 GHz.
- Section IV: Single-channel spectrogram matrices and indoor/outdoor preprocessing setup.
- Appendix 1: Model expects fixed-size tensor input (outdoor example 400x59).

## Acceptance Criteria
- [ ] Config schema supports backend, model, data, and training parameters.
- [ ] CLI allows `--backend mlx|cuda|cpu|auto` and deterministic seed setup.
- [ ] Preprocessor converts I/Q arrays -> STFT -> dB spectrogram -> model tensor.
- [ ] Indoor and outdoor presets exist (`1.54 s` and `2.0 s`).
- [ ] Unit tests validate shape invariants and segmentation logic.

## Files
| File | Purpose | Paper Ref |
|------|---------|-----------|
| `src/anima_radar/config.py` | Typed config loading | Sec. IV |
| `src/anima_radar/device.py` | Dual-compute runtime selection | Module requirement |
| `src/anima_radar/data.py` | STFT, windowing, tensor conversion | Sec. III-IV |
| `configs/default.toml` | Default operational parameters | Sec. IV |
| `tests/test_config.py` | Config tests | - |
| `tests/test_preprocess.py` | Data/preprocessing tests | - |

## Architecture Detail
Inputs:
- `iq`: complex64 array `[num_samples]`
- `sample_rate_hz`: float

Outputs:
- `x`: float32 tensor `[N, 1, H, W]` (torch path)
- `x_mlx`: float32 tensor `[N, H, W, 1]` (mlx path)

Algorithm summary:
1. Segment raw I/Q stream by preset window and overlap.
2. Compute STFT per segment.
3. Convert to magnitude dB with epsilon protection.
4. Resize to fixed model shape.
5. Normalize using z-score or min-max policy.

## Dependencies
- `numpy`
- `pydantic`
- `torch` (CPU/GPU path)
- `mlx` (Apple Silicon path)

## Test Plan
```bash
python3 -m pytest tests/test_config.py tests/test_preprocess.py -v
```

## References
- Paper Section II, III, IV
- Related implementation details in Appendix 1
