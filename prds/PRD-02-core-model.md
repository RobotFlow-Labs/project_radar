# PRD-02: Core uDopplerTag CNN Model

> Module: RADAR | Priority: P0
> Depends on: PRD-01
> Status: [x] In progress

## Objective
Implement the paper's CNN architecture in both Torch and MLX with aligned tensor contracts and a parity check utility.

## Context (from paper)
The paper defines a compact 3-layer CNN for micro-Doppler classification and reports robust behavior under noise when trained on clean windows.

Paper references:
- Section IV: 3 convolutional layers (32/64/128), 3x3 kernels, ReLU, MaxPool, dropout.
- Appendix 1: explicit backbone layout + FC-128 + classifier head.

## Acceptance Criteria
- [ ] Torch model matches paper architecture.
- [ ] MLX model mirrors architecture (NHWC path).
- [ ] Model config supports class count (43 indoor, 7 outdoor, custom).
- [ ] Parity utility compares Torch and MLX logits with tolerance reporting.
- [ ] Unit tests validate output shapes and deterministic behavior in eval mode.

## Files
| File | Purpose | Paper Ref |
|------|---------|-----------|
| `src/anima_radar/model_torch.py` | Torch implementation | Sec. IV + App.1 |
| `src/anima_radar/model_mlx.py` | MLX implementation | Sec. IV + App.1 |
| `src/anima_radar/model.py` | Model factory and wrappers | adaptation |
| `src/anima_radar/parity.py` | Torch vs MLX parity checks | dual-compute req |
| `tests/test_model_shapes.py` | Shape and forward tests | - |

## Architecture Detail
Torch input:
- `[B, 1, H, W]`

MLX input:
- `[B, H, W, 1]`

Backbone:
1. Conv(1->32, 3x3) + ReLU + MaxPool2d(2) + Dropout(0.5)
2. Conv(32->64, 3x3) + ReLU + MaxPool2d(2) + Dropout(0.5)
3. Conv(64->128, 3x3) + ReLU + MaxPool2d(2) + Dropout(0.5)
4. Flatten -> FC(128) + ReLU + Dropout(0.5) -> FC(num_classes)

## Test Plan
```bash
python3 -m pytest tests/test_model_shapes.py -v
python3 -m anima_radar --backend auto parity-check
```

## References
- Paper Section IV
- Appendix 1 (explicit architecture list)
