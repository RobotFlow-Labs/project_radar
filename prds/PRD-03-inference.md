# PRD-03: Inference and Runtime Pipeline

> Module: RADAR | Priority: P0
> Depends on: PRD-01, PRD-02
> Status: [x] In progress

## Objective
Provide a runnable inference path from I/Q samples to class logits/probabilities with backend-selectable execution.

## Context (from paper)
The paper classifies codes from preprocessed spectrogram windows; inference reliability under SNR variation is central to its utility.

Paper references:
- Section III-IV: spectrogram-first interpretation and CNN classification.

## Acceptance Criteria
- [ ] End-to-end inference API (`predict_from_iq`) exists.
- [ ] CLI smoke command runs on `mlx`, `cuda`, `cpu` backends.
- [ ] Class probabilities are returned with label mapping support.
- [ ] Runtime reports include timing and backend metadata.

## Files
| File | Purpose |
|------|---------|
| `src/anima_radar/infer.py` | Inference orchestration |
| `src/anima_radar/__main__.py` | CLI entrypoint |
| `src/anima_radar/labels.py` | Indoor/outdoor class maps |
| `tests/test_infer_smoke.py` | Inference smoke tests |

## I/O Contract
Input:
- complex I/Q vector + sample rate

Output:
- `logits`: `[N, C]`
- `probabilities`: `[N, C]`
- `predicted_class`: `[N]`
- metadata: backend, model variant, window spec

## Test Plan
```bash
python3 -m anima_radar --backend cpu smoke
python3 -m pytest tests/test_infer_smoke.py -v
```
