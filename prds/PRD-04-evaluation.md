# PRD-04: Evaluation, SNR Robustness, and Benchmark Reporting

> Module: RADAR | Priority: P1
> Depends on: PRD-03
> Status: [x] Planned

## Objective
Implement evaluation utilities that reproduce the paper's synthetic-SNR robustness workflow and produce confusion-ready outputs.

## Context (from paper)
The paper performs synthetic noise injection at test-time on held-out samples and reports strong SNR-dependent behavior.

Paper references:
- Section IV: SNR levels at 0/5/7/9/13 dB for evaluation.
- Section IV: confusion-matrix and aggregated metric reporting.

## Acceptance Criteria
- [ ] AWGN injection utility supports exact target SNR in dB.
- [ ] SNR sweep runner outputs accuracy/precision/recall/F1/FPR by SNR.
- [ ] Confusion matrices saved per SNR and scenario.
- [ ] Report template compares against paper trend claims.

## Files
| File | Purpose |
|------|---------|
| `src/anima_radar/evaluate.py` | SNR sweep and metric computation |
| `scripts/eval_snr_sweep.py` | CLI script for evaluations |
| `tests/test_evaluate.py` | Metric and SNR utility tests |
| `reports/EVAL_TEMPLATE.md` | Standardized output format |

## Test Plan
```bash
python3 scripts/eval_snr_sweep.py --scenario indoor --snr 0 5 7 9 13
python3 -m pytest tests/test_evaluate.py -v
```
