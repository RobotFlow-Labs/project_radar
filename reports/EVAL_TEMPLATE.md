# RADAR Evaluation Report Template

## Run Metadata
- Date:
- Commit:
- Scenario: indoor | outdoor
- Backend: mlx | cuda | cpu
- Dataset source:

## SNR Sweep Summary
| SNR (dB) | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | FPR (macro) |
|----------|----------|-------------------|----------------|------------|-------------|
| 0 | | | | | |
| 5 | | | | | |
| 7 | | | | | |
| 9 | | | | | |
| 13 | | | | | |

## Confusion Matrix Notes
- Include per-SNR confusion matrices or links to artifacts.

## Comparison vs Paper
- Expected trend:
  - Indoor: near 99% above ~9 dB; degradation toward 0 dB.
  - Outdoor selected classes: usable down to ~7 dB.
- Observed differences:

## Risks / Blockers
- Dataset parity gaps:
- Label mapping risks:
- Backend drift:
