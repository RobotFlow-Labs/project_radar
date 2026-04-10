# PRD-07: Production Hardening and Export Pipeline

> Module: RADAR | Priority: P2
> Depends on: PRD-04, PRD-06
> Status: [ ] Not started

## Objective
Harden RADAR for long-running deployment with robust error handling, artifact export, and observability.

## Acceptance Criteria
- [ ] Graceful degradation on backend/model/data faults.
- [ ] Structured logs and metrics for latency, confidence, and error rates.
- [ ] Export path for model artifacts (`pt` + optional ONNX).
- [ ] Deployment checklist for Shenzhen demo runbook.

## Files
| File | Purpose |
|------|---------|
| `src/anima_radar/monitoring.py` | Runtime metrics/logging helpers |
| `scripts/export_model.py` | Artifact export utility |
| `docs/PROD_RUNBOOK.md` | Operational runbook |
| `TRAINING_REPORT.md` | Training/eval summary template |

## Notes
- Include explicit fallback policy when MLX/CUDA backends are unavailable.
- Keep export and checksum metadata deterministic.
