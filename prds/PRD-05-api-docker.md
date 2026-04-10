# PRD-05: API Serving and Docker Runtime

> Module: RADAR | Priority: P1
> Depends on: PRD-03
> Status: [ ] Not started

## Objective
Expose stable inference APIs and containerized serving runtime for integration with ANIMA orchestration.

## Acceptance Criteria
- [ ] FastAPI app with `/health`, `/ready`, `/predict`.
- [ ] Input schema supports direct spectrogram and raw I/Q modes.
- [ ] Docker image supports CPU and CUDA runtime profiles.
- [ ] Compose profile mounts datasets read-only.

## Files
| File | Purpose |
|------|---------|
| `src/anima_radar/api.py` | FastAPI endpoints |
| `docker/Dockerfile.serve` | Serving image |
| `docker/docker-compose.serve.yml` | Serving compose profile |
| `.env.serve.example` | Runtime env template |

## Notes
- Keep API signatures aligned with downstream ROS2 bridge contracts.
- Add basic request validation and response timing metadata.
