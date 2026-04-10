# RADAR Task Index

Total tasks: 18

## Build Order
| Task | Title | Depends | Status |
|------|-------|---------|--------|
| PRD-0101 | Config schema and loaders | None | [x] Done |
| PRD-0102 | Backend runtime detection | PRD-0101 | [x] Done |
| PRD-0103 | STFT + window preprocessing | PRD-0101 | [x] Done |
| PRD-0104 | Foundation unit tests | PRD-0102, PRD-0103 | [x] Done |
| PRD-0201 | Torch CNN implementation | PRD-0103 | [x] Done |
| PRD-0202 | MLX CNN implementation | PRD-0201 | [x] Done |
| PRD-0203 | Model factory wrappers | PRD-0201, PRD-0202 | [x] Done |
| PRD-0204 | Torch-MLX parity checker | PRD-0203 | [x] Done |
| PRD-0205 | Model tests | PRD-0204 | [x] Done |
| PRD-0301 | Inference orchestrator | PRD-0203 | [x] Done |
| PRD-0302 | CLI entrypoint and smoke mode | PRD-0301 | [x] Done |
| PRD-0303 | Label maps and metadata output | PRD-0301 | [x] Done |
| PRD-0304 | Inference smoke tests | PRD-0302 | [x] Done |
| PRD-0401 | AWGN SNR utility | PRD-0301 | [x] Done |
| PRD-0402 | SNR sweep evaluator | PRD-0401 | [x] Done |
| PRD-0403 | Evaluation tests | PRD-0402 | [x] Done |
| PRD-0501 | API scaffold (deferred) | PRD-0302 | [ ] Pending |
| PRD-0601 | ROS2 node scaffold (deferred) | PRD-0501 | [ ] Pending |

## Notes
- Tasks marked done are implemented in this bootstrap pass.
- Deferred tasks remain intentionally unimplemented and are roadmap-tracked.
