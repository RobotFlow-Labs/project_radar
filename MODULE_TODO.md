# RADAR - Design and Implementation TODO

Paper: uDopplerTag: CNN-Based Drone Recognition via Micro-Doppler (arXiv:2601.08042)
Defense Score: 34/50 | Tier: T4

## Paper Verification
- [x] Read paper fully
- [x] Check reference repo status (none published)
- [x] Check reported dataset accessibility (paper data unavailable publicly)
- [x] Check metric plausibility against method constraints
- [x] Check for independent reproductions/citations (none found yet)
- [x] Record red flags and CTO-review note in NEXT_STEPS.md
- [ ] Decide on kill/proceed gate with CTO (currently proceeding with risks)

## PRD and Planning Suite
- [x] Refresh top-level `PRD.md` with real paper-derived plan
- [x] Create `ASSETS.md`
- [x] Create 7 PRDs in `prds/`
- [x] Create task breakdown in `tasks/INDEX.md` + task files

## Phase 1 - Bootstrap (current)
- [x] Config schema + loading pipeline
- [x] Dual backend resolution (`mlx`, `cuda`, `cpu`)
- [x] STFT + segmentation preprocessing utilities
- [x] Torch CNN implementation (paper architecture)
- [x] MLX CNN implementation (paper architecture)
- [x] Torch/MLX parity harness
- [x] Inference orchestration + CLI smoke commands
- [x] Synthetic SNR evaluation utilities
- [x] Unit test suite for bootstrap modules
- [x] Run bootstrap validation in isolated Python 3.12 environment (`8 passed`)
- [x] Harden CLI backend availability handling and MLX-optional imports

## Phase 2 - Reproduction on Internal Data (next)
- [ ] Map internal radar-equivalent data source for 43/7 class protocols
- [ ] Build train/val/test manifests mirroring paper windows
- [ ] Run first indoor-style synthetic-SNR benchmark
- [ ] Produce confusion matrices and compare trend vs paper

## Phase 3 - Wave-10 Adaptation
- [ ] Integrate YOLO26 prior branch hooks
- [ ] Design fusion scoring between YOLO26 and micro-Doppler classifier
- [ ] Add dataset adapters for VisDrone/UAVDT/DroneVehicle/SeaDronesSee

## Phase 4 - Integration and Deployment
- [ ] FastAPI serving endpoints
- [ ] ROS2 node and topic contracts
- [ ] Docker serving profile and runtime checks
- [ ] Production runbook and export pipeline
