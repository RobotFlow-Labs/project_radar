# PRD-06: ROS2 Integration and ANIMA Bridge

> Module: RADAR | Priority: P1
> Depends on: PRD-05
> Status: [ ] Not started

## Objective
Integrate RADAR inference into ANIMA ROS2 graph for online anti-UAV perception and tracking fusion.

## Acceptance Criteria
- [ ] ROS2 node subscribes to radar feature topic(s) and publishes class outputs.
- [ ] Message schema documented for downstream fusion nodes.
- [ ] Launch file supports simulation and hardware mode.
- [ ] Basic replay test from bag/sample stream succeeds.

## Files
| File | Purpose |
|------|---------|
| `ros2/anima_radar_node.py` | Inference ROS2 node |
| `ros2/msg/RadarClass.msg` | Output message definition |
| `ros2/launch/radar.launch.py` | Launch orchestration |
| `docs/ROS2_TOPICS.md` | Topic contract |

## Notes
- Keep latency telemetry and backpressure handling explicit.
- Preserve compatibility with `anima-ros2-bridge`.
