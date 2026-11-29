---
name: candidate-pose-models
description: "Pose model families the user wants to keep in mind for future poseSandbox work (YOLO, vision transformer, MediaPipe)"
metadata:
  node_type: memory
  type: project
  originSessionId: 8989e0d5-e19f-43ca-81d2-329a94f3ea0c
  modified: 2026-11-27T12:55:19.853Z
---

On 2026-11-27 the user noted three model families for future work in poseSandbox: a YOLO model (e.g. YOLO-pose), a vision transformer (e.g. ViTPose), and MediaPipe. At the time, pose_lib.py already wrapped MediaPipe (PoseLandmarker) and MoveNet Lightning.

**Why:** the user wants these on the radar as options for this project. They did not ask for implementation or comparison yet.

**How to apply:** when future poseSandbox work involves choosing, adding or comparing pose models, bring these up as candidates. Do not build wrappers for them unless the user asks.
