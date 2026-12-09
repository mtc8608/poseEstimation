---
paths:
  - "**/*.py"
---

# Coordinates and frames

- **Infer on the unmirrored frame.** A flipped image swaps left and right. Mirror
  only for display: draw the skeleton, then flip, then write text.
- **Left/right** are the person's anatomical sides, not the image's.
- **Normalised** coordinates are relative to the original frame, x right, y down.
  Pixels are normalised times width/height.
- **World** coordinates (MediaPipe only) are metres, origin near the mid-hip, y
  down. Use them for joint angles, positions and speeds. They are hip-centred, so
  they do not give the body's translation through the room.
- **Signals** use `PoseResult.pos`: world metres, or image pixels (z NaN) for
  a 2D model. A 2D angle or speed is that of the projection on the image.
- **Corrected poses** have world metres of the body model, also relative to the mid-hip
  and with MediaPipe's axes; their scale differs from MediaPipe's by a few percent.
  `PoseSolver.solve` needs each frame's time: its inertia uses the true time step.
  `correct_take` also uses the frames that follow, so its poses differ from the solver's.
- **The 3D body** (`kinematics.body_relative`) has the neck point at 0, the trunk's axes and
  the body's length as unit; the original pose has its own axes. Only that view uses it; plots keep metres.
- **Body angle** on the videos (`kinematics.body_yaw`): the torso's turn about the vertical
  against the camera's axis (not the line of sight), from `PoseResult.pos`, positive to the
  person's own left; none in 2D. Written after mirroring.
- **YOLO** is 2D only, outputs `(x, y, score)` in pixels of the letterboxed
  640x640 input, and must be mapped back to the original frame.
- **MoveNet** is 2D only (`z` and `world` are None), outputs `(y, x, score)`
  relative to the letterboxed 192x192 input, and must be mapped back to the
  original frame.
- **Colour order**: OpenCV frames are BGR; MediaPipe, MoveNet, YOLO and PIL need RGB.
- **Timestamps** passed to MediaPipe (VIDEO mode) must be strictly increasing,
  including across a switch between camera and file. `MediaPipePose.process`
  nudges equal timestamps.
- **Score** is MediaPipe visibility or MoveNet/YOLO confidence. In signals, a
  point below `C.SIGNAL_SCORE_THRESHOLD` is NaN (a gap in plots). Corrected points all
  have score 1.
- **Angles** at a joint are unsigned with 180 = straight, so flexion = 180 - angle. The
  body model's joint angles (`state`) are signed, see `lib/modeling/kinematics.py`.
- **Speed** smoothing restarts after a gap and across a source or model switch, also of
  the body model.
- **Floor and forces** (`lib/modeling/dynamics.py`): the floor is a plane in camera metres at the
  person's own size (`Floor`, its normal up); gravity is along its down. Masses are per kg (Dumas 2007),
  so `PoseResult.dynamics` (`C.DYNAMICS_COLUMNS`) has forces in body weights and torques in N·m/kg about
  the joint angles of `C.STATE_COLUMNS` with their signs; the plots show N and N·m with the person's
  `mass_kg` when asked. The ground force is the floor's push on the body. Solver configurations are at
  `C.IK_BODY_M`: their root times the solver's scale is metres. Contacts are never judged from the
  Physical model's own poses (they would hold themselves).
- **Draw on copies.** The original frame is recorded and must not be modified.
