---
name: joint-limits-plan
description: "Plan and result (2026-12-01) of the joint limits: sourced ranges for trunk and neck taken; overhead cone, twist, elbow and wrist tried and not taken"
metadata:
  type: project
---

Status (2026-12-01): coded after "go ahead" from the user, so without a plan review; uncommitted. Step 2 of [[calibration-model-update-plan]], actions 1 (left over) and 3 of [[pose-correction-problems]]. Measured with [[regression-script-plan]] after [[arm-start-plan]].

# Plan
Finite, sourced ranges where `C.KIN_LIMITS_DEG` had none; each other change (overhead cone, twist that widens with the swing, tighter elbow and wrist) behind a switch in a scratch copy, kept only if the correction and the length fit agree that it is a gain.

# Taken (`C.KIN_LIMITS_DEG`, only constants changed)
- Trunk -47 to 110 (was no limit backwards), sideways +-47; neck -83 to 69, sideways +-65. Sources in the constants; neck and trunk sideways are not in the reference pack. Read from tables by a web fetch (the two neck papers verbatim; Rezaei 2025 text). The trunk values are means, so a person can exceed them; lateral neck is half of a both-sides sum.
- The corrected poses used to reach trunk -85 and neck -119; now they stop at -47 and -83. Checked: all corrected poses of 42 takes inside, frame by frame and whole.
- Correction: unchanged (px 3.68 to 3.69); one take marked, Pull_001 (yaw p95 11.0 to 13.8). Fit cost: P001 all 366.5 to 363.3, 123614 101.6 to 96.3, P004 87.6 to 86.0, TShirt 110.3 to 110.1, the others the same. With it the fit of all four takes has a worst frame of 3.46% (2.94), marked worse; limit of acceptance 6.

# Tried and not taken
- **Overhead cap** (every direction allowed within 5 to 40 degrees of vertical, so a small turn does not drop the arm): helps the fit at 100 frames (Shirtless 109 to 96-98, TShirt 108.7 to 101.3 at 20 degrees), but a TShirt fit stalls at 5 and 15 degrees, and in the correction TShirt_001's right wrist is behind in 13% of frames at 20. So the cone near 180 degrees stays, with the stall it caused still prevented by [[fit-stall-plan]].
- **Twist range that widens overhead** (from 120, 90 or 150 degrees): at 120 a TShirt fit ends 13 higher and does not converge; at 90 LeanForward and Squat_016 get worse. No numeric source for a range that depends on the swing (Herda has none; Wang 1998 not found).
- **Elbow -10 or -18** (now -22): 9 and 7 takes worse, 6 and 5 better. Since the arm fix the elbow is at its limit in under 2% of frames, so there is nothing to gain.
- **Wrist -66 to 74:** 6 worse, 3 better. The wrist takes up the forearm's rotation.
- **Shoulder adduction, cross-body:** no readable source; still unlimited (the pages of Fleisig's supplement and two others were blocked).

# Left open
- The limits that are most used now: hip twist low 6.8%, ankle inversion 6.4 and 4.1%, shoulder twist 3.6%, hip swing 2.8% of frames. Feet and hip twist were not part of this.
