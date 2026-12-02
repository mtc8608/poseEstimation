# Brief: poseSandbox body-model fit vs. the literature — recommendations

Written 2026-12-01 from a literature review and a read of `main` at commit `431adaa`
(`lib/modeling/kinematics.py`, `constants.py`, `.claude/memory/calibration-plan.md`,
`fit-stall-plan.md`, `pose-correction-problems.md`). Nothing was run; no code was changed.

## How to use this brief (for Claude Code)

1. **Verify before acting.** Every claim about a paper has a source in the list at the end,
   with the section to read. Open each source and check the claim before relying on it.
   If a source does not say what this brief says, report it and drop that claim.
2. Claims are tagged:
   - **[S#]**: stated in source #.
   - **[repo]**: read from the code or the `.claude/memory/` files at the commit above.
     Check that it is still true, as other sessions edit these files.
   - **[unsourced]**: the reviewer's own reasoning or opinion. Treat it as a hypothesis.
3. Follow the repo's rules: no code before an approved plan (use the `plan` skill), stay on
   `main`, no commits unless asked, constants in `constants.py`, decisions recorded in
   `.claude/memory/`. Each recommendation below is a candidate for its own plan; none is approved.
4. Recommended order (opinion): R1 validation → R2 ground contact → R3 priors → R4 start
   from MediaPipe 3D → R5 frame selection → R6 twist → R7 limits.

---

## Where the repo stands relative to the literature

The repo does the same task as the papers: fit a person-specific kinematic skeleton
(segment lengths and joint limits) to pose keypoints, then run per-frame inverse
kinematics. It follows the single-camera variant.

**Already in line with the literature (keep):**
- **Scale and pose fitted jointly** over many frames (Levenberg–Marquardt with the poses
  eliminated by Schur complement) [repo]. Compare: the AddBiomechanics bilevel scaling,
  marker registration and IK [S3]; Cotton's end-to-end fit with per-subject scaling [S5].
  A 2026 preprint argues that scaling first and then running IK lets body proportions
  trade off against posture [S15].
- **Fit to 2D keypoints by reprojection**, not IK on lifted 3D points [repo]. Compare:
  Cotton [S5], OpenCap Monocular [S6], SKELify in HSMR [S8].
- **Typed height as a constraint** [repo]. OpenCap Monocular also assumes the person's
  height is known [S6].
- **Joint limits as the pose regulariser** [repo]. HSMR does the same with an
  exponential penalty, because SKEL has no pose prior [S8].
- **Swing-twist parameters for ball joints** [repo]. Recommended by Baerlocher & Boulic [S12].

---

## R1. Validate joint angles against marker-based ground truth (highest priority)

**Repo now** [repo]: evidence is reprojection rms on the takes the model was fitted
from (`calibration-plan.md` notes these are not independent), plus tape measurements.
There is no joint-angle error against a reference system.

**Literature**: results are reported as angle error against marker-based capture.
OpenCap Monocular reports 4.8° MAE over 18 rotational DOF [S6]. Cotton's upper-limb
study reports median RMSE of 2°–5° [S5b]. OpenCapBench provides a cohort for
benchmarking pose models through OpenSim joint angles [S7].

**Proposal** [unsourced]: before tuning priors, inertia or limits further, build an
offline evaluation. Run the existing pipeline (`fit` on calibration-like frames, then
`correct_take`) on a public dataset with video plus synchronised marker-based capture.
Report per-DOF MAE against the reference angles. Check `.claude/memory/open-datasets-shortlist.md`
first; confirm the OpenCap/OpenCapBench data licence and format from [S7] and [S6].

**Check**: a script outside the app; recordings are never written; report per-DOF MAE,
with forearm and shoulder twist reported separately (see R6).

---

## R2. Ground contact and a floor plane (requested for further exploration)

**Repo now** [repo]:
- The model has `heel` and `foot_index` sites on each foot, fitted to MediaPipe's heel
  and foot-index points.
- There is no floor, no contact detection, and no term on foot velocity or penetration.
- `calibration-plan.md` states: "camera tilt and body lean are inseparable from images
  alone"; the fit assumes the person is upright on average. The free root absorbs camera
  tilt.
- `coordinates.md`: MediaPipe world coordinates are hip-centred and give no translation.

**Literature**:
- **OpenCap Monocular** refines a monocular pose over the whole sequence. Its second
  stage adds terms that penalise heel and toe velocity during contact, the variance of
  heel/toe position over a continuous contact, and changes in the vertical position of
  heel and toe during contact, plus smoothness on joint velocity [S6]. Contact
  probabilities come from WHAM [S6]. Reported effect: pelvis drift after five sit-to-stands
  fell from 56.9 cm (computer vision + IK) to 4.9 cm, and translation error fell by 69%
  [S6]. Verify these numbers in [S6] §2.2.2 and Results.
- **WHAM** decodes foot-ground contact probability with the 3D motion and uses it to
  refine the global trajectory [S9]. It also notes that earlier global methods often
  assume a flat ground plane and produce foot sliding [S9].
- **PhysCap** detects foot contact with a network and imposes a zero-velocity constraint
  on feet in contact. Its stated limitations: occluded feet can be mispredicted as in
  contact, giving a wrong hard zero-velocity constraint; and it needs a calibrated floor
  plane [S10].
- **Rempe et al. 2020** estimate contact timings with a network, then run a physics-based
  trajectory optimisation, starting from 2D and 3D pose estimates [S11].
- **Sports2D** (cheapest precedent, no learning): a frame is a contact when a foot's
  horizontal image velocity is near zero (default 7 px/s); low-confidence points are
  dropped (0.3); a floor line is fitted through the contacts; the camera horizon angle is
  −arctan(slope) [S13]. 2D only: a line, not a plane.

**Why it matters here** [unsourced]: a floor plane fixed in camera coordinates gives
the vertical direction. That separates camera tilt from body lean (the limit noted in
`calibration-plan.md`), gives a reference for foot and pelvis height, and anchors the
root against drift in `PoseSolver` and `correct_take`. Trunk flexion and pelvic tilt stay
inseparable; the floor does not fix that.

**Proposed design** [unsourced]: options to plan, not decisions.

1. **Floor parameters.** One plane per take (static camera): unit normal `n` and offset
   `d` in camera coordinates, 3 parameters. Estimate it in the calibration fit as a shared
   parameter next to the lengths, using the same Schur structure. Calibration takes are
   mostly standing, so both feet are on the floor in most frames.
2. **Contact detection without learning**, as in Sports2D [S13]: a foot point is in
   contact when its image speed is below a threshold and its score is above
   `C.FIT_MIN_SCORE`, over a minimum number of consecutive frames. Add a model-side check
   (heel or toe within a few cm of the plane) once a plane exists. All thresholds are new
   constants, marked as assumptions.
3. **Terms**, robust (Huber) and weighted like the existing data terms:
   - (a) on-plane: `n·p + d ≈ 0` for heel and toe sites in contact;
   - (b) non-penetration, one-sided, every frame and every foot site: penalise `n·p + d < 0`;
   - (c) zero velocity during a contact run, like the OpenCap Monocular velocity and slide
     terms [S6]. Only in `correct_take` and in `PoseSolver`'s inertia, because the fit's
     frames are spread out and not consecutive.
4. **Live use** (`PoseSolver`): the plane is fixed for the session. Take it from the
   calibration take if the camera has not moved; otherwise estimate it from the first
   standing second of the stream. Contact terms enter as an extra mink task, like
   `InertiaTask`.
5. **Conditioning risk** [unsourced]: in a front view the feet barely spread in depth, so
   the plane's rotation about the left–right axis may be weakly determined. Heel-to-toe
   points help (they differ in depth). Check the plane's covariance from the closing
   matrix before trusting it.
6. **Contact misdetection risk**: as PhysCap reports [S10], wrong contacts give wrong
   constraints. Keep the terms soft, and log the contact share per take.

**Check** [unsourced]:
- Synthetic: known plane and poses projected with noise, plus contact runs → plane
  recovered, feet on it.
- On P001 calibration takes: plane normal vs the image's vertical lines (a door frame, if any).
- Squat and sit-to-stand takes: pelvis and foot drift with and without the terms, after
  `correct_take`.
- Contact share and the number of penetration frames, before and after.
- If R1 exists: angle MAE before and after.

---

## R3. Segment-length priors in MediaPipe-landmark space, not ANSUR anatomical space

**Repo now** [repo]: priors are ANSUR II ratios to shoulder-to-ankle length
(`posesandbox_ratio_references.csv`), with an unsourced 3% acromion-to-joint-centre shift
(`C.ACROMION_OFFSET_RATIO`). P001's fitted shoulder ratio is 0.237–0.249 against a prior
of 0.283 (`fit-stall-plan.md`). Before the stall fix, the wrong ratio turned the torso
in Rotating_001 (`pose-correction-problems.md`).

**Literature**:
- Leuthold et al. (BlazePose + optimisation, the closest published match to this repo)
  did not use ANSUR2, because BlazePose defines landmarks differently from ANSUR2, for
  example in pelvis width and femur length. They took initial ratios from videos of 11
  people in a neutral pose instead [S14].
- Pose-estimator joint centres differ systematically from marker-based ones, by about
  30–50 mm at the hip and knee [S16]. Measured for OpenPose, AlphaPose and DeepLabCut,
  not MediaPipe.

**Proposal** [unsourced]: build priors in MediaPipe-landmark space. Either use ratios
pooled from the repo's own accepted fits (P001, P003, P004, …), which has a
circularity risk, or keep ANSUR for limb lengths only and give shoulder width and hip
width wide, MediaPipe-based priors. Report how far each fitted length is from the prior,
in SDs, as `comparison` already does.

**Check**: refit P001/P003/P004 and compare lengths, rms and the Rotating_001 yaw error
(the measurements already in `pose-correction-problems.md`).

---

## R4. Start IK from MediaPipe's 3D world landmarks (fixes "arms behind the body")

**Repo now** [repo]: `_init_root` leaves the arms hanging. The first frame of
Squat_008/004/003 then falls into a minimum with the arm behind the body, and every
next frame starts from there (`pose-correction-problems.md`). Starting from the best of
five arms-forward poses fixed those takes. MediaPipe's depth is used only as a weak term
(SD 0.10 m).

**Literature**: single-camera 2D→3D has a flip ambiguity: several 3D poses, obtained by
flipping bones forwards or backwards, project to the same 2D keypoints [S17]. Published
pipelines avoid the wrong branch by starting from a learned 3D estimate: OpenCap
Monocular refines WHAM's output [S6]; HSMR and BioPose start from a network [S8][S18].

**Proposal** [unsourced]: at a solver start or reset, first solve IK with MediaPipe's
world landmarks as 3D targets (hip-centred, scaled to the model), then switch to the
reprojection task. This uses the learned estimate MediaPipe already gives, instead of
hand-made starts. Apply the same start in the fit's `_take_poses`.

**Check**: wrist-behind share and rms px on Squat_002/003/004/008/012 and Rotating_001,
against the arms-forward start already measured.

---

## R5. Frame selection for the length fit

**Repo now** [repo]: `read_take` picks `FIT_FRAMES` frames evenly in time, so the time
a pose is held sets its weight; this decided whether the fit stalled
(`pose-correction-problems.md`, "Frame selection", set aside by the user on 2026-12-01).

**Literature**: Leuthold et al. update bone ratios only when confidence is high. They
exclude limbs more than 50° out of the image plane, reject ratios more than 15% from
their starting values as outliers, and average left and right [S14].

**Proposal** [unsourced]: when this item is reopened, drop or down-weight frames whose
segment is strongly foreshortened, and balance poses across arm-position groups
(`_arms` already computes down/sideways/overhead).

---

## R6. Rotation about the bone's own axis is not observable; report it as such or add points

**Repo now** [repo]: forearm and neck twist are held at 0; the wrist absorbs forearm
rotation; shoulder twist jumps 26–34° between frames at the 95th percentile
(`calibration-plan.md`).

**Literature**: pose models mostly give joint centres, which are incomplete data for
computing joint angles about all anatomical axes [S2]. Fixes:
- OpenCap's LSTM "marker enhancer", which predicts 43 anatomical markers from 20 keypoints [S1][S2];
- SynthPose: fine-tuning a 2D detector to predict denser keypoints [S7];
- body-mesh vertices as markers (38 in OpenCap Monocular) [S6].

**Proposal** [unsourced]: short term, mark twist DOFs as not measured in plots and
exports. Longer term: a denser-keypoint model, as a new wrapper per `.claude/rules/code-reuse.md`,
or an enhancer. The enhancer needs 3D inputs and was trained on OpenCap's keypoint set;
check its inputs in [S1] and its licence before planning.

---

## R7. Joint limits: twist range that depends on swing; the cone near 180°

**Repo now** [repo]: one twist range per ball joint for every arm direction; the clamp
near 180° swing can send an overhead arm to the wrong side (`pose-correction-problems.md`,
actions 1 and 3).

**Literature**: Herda et al. measure shoulder limits as a quaternion field in which the
allowed twist depends on swing, and project invalid orientations onto the nearest valid
one [S19]. Baerlocher & Boulic discuss swing-twist boundaries [S12].

**Proposal** [unsourced]: plan the swing-dependent twist range and the behaviour near
180° together, as action 3 already suggests.

---

## Smaller notes
- Camera intrinsics: OpenCap Monocular takes iOS intrinsics from a device database [S6].
  The repo's own test found that 50–70° field of view moves lengths by ≤ 1.4 cm [repo].
  Low priority.
- Temporal handling (inertia + `correct_take`) is comparable to OpenCap Monocular's
  joint-velocity smoothness [S6] and Cotton's implicit trajectory [S5]. No change proposed.

---

## Sources (open each; check the claim against the section named)

| # | Source | URL | What to check |
|---|---|---|---|
| S1 | Falisse/Uhlrich et al., *Marker Data Enhancement for Markerless Motion Capture* (2024/25) | https://pmc.ncbi.nlm.nih.gov/articles/PMC11275905/ | LSTM enhancer, 20→43 markers; MAE 4.1° vs 9.6° (raw keypoints) vs 5.3° (original enhancer); training data 1176 subjects, 1433 h |
| S2 | Uhlrich et al., *OpenCap: Human movement dynamics from smartphone videos*, PLOS Comput Biol 2023 | https://pmc.ncbi.nlm.nih.gov/articles/PMC10586693/ | Pipeline: keypoints → enhancer → OpenSim Scale + IK; sparse-keypoint argument (also stated in https://pmc.ncbi.nlm.nih.gov/articles/PMC10974619/) |
| S3 | Werling et al., *AddBiomechanics*, PLOS ONE 2023 | https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0295152 | Bilevel optimisation of scaling, marker registration and IK |
| S4 | OpenSim docs, *How Inverse Kinematics Works* | https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim33/pages/53674149 | IK as a weighted least-squares problem over marker and coordinate errors |
| S5 | Cotton, *Differentiable Biomechanics Unlocks Opportunities for Markerless Motion Capture* (2024) | https://arxiv.org/abs/2402.17192 | End-to-end fit: implicit trajectory, MuJoCo FK, scaling, reprojection loss; method also summarised in https://arxiv.org/pdf/2505.13436 §7.2 |
| S5b | Unger, Cotton et al., *Differentiable Biomechanics for Markerless Motion Capture in Upper Limb Stroke Rehabilitation* (2024) | https://arxiv.org/abs/2411.14992 | Median RMSE 2°–5° for joint angles vs optical capture |
| S6 | Gilon, Miller, Uhlrich, *OpenCap Monocular* (2026) | https://arxiv.org/abs/2603.24733 (PDF https://arxiv.org/pdf/2603.24733); code github.com/utahmobl/opencap-monocular | §2.2.2 two-stage refinement and loss terms (foot velocity, slide, flat, smoothness), known height, contact from WHAM; §2.2.3 38 mesh-vertex markers; §2.2.4 OpenSim Scale + IK; results 4.8° MAE, drift 56.9 → 4.9 cm. These details came from a summary of the PDF: confirm exact definitions in the paper and the code |
| S7 | Gozlan et al., *OpenCapBench* (WACV 2025) | https://arxiv.org/abs/2406.09788 | Sparse-keypoint finding; SynthPose fine-tuning to denser keypoints; joint-angle errors halved; benchmark cohort |
| S8 | Xia et al., *Reconstructing Humans with a Biomechanically Accurate Skeleton* (HSMR, CVPR 2025) | https://arxiv.org/abs/2503.21751 | SKELify: 2D keypoint reprojection + shape prior + exponential joint-limit penalty; limits used as the pose prior |
| S9 | Shin et al., *WHAM* (CVPR 2024) | https://arxiv.org/abs/2312.07531 ; project https://wham.is.tue.mpg.de/ | Foot-ground contact probability; contact-aware trajectory refinement; foot sliding of earlier global methods |
| S10 | Shimada et al., *PhysCap* (SIGGRAPH Asia 2020) | https://arxiv.org/abs/2008.08880 | Contact detection network; zero-velocity constraint; Discussion: occluded feet mispredicted, needs a calibrated floor plane |
| S11 | Rempe et al., *Contact and Human Dynamics from Monocular Video* (2020) | https://arxiv.org/abs/2007.11678 | Contact timings from a network, then physics-based trajectory optimisation |
| S12 | Baerlocher & Boulic, *Parametrization and range of motion of the ball-and-socket joint* (2001) | https://infoscience.epfl.ch/record/100909 (DOI 10.1007/978-0-306-47002-8_16) | Advocates the swing-and-twist parameters; joint boundary representations |
| S13 | Sports2D v0.8.25 release notes (Pagnon) | https://zenodo.org/records/17595137 ; repo https://github.com/davidpagnon/Sports2D | Floor line from foot contacts (horizontal speed < 7 px/s, score > 0.3), horizon angle = −arctan(slope). Details came from a summary of the page: check them in the release notes and the code |
| S14 | Leuthold, Xiloyannis, Zimmermann, *Physics Informed Human Posture Estimation Based on 3D Landmarks from Monocular RGB-Videos* (2025) | https://arxiv.org/abs/2512.06783 | BlazePose input; bone-ratio Kalman filter (confidence threshold, 50° inclination exclusion, 15% outliers, left/right average); why ANSUR2 was not used; results 100.3 → 91.0 mm MPJPE. The paper's 16.6% angle-error figure does not match its own table (12.3° → 10.6°, about 14%) |
| S15 | *SmoCap* preprint (2026) | https://arxiv.org/abs/2605.20850 | Claim that scaling first and then IK trades proportions against posture. Preprint; validation not reviewed |
| S16 | Needham et al., *The accuracy of several pose estimation methods for 3D joint centre localisation*, Sci Rep 2021 | https://www.nature.com/articles/s41598-021-00212-x | Systematic hip/knee offsets of about 30–50 mm (OpenPose, AlphaPose, DeepLabCut; not MediaPipe) |
| S17 | *Enhancing 3D Human Pose Estimation with Bone Length Adjustment* (2024) | https://arxiv.org/abs/2410.20731 | Flip ambiguity: several 3D poses (bones flipped forwards/backwards) project to the same 2D keypoints |
| S18 | Koleini et al., *BioPose* (WACV 2025) | https://arxiv.org/abs/2501.07800 | Network mesh start; NeurIK regresses OpenSim scales and angles; 2D-informed refinement |
| S19 | Herda, Urtasun, Fua, Hanson, *Automatic determination of shoulder joint limits using quaternion field boundaries* (2003) | https://www.cs.utoronto.ca/~urtasun/publications/HerdaUHF03.pdf | Twist limit depends on swing; projection onto the valid set |

Background, not cited for a specific recommendation: Pose2Sim (Pagnon et al., Sensors 2021,
https://pmc.ncbi.nlm.nih.gov/articles/PMC8512754/); SKEL (Keller et al., TOG 2023,
https://skel.is.tue.mpg.de/).
