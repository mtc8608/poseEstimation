# poseSandbox — kinematic body model: design context for Claude Code

Context handoff from a claude.ai discussion (Nov 2026). Goal: turn the poseSandbox landmark output into a movable body model of Manu (no head) that preserves limb lengths and only allows physiological rotations.

Provenance convention used below:
- **[sourced]** — verified against the linked docs during the discussion.
- **[unverified]** — general knowledge / Claude's estimate; check before relying on it.

---

## 1. Problem statement

Inputs available:
- Per-frame 3D landmarks from poseSandbox (MediaPipe PoseLandmarker; MoveNet also in the sandbox). Head excluded.
- Joint ranges of motion (ROM) and rotation limits (values to be supplied separately; see `claude/posesandbox_rom_anthropometry_references.md` in the project).

Wanted: a mathematical model whose inputs are joint angle changes, rotations or (later) muscle contractions, and whose output is a posed skeleton with:
- constant bone lengths
- only physiologically reachable joint configurations

Answer to "is this an ODE?":
- **Angle/rotation inputs → kinematic model.** Pure matrix algebra (rigid transforms). No ODE.
- **Muscle-contraction inputs → dynamic model.** ODE system, built on top of the kinematic model.

---

## 2. Three-layer architecture

### Layer 1 — skeleton as a kinematic tree of rigid transforms (no ODE)
- Tree rooted at the pelvis: pelvis → spine → shoulder → elbow → wrist; pelvis → hip → knee → ankle.
- Each joint *i* has a fixed offset from its parent (measured bone vector) and a rotation Rᵢ(qᵢ).
- Forward kinematics: `Tᵢ = T_parent(i) · Trans(oᵢ) · Rᵢ(qᵢ)`, with Tᵢ ∈ SE(3) as 4×4 homogeneous matrices.
- Bone lengths are constants of the model and only rotations vary, so length preservation holds by construction. It never needs enforcing as a constraint.
- Full pose = generalized coordinate vector **q**, roughly 30–40 DOF without the head [unverified estimate]. Root has a free 6-DOF transform.

### Layer 2 — joint types and ROM (constraints on q)
- Hinge (elbow, knee, finger IPs): 1 DOF, box limit `q_min ≤ q ≤ q_max`.
- Universal/condyloid (wrist, ankle): 2 DOF.
- Ball (shoulder, hip): 3 DOF. Don't use Euler-angle boxes: they gimbal-lock and the real limits are coupled. Use a swing–twist decomposition with a cone/elliptical swing limit plus a twist interval.
- The shoulder is really scapulothoracic + glenohumeral. A single ball joint gives wrong ROM at large elevation [unverified, standard biomechanics].
- Enforcement options: clamp, project onto feasible set, or soft penalties when optimizing.

### Layer 3 — muscle-driven dynamics (the ODE; deferred)
- Activation dynamics: `ȧ = (u − a)/τ` (first-order, excitation u → activation a).
- Contraction dynamics: Hill-type force `F(a, ℓ_m, ℓ̇_m)`; fibre length is an ODE state.
- Muscle → joint torque: `τ = R(q)ᵀ F`, moment arms `R = ∂ℓ_musculotendon/∂q`.
- Multibody dynamics: `M(q)q̈ + C(q,q̇)q̇ + G(q) = τ_muscle + τ_passive(q)`. Passive/ligament torques implement ROM physically.
- State (q, q̇, a, ℓ_m) is a stiff ODE system. It has the same structure as Manu's ICUTwin coupled-ODE work, and fitting segment/muscle parameters is the same kind of inverse problem.

Focus now is **Layers 1–2**.

---

## 3. Layers 1–2 pipeline (step by step)

```
1  MediaPipe world landmarks         (input)
2  Skeleton tree + bone lengths      (once per person)
3  Joint models + ROM                (once per person)
4a Inverse kinematics: landmarks → q(t)   (every frame)   ─┐
4b User command: Δq or target point       (every command) ─┤
5  Project q onto ROM                     (every frame/command)
6  Forward kinematics                     (every frame/command)
7  Posed skeleton: render, record, compare
```

### Step 1 — input
- Use MediaPipe **world** landmarks, not normalized image landmarks. MediaPipe outputs both [sourced: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker].
- World landmarks are 3D in metres with origin near the hips [unverified detail; check docs].
- Expect bone lengths to vary per frame in raw landmarks [unverified, but almost certain]. Step 2 exists to fix this.

### Step 2 — skeleton tree + bone lengths (once)
- Define a parent array over the landmark indices used.
- Robust length per bone: `Lᵢ = median_t ‖p_child(t) − p_parent(t)‖`. Optionally symmetrize L/R.
- Choose a rest pose (e.g. a T-pose frame). Store each bone's unit direction dᵢ in its parent frame. Bone vector `bᵢ = Lᵢ dᵢ`.

### Step 3 — joint models + ROM
All rotations R ∈ SO(3) (`RᵀR = I`, `det R = 1`).
- Hinge: rotation by angle θ about axis a, via Rodrigues: `R = I + sinθ [a]× + (1 − cosθ)[a]×²`. ROM: `θ ∈ [θ_min, θ_max]`.
- Universal: two stacked hinges, each with a box.
- Ball: exponential map `R = exp([ω]×)`, ω ∈ ℝ³, or a unit quaternion. Never Euler angles.
- Ball-joint ROM via swing–twist: `q = q_swing ⊗ q_twist`, where twist is about the bone axis.
  - Swing angle ≤ cone half-angle (direction-dependent, i.e. elliptical cone).
  - Twist ∈ [τ_min, τ_max].
  - This captures coupled limits (e.g. shoulder) that Euler boxes cannot.

### Step 4a — inverse kinematics (fit q to landmarks, each frame)
Objective:
```
min_q  Σⱼ wⱼ ‖FKⱼ(q) − yⱼ‖²  +  μ ‖q − q_{t−1}‖²
```
- yⱼ: observed landmark j. wⱼ: weight from landmark visibility/presence.
- μ term: temporal smoothing; also resolves unobservable DOFs (see §5).

Analytic Jacobian. For a revolute axis aₖ through point oₖ:
```
∂pⱼ/∂θₖ = aₖ × (pⱼ − oₖ)   if j is downstream of k in the tree, else 0
```
Damped least squares (Levenberg–Marquardt-style) update:
```
Δq = (Jᵀ W J + λ I)⁻¹ Jᵀ W r,   r = y − FK(q)
```
- Ball joints: update on the group, `R ← exp([δω]×) R`, not by adding to angles.
- After each update: project onto ROM (step 5).
- Warm-start each frame from the previous solution.
- Two-joint chains (shoulder–elbow–wrist) have a closed form, but the swivel angle about the shoulder–wrist axis isn't determined by endpoints alone [unverified, standard robotics].
- Library option: mink solves this as a QP with joint limits (see §4).

### Step 4b — user command
- Joint space: `q ← q + Δq` (e.g. "rotate elbow 20°").
- Task space: "put wrist at point X", solved with the step-4a IK machinery.

### Step 5 — projection onto ROM
- Hinges: clamp to box.
- Ball joints: decompose into swing/twist, clamp each, recompose.

### Step 6 — forward kinematics
- Root: free 6-DOF transform.
- `Tᵢ = T_parent(i) · Trans(oᵢ) · Rᵢ(qᵢ)`; one O(n) pass down the tree.
- Segment positions = translation part of each Tᵢ; child endpoint = `Tᵢ · bᵢ`.
- This is the entire model. Everything else exists to fit or constrain q.

### Step 7 — output
Render, record (poseSandbox already writes CSV/mp4), compare fitted vs observed landmarks.

---

## 4. Build vs reuse

### Route A — DIY in NumPy/SciPy (best for understanding)
- Write steps 2–6 yourself. Estimated a few hundred lines [unverified estimate].
- `scipy.spatial.transform.Rotation` handles rotation algebra: quaternions, rotation matrices, rotation vectors, MRPs, Euler; composition, inversion, application to vectors [sourced].
- pytransform3d for debugging conventions and plotting frames. It prioritizes readability/debugging over speed [sourced].

### Route B — MuJoCo + mink (recommended for full body)
- You write: one MJCF file (bone lengths as body offsets, joints, ranges) + glue code from landmarks.
- MuJoCo provides: FK, Jacobians, limits. Joint types hinge, slide, ball, free with configurable limits [sourced]. Layer-3 dynamics/actuators come later in the same engine.
- mink provides step 4a: differential IK posed as a QP per step, with joint position/velocity limits [sourced].
- Caveat: MuJoCo ball-joint `range` is believed to be a single cone angle [unverified]. Elliptical swing cone + separate twist needs custom code or a split into three hinges.

### Route C — Pinocchio
- Same role as MuJoCo minus the physics engine. FK, forward/inverse dynamics, all with analytical derivatives; loads URDF/SDF/MJCF/SRDF [sourced].
- Prefer if analytic derivatives are wanted for calibration (ties to Manu's NN-guided calibration work).

### Route D — OpenSim (anatomical, pre-scaled model)
- Rajagopal full-body model: 37 DOF, Hill-type models for 80 lower-limb muscle-tendon units, 17 torque actuators for the upper body [sourced].
- Pose2Sim chains pose estimation → OpenSim scaling → IK [sourced]. Built around multiple calibrated cameras, not a single webcam.
- MyoConverter converts OpenSim models to MuJoCo, bridging Routes B and D [sourced via MuJoCo README].

### Not recommended — SMPL-X
- Mesh body model; pose params = per-joint 3D rotation relative to parent [sourced].
- No physiological ROM.
- Licence: non-commercial scientific research only [sourced]. Problematic for medtech.

### Suggested order
1. Route A for one arm chain (shoulder–elbow–wrist) inside poseSandbox, to make the maths concrete.
2. Then full body in MuJoCo + mink.

---

## 5. Known limitation: unobservable twist

- Two points per bone don't determine rotation about that bone's own axis (humeral axial rotation, forearm pronation/supination, tibial rotation).
- Fix: a third landmark per segment. Hand index/pinky/thumb for the forearm; heel/foot-index for the shank. These are in the MediaPipe 33-point model; indices 17–22 (hand) and 29–32 (foot) are from memory [unverified].
- Without them, the IK regularizer (μ term), not the data, decides the twist.

---

## 6. Open items

- Step 4a was about to get a deeper walkthrough when the chat was interrupted. The content in §3 step 4a is what had been covered.
- ROM/anthropometry values: see project doc `claude/posesandbox_rom_anthropometry_references.md`.
- Next concrete task offered: implement Route A arm chain against existing poseSandbox code (`pose_lib.py`, `constants.py`, `interface/user_interface.py`).

---

## 7. Links

- MediaPipe Pose Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- SciPy Rotation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html
- pytransform3d: https://github.com/dfki-ric/pytransform3d
- MuJoCo: https://github.com/google-deepmind/mujoco
- mink: https://github.com/kevinzakka/mink (docs: https://kevinzakka.github.io/mink)
- Pinocchio: https://github.com/stack-of-tasks/pinocchio
- OpenSim core: https://github.com/opensim-org/opensim-core
- Rajagopal full-body model: https://simtk.org/home/full_body
- Pose2Sim: https://github.com/perfanalytics/pose2sim
- MyoConverter: https://github.com/MyoHub/myoconverter
