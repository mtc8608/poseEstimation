---
name: fit-speed-plan
description: "Approved plan (2026-11-30): faster length fit by single-core savings, then helper processes; measurements and risk of local minima"
metadata:
  type: project
---

Status (2026-11-30): both stages coded, uncommitted; not tried in the window by the user yet. The user wants short checks (30 frames, 150 steps, P001 only), no long or exhaustive runs. Related: [[calibration-plan]], [[threaded-pipeline-plan]], [[always-use-main]].

As built, P001, 30 frames per take, 150 steps: 20.5 s before, 11.5 s with 1 process, 4.3 s with 12 (start-up included), lengths the same to 0.01 cm, rms 1.41%, worst 2.45% in all three. The 109 s fit at 300 frames and 1500 steps was not repeated. Live correction 5.96 to 3.57 ms per frame. Cancel, a killed helper, a crash of the window and a killed window leave no helper behind. Retries during a stage show the last length step's text.

## Context
A fit runs serially in one worker process. P001 (two takes, 300 frames each, 1500 steps) took 109 s: starting poses 67 s, length steps 33 s, retrying bad frames 3.5 s. The user wants both stages, single-core first.

**Base:** d4ab245 (centres of head and hands). The measurements below are from 0277685, the commit before. Nothing here may assume 22 sites or 20 lengths.

## Decided
- Same results within tolerance; shared code changes, so Live and Replay gain too.
- Pool keeps today's decisions: the chain from frame to frame stays sequential within a take.
- Worker becomes non-daemon. Helpers: a setting, default 12, only during a fit.
- Checks on P001 only.

## Stage 1: single core (`lib/modeling/kinematics.py`)
1. **One image task.** Replace `ReprojectionTask` and `DepthTask` by one task that computes the points and Jacobian once and stacks both residuals in the same order. Merge into `_SiteTask`; update the module docstring and `_Ik`. Measured with item 3: 1.3x on pose solving; poses differ by rounding (worst 0.4 mm).
2. **Analytic limit gradients.** One method of `Ball` gives the swing angles, twist and their derivatives to a right perturbation; `SwingTwistLimit` uses it. Guards: near zero twist denominator, and slopes over 100 are still skipped. Matches central differences to 3e-9. Measured: 1.3x alone, 2.5x with item 1.
   - `_limits` (Replay, whole take) uses the same derivatives for its own excess formula.
3. **Length Jacobian only on request, and vectorised.** `Body.points` returns d/d lengths only when asked; the sum over `_terms` becomes one matrix product with a mapping made in `__init__`. points with Jacobians: 189 to 38 µs.
4. **Pose prior.** Its SDs are computed once per `_Fit`; `frame_cost` uses a residual-only version. frame_cost 201 to 64 µs, frame_system 480 to 254 µs (with item 3), both bit-identical.

The vectorised length Jacobian, the cached SDs and `_limits` go beyond the three savings first named.

**Risk:** poses trapped in local minima react to tiny changes. From the torso start, 7 of 100 P001 frames ended in another minimum (4 worse, 3 better). In full fits: P003 identical to 0.01 cm; P001 lengths within 0.09 cm and its worst frame 2.7% instead of 7.6%, which crosses the 6% acceptance limit. That improvement is luck and could go the other way on other takes. Cause not established; zero-swing slopes were tested and are not it.

**Accept stage 1 (P001):** each length within 0.2 cm of the old code's, rms within 0.05 points, worst frame at most 0.5 points higher. Otherwise stop and report. Timings in the runs above were taken with other fits running, so the total gain is measured here.

## Stage 2: helper processes
**`lib/common/worker.py`**
- `spawn(target, daemon=True)`; `Worker` passes False. `atexit` calls `Worker.stop`, so a crash of the window does not hang on the worker. It must run before multiprocessing's own exit handler: check by test.
- `Helpers(n, factory, args)`: n daemon processes made with `spawn` by the worker. Each builds an object (`module:function`), then answers (method, arguments) messages. `stop()` ends them; they also end when their pipe closes. Errors come back as `WorkerError`.
- Settings: `spawn` passes `settings.snapshot()`. Check that in the worker this is the job's values.
- If n is 1, or a helper cannot start, the calls run inline in the worker: one code path, no second algorithm.

**`lib/modeling/kinematics.py`**
- Each helper holds its own `_Fit` built from the same takes, and an interleaved share of the frames.
- *Length step:* `normal` is split into shares: helpers receive x and damping, return their part of s and g, and keep their blocks; then they receive the step, try it on their own poses and return the cost; then accept or reject. The worker adds the parts and solves. Poses are fetched at the end of a stage. Only the sum order changes, so differences are rounding.
- *Starting poses:* the start from the torso is independent and is done for all frames first. The chain of a take, and each bad frame in `retry`, becomes a generator that yields solve jobs and gets poses; a scheduler hands jobs to free helpers and runs the takes' chains side by side. Raised-arm guesses of one arm go out together; the cheapest wins in today's order.
- `to_height` is also run in the helpers. The closing normal matrix and errors stay in the worker.
- `fit` starts the helpers and stops them in `finally`, so a cancelled fit leaves none. It yields progress as now.

**Constants, Settings, rule:** `FIT_PROCESSES = 12` with the fit values; field "Processes" in tab Fit (1 to 64), capped at `os.cpu_count()`. `.claude/rules/code-reuse.md`: add the helpers to the processes and loops it lists.

**Estimate:** forked prototypes scaled 6.3x (poses) and 4.7x (steps) at 12 processes; about 4x overall on the old code. Spawned start-up costs about 2 s or more. On top of stage 1 the gain is smaller, since start-up and the sequential chain weigh more: measure, then report.

## Order
1. Wait for the other changes; time the old code on P001 once, saving its result in the scratchpad.
2. Stage 1 items 4, 3, 1, 2. One P001 fit. Stop for approval.
3. Stage 2 worker and helpers, then length steps, then poses. One P001 fit. Stop for approval.
4. `.claude/memory/fit-speed-plan.md` with its line in `MEMORY.md`, after approval of this plan.

## Verification (brief)
- Stage 1: a quick numeric check of the new derivatives against central differences, and that `frame_cost` is unchanged; then the one P001 fit above, plus one P001 pose take corrected by `PoseSolver` for ms per frame.
- Stage 2: the P001 fit with 1 and 12 processes must agree to 0.01 cm (if rounding sends a trapped frame elsewhere, report it); cancelling mid-fit and closing the window leave no process behind (`pgrep`).
- Nothing in `recordings/` is written; no model is saved.
