---
name: fit-stall-plan
description: "Approved plan (2026-12-01): limits as a penalty in the length fit so that it does not stall, a mark for stalled fits, and a log in the fit's progress window"
metadata:
  type: project
---

Status (2026-12-01): coded and tested without the window being shown, uncommitted; the user's check, refit and Save of P001 are pending. Related: [[pose-correction-problems]], [[calibration-plan]], [[fit-speed-plan]].

# Fix the stall of the length fit

## Context
P001's saved model (version 8) is the literature scaled to 175 cm: the fit moved no length, yet reported `converged` and was accepted (2.52% rms). `_Share.attempt` clamps every frame's pose after a step that ignores the joint limits. With the arm overhead the clamp can drop it by 70 degrees, so every step raises the cost (TShirt, 300 frames, damping 1: -29 without the clamp, +123 with it), all are refused, and refusal counts as converged. Whether it happens depends on which frames are picked. The wrong shoulder ratio (0.2825 instead of about 0.247) then turns the torso in other takes (Rotating_001: 8.3 px instead of 3.0).

Findings and scratch results: `.claude/memory/pose-correction-problems.md`.

**Outcome:** the fit moves the lengths whichever frames are picked; if it cannot, it says so and the model is not used.

## Decided by the user
- Only the stall. Out: frame selection, joint-limit values, the clamp of an overhead arm, arm start, collisions, scale-free solving.
- Limits become a penalty in the fit's length steps, through functions shared with `correct_take`; one clamp at the end of each descent.
- A stalled fit is refused. Older models without the mark are unaffected.
- A note when the lengths are practically the literature's; it blocks nothing.

## Design

### 1. Shared limit penalty (`lib/modeling/kinematics.py`)
Next to `_limits`, which moves nowhere, two functions taken out of `_Run.cost` and `_Run.system`:
- `_limit_cost(body, q)`: sum of (excess / SD)², excess below 0 counting as 0.
- `_limit_rows(body, q, g)`: residual and Jacobian rows, in SDs, of the limits that count: beyond the limit, or within the margin and pushed outwards by the gradient `g`.

SD and margin stay `C.SMOOTH_SD_LIMIT_DEG` (1) and `C.SMOOTH_LIMIT_MARGIN_DEG` (0.5); only their comments change, as they now also serve the fit. `_Run` uses the two functions, and its results must stay bit-identical.

### 2. The fit (`lib/modeling/kinematics.py`)
- `_Fit.frame_cost` adds `_limit_cost`; `_Fit.frame_system` appends `_limit_rows`, zero for the lengths. Both inside the frame's weight, like the other terms.
- `_Share.attempt` no longer clamps; `_Share.poses` returns clamped poses, so each descent ends inside the limits. Retries, errors and `fit`'s closing matrix see clamped poses. The ±0.5 step clip stays.
- `_Share.solve` (mink) is unchanged; its poses are clamped, so their penalty is 0.
- Side effect, intended: limits held at the end also enter the closing matrix, so `sd_cm` changes slightly.

### 3. Telling a stall from convergence (`lib/modeling/kinematics.py`, `constants.py`)
- `_Fit.eliminated` also returns the poses' predicted decrease (sum of `ar @ solved[:, -1]`); `system` and `normal` pass it on. With the lengths' part, `_descend` gets the cost decrease that the step predicts.
- When all 8 tries are refused: converged if the first try (lowest damping) predicted less than `C.FIT_STALL_GAIN` of the cost, else **stalled** (converged false). New constant, 1e-3, an assumption, checked below against fits that work.
- `_descend` yields `stalled` as well; `_stage` stops on it unless a retry changed a pose, and returns it; `_fit_lengths` hands on the last stage's.
- `fit` writes `"stalled": bool` and `"literature_only": bool`. The latter: no length further than `C.FIT_LITERATURE_SD` prior SDs (0.1, an assumption) from the prior.

### 4. Use and display
- `lib/recordings/subjects.py`, `fit_problem`: first of all, `model.get("stalled")` gives "the fit stalled: the body lengths could not be improved". `usable_model` and the Live checkbox follow without change.
- `interface/tabs/subjects_tab.py`, `_fit_state`: "(stalled)" instead of "(stopped at the step limit)" when stalled; and "lengths are still the literature's" for `literature_only`. No new widgets.

### 5. Texts
Module docstring and docstrings of the changed functions; `.claude/memory/pose-correction-problems.md` (status) and `calibration-plan.md` (one line); `fit-stall-plan.md` with its line in `MEMORY.md`.

## Order
1. Write `fit-stall-plan.md` from this, indexed.
2. Scratch checks of the failure first (TShirt 300: lengths do not move, accepted).
3. Section 1, checked for bit-identical `correct_take` on a short pose take.
4. Section 2, checks below.
5. Sections 3 and 4, checks below.
6. Texts. Then stop: refitting and saving P001 is the user's, in the app.

Another session has uncommitted edits in `kinematics.py`, `subjects.py`, `subjects_tab.py` and `constants.py`: read again before each edit, edit in place, no commit, stay on `main`.

## Verification
Scripts in the scratchpad, `.venv/bin/python -B`; recordings are only read.
- **Derivatives:** the limit rows against central differences at random poses outside the limits, also overhead.
- **Stall:** TShirt and Shirtless at 30, 100 and 300 frames: the lengths move in all six, `stalled` false. Report ratio and cost of each. Expected from scratch: about 0.24 to 0.255. The spread that remains is reported and not tuned away.
- **No harm:** P003 and P004 (30 frames): each length within 0.2 cm of today's code, rms within 0.05 points. If not: stop and report.
- **Processes:** TShirt 30 frames with 1 and 12 processes agree to 0.01 cm.
- **Stall mark:** the old `attempt` put back in the scratch script gives `stalled` true at 300 frames, and `fit_problem` refuses it; the saved version 8, without the key, stays as it is. The predicted gain at refusal is printed for all fits that work, to check the 1e-3.
- **Effect:** Rotating_001 and Squat_008 with the new lengths (frame by frame): px, yaw error, wrist behind. Squat_008 is expected to stay wrong, its cause is the arm start.
- **Window:** `_fit_state` texts for the three cases, under Xvfb if a display is needed.
- **Time:** the 300-frame fit, before (10.6 s) and after.

## Risks
- Penalty poses may end slightly outside a limit and are then clamped without refitting the lengths: rms is reported after the clamp, so it would show.
- The cone near 180 degrees stays as it is. The penalty also has its steep edge there, so a frame can still sit in a wrong minimum (TShirt at 100 frames: 0.254, cost 123 against 106 to 110). Changing it is a separate decision.
- `FIT_STALL_GAIN` could refuse a good fit. The check above is the guard; if one falls near it, I stop and ask.

# Addition during the build: a log of the fit (user request, 2026-12-01)
The user wants more feedback while the fit runs: a scrolling list of lines in the progress window (not the terminal), with all of: takes and frames (frames picked of how many, image size, field of view, arms down/sideways/overhead); each length step (cost, change in percent, damping, refused tries, largest length change); bad frames and retries, stage changes; lengths at the end of each stage against the literature, and the result.
- `_Fit` collects lines; `fit` yields (fraction, text, lines). `Worker.run` must pass all lines on, as it otherwise keeps only the newest progress. `Take` gets the number of frames it was picked from.
- `FitWindow` shows them; other windows are unchanged.

# As built (2026-12-01), where it differs
- **Per-frame steps** (user decision during the build): the penalty alone left 5 of 18 P001 fits marked as stalled; in two of them one overhead frame vetoed every step at any damping. `_Share._moved`: a frame whose cost would rise more than `C.FIT_STEP_RISE` times takes the share (`C.FIT_STEP_SHARES`: 1, 1/4, 0) of its own step that costs least. Only in the length steps. The 10 P001 fits then tried (1 to 4 takes, 30 to 300 frames) converged, none stalled.
- `_limit_rows` adds each counted limit's gradient before judging the next, as the old loop did; without that `correct_take` was off by 0.02 mm.
- The stall mark compares with the decrease that the first try (lowest damping) predicts; 1e-3 was also crossed (0.13 to 0.2%) by fits that were fine, before per-frame steps. Not seen since, but the threshold is an assumption.
- Log: 10 rows in the fit's window, scrolled; a fit gives about 100 to 900 lines.
- Accepted deviation (user): P004 moves up to 0.36 cm. The old fit had not arrived; the new descent ends at the same lengths from four different starts. Frame 21 at 30 frames sits with its left arm behind (action 2).

Results, P001: ratio 0.237 to 0.249 in all ten fits (literature 0.283). Refit of TShirt 300: 0.2483; of all four takes at 30 frames: 0.2367. Rotating_001, frame by frame: 8.3 px and 33 degrees yaw error with version 8, 3.1 px and 8 degrees, 3.3 px and 4 degrees with these. Squat_008 unchanged (action 2).
Some errors rose against the penalty alone (TShirt 300: rms 1.49 to 1.61%, worst frame 2.82 to 3.59%). Time: TShirt 300 10.6 s before (the stalled fit) and 24 to 26 s now; Shirtless 300 up to 86 s, TShirt and Shirtless together 20 s.
