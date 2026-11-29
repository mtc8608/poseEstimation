---
name: plan
description: Enter plan mode to research and design an implementation before any code is written. Use when asked to plan a change, to "make a plan for X", or when work is non-trivial enough to design first. Produces a reviewable plan and, once approved, a .claude/memory/<topic>-plan.md.
---

# Plan

Enter plan mode and design before touching code. This skill writes no code and
creates no files while planning; it may persist an approved plan as a memory
file at the end.

## Procedure

1. **Enter plan mode immediately**: call `EnterPlanMode`. No edits, no file
   creation, no builds while planning.
2. **Intent check**: before researching, restate the request via
   `AskUserQuestion` ("You asked X. I read that as Y, right?") and wait for the
   confirm. Skip only when the request is fully literal.
3. **Research to implement-from-this depth.** Read the relevant source directly;
   use `pattern-scout` for the closest existing pattern. Read the memories the
   topic touches and the `artifacts/` documents behind them; raise the gaps they
   record.
4. **Direction check**: as soon as an approach sketch exists, confirm it via
   `AskUserQuestion` before designing further: "I'm thinking of doing it via A
   (two sentences), keep going?" Re-ask if later research forces a pivot.
   Never reference "the plan" in these questions (the user cannot see it until
   `ExitPlanMode`); describe the approach itself.
5. **Respect the rules** in `.claude/rules/`: fixed values in `constants.py`
   only, coordinate conventions, the CSV contract, logic in `lib/`. Flag
   any conflict as a problem to solve in the plan.
6. **Decision checks, then present via `ExitPlanMode`**: before finalizing,
   enumerate EVERY decision the request did not pin down (naming, data shape,
   file location, defaults, edge cases) and ask via `AskUserQuestion`, batched
   up to 4 per round. Do not self-filter to what looks like a "genuine fork".
   Then present: goal; the decisions and their tradeoffs (take a position); the
   design at file/function detail; implementation order.
7. **On approval, if the plan is worth persisting**, write
   `.claude/memory/<topic>-plan.md`: memory frontmatter (`type: project`), goal,
   decisions already made, design, open decisions, implementation order. Quality
   bar: a session months later that never saw this discussion can execute from
   it.
8. **Index**: add the one-line pointer to `.claude/memory/MEMORY.md`. Never write
   to the harness auto-memory.
