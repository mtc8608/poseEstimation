---
name: plan
description: Enter plan mode to research and design an implementation before any code is written. Use when asked to plan a change, to "make a plan for X", or when work is non-trivial enough to design first. Produces a reviewable plan and, once approved, implements it; a .claude/memory/<topic>-plan.md only when the user asks for one.
---

# Plan

Enter plan mode and design before touching code. This skill writes no code and
creates no files while planning; once the plan is approved, it is implemented.
It is saved as a memory file only when the user asks.

## Procedure

1. **Enter plan mode immediately**: call `EnterPlanMode`. No edits, no file
   creation, no builds while planning.
2. **Checkpoints**: run the intent, direction and decision checks of the user's
   global CLAUDE.md at their points below. In those questions never reference
   "the plan" (the user cannot see it until `ExitPlanMode`); describe the
   approach itself.
3. **Intent check first, then research to implement-from-this depth.** Read the relevant source directly;
   use `pattern-scout` for the closest existing pattern. Read the memories the
   topic touches and the `artifacts/` documents behind them; raise the gaps they
   record.
4. **Direction check** as soon as an approach sketch exists.
5. **Respect the rules** in `.claude/rules/`. Flag any conflict as a problem to
   solve in the plan.
6. **Decision checks, then present via `ExitPlanMode`**: goal; the decisions and their tradeoffs (take a position); the
   design at file/function detail; implementation order.
7. **On approval, implement it.** Do not ask whether to persist the plan.
8. **Memory only on request**: write `.claude/memory/<topic>-plan.md` (memory
   frontmatter `type: project`; goal, decisions made, design, open decisions,
   implementation order, so a session months later can execute from it) and its
   one-line pointer in `.claude/memory/MEMORY.md` only when the user asks for it.
