---
name: brainstorm
description: Structured brainstorm lifecycle - explore an idea (feature, model, dataset, architecture) in dialogue, record the verdicts in the idea ledger, and grow adopted ideas into plan files. Use when asked to brainstorm/think through something, to "record that decision", or to turn a decided idea into a plan.
---

# Brainstorm, record, plan

One lifecycle, three stages. Enter at whichever stage the request names: a
brainstorm request starts at **Explore**; "record this" jumps to **Record**;
"make a plan for X" jumps to **Plan** (or use the `plan` skill). This skill
writes only ledger and plan files under `.claude/memory/`: never code, and never
the harness auto-memory.

## Stage 1: Explore

A dialogue, not a report. Present a small number of genuinely different options
with tradeoffs, take a position, and push back when an option conflicts with the
constraints below. Do not start implementing anything.

Ground the discussion before opining:
- In-repo structure: read the source; use `pattern-scout` for the closest
  existing pattern.
- Existing direction: read the relevant memory in full, and the `artifacts/`
  document it derives from. [[kinematic-model-proposal]], [[candidate-pose-models]],
  [[open-datasets-shortlist]] and [[rom-anthropometry-references]] record design
  direction, known gaps and unreliable values; raise those gaps.
- External topics: web search, or the `deep-research` skill when the user wants
  depth.

Standing constraints:
- Fixed values live in `constants.py` only (`.claude/rules/constants.md`).
- Coordinate and recording conventions hold (`.claude/rules/coordinates.md`,
  `.claude/rules/recording-csv.md`).
- Download nothing (models, datasets) and build nothing unless asked.

Close the stage explicitly: list the verdicts reached and ask which to record.
Never write to the ledger silently.

## Stage 2: Record

Verdicts live in `.claude/memory/idea-ledger.md` (create it if absent, with
memory frontmatter, `type: project`) under three sections: **Adopted** (awaiting
plan or implementation), **Parked** (record what would unpark it), **Rejected**
(record why, so it is not re-litigated).

Entry template (absolute dates):

```markdown
- **<Title> (<YYYY-MM-DD>)**
  Context: <one line: what prompted the idea>
  Verdict: <what was decided and the deciding argument>
  Next: <plan file to write / implement directly / trigger condition / "none">
```

- Merge a verdict that supersedes or extends an entry; move an entry when its
  section changes.
- Add or refresh the ledger's line in `.claude/memory/MEMORY.md`.

## Stage 3: Plan

Grow an **Adopted** entry into `.claude/memory/<topic>-plan.md`: memory
frontmatter (`type: project`), goal, decisions already made (link the ledger
entry), design at implement-from-this detail, open decisions, implementation
order.

Quality bar: a session months later that never saw the discussion can execute
from it, so it carries the intent and the judgment calls.

After writing: add the plan's line to `MEMORY.md` and point the ledger entry's
`Next:` at the plan file.
