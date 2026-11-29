---
name: brainstorm
description: Structured brainstorm lifecycle - explore an idea (feature, model, dataset, architecture) in dialogue, record the verdicts in the idea ledger, and grow adopted ideas into plan files. Use when asked to brainstorm/think through something, to "record that decision", or to turn a decided idea into a plan.
---

# Brainstorm, record, plan

One lifecycle, three stages. Enter at whichever stage the request names: a
brainstorm request starts at **Explore**; "record this" jumps to **Record**;
"make a plan for X" jumps to **Plan**. This skill
writes only ledger and plan files under `.claude/memory/`: never code.

## Stage 1: Explore

A dialogue, not a report. Present a small number of genuinely different options
with tradeoffs, take a position, and push back when an option conflicts with the
constraints below. Do not start implementing anything.

Ground the discussion before opining:
- In-repo structure: read the source; use `pattern-scout` for the closest
  existing pattern.
- Existing direction: read the relevant memory in full, and the `artifacts/`
  document it derives from; raise the gaps it records.
- External topics: web search, or the `deep-research` skill when the user wants
  depth.

Standing constraints:
- `.claude/rules/` hold.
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

Grow an **Adopted** entry with the `plan` skill: the plan links the ledger
entry, and the entry's `Next:` points at the plan file.
