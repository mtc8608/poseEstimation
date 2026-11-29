---
name: always-use-main
description: "Always work and commit on main; never create a branch unless the user explicitly instructs it"
metadata:
  type: feedback
---

Always work and commit directly on `main`. Never create a branch unless the user explicitly tells you to.

**Why:** on 2026-11-29 the user asked for a commit and Claude created the branch `model-selector` on its own, following the default "if on the default branch, branch first". The user rejected that and had the branch removed.

**How to apply:** this overrides any default, skill or tool instruction to branch first or use a worktree. If the checkout is on another branch, say so and ask before committing. This is about where commits go; commit and push still only when the user asks.
