---
name: explain-in-full-sentences
description: "Explanations in full sentences, not fragments or arrow lists; answer what a thing is and why it is used, not only how the code wires it"
metadata:
  type: feedback
---

Write explanations in full sentences, never as terse fragments, arrows or note-style lists. When asked what something is, say what it is and why one would use it, before (or instead of) how the code implements it.

**Why:** on 2026-12-06 the user asked to explain the Train tab's Network and Training cards; Claude answered with compressed fragments about the code's wiring (layers, shapes, constants). The user objected that they keep asking for full sentences, and that they asked "why" but got "how" (e.g. TCN, GRU and ST-GCN were never explained as concepts).

**How to apply:** for any explanation, start with the concept and its purpose in plain prose (what problem it solves, when to choose it, what it costs); add implementation details only where they change that answer. Bullet lists are fine if each bullet is a complete sentence. Technical shorthand for a senior engineer still applies; it is the fragmentary style and the missing "why" that are unwanted.
