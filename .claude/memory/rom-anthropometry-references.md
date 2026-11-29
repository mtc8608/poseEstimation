---
name: rom-anthropometry-references
description: "Traps in the ROM and segment-length reference pack (md + CSV): rows not to use, schema gotchas, errors in the md"
metadata:
  type: reference
---

Pack: `artifacts/posesandbox_rom_anthropometry_references.md` (read its caveats and gaps first) and `artifacts/posesandbox_anthropometry_rom_references.csv`. Compiled by agents 2026-11-28; only CDC and de Leva were spot-checked. No code uses it yet.

- Do not use: row_id 856 (SD 35.18, probable typo), 128 (flexion 90). 605 and 606 are Beighton points, not degrees.
- Schema: `range_low`/`range_high` is overloaded, `age_group` is free text, segment lengths mix endpoints, and ANSUR heights and Roaas inversion/eversion repeat across agents (dedupe).
- Errors in the md: FAA has 20 CSV rows, not 10; "M knee flexion 137.7" is not in the CSV; knee hyperextension is claimed as covered but the appendix has no norm; knuckle and foot_index definitions contradict between sections; "35 independent studies" is overstated.
