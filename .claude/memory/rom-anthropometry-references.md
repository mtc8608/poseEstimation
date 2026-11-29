---
name: rom-anthropometry-references
description: "How to use the ROM and segment-length reference pack (md + 1,122-row CSV): schema gotchas, values not to use, unreliable claims, missing coverage"
metadata:
  type: reference
---

`artifacts/posesandbox_rom_anthropometry_references.md` (narrative, per-joint appendix) and its counterpart `artifacts/posesandbox_anthropometry_rom_references.csv` (data). Compiled 2026-11-28 by research agents; only CDC and de Leva were spot-checked by that author. No value was re-checked against its source paper on 2026-11-29. No code uses them yet.

CSV: 1,122 rows (596 rom, 526 segment), 26 columns, one statistic per row, 48 source_ids; ANSUR II is about 31% of rows. Filter on value_type, sex, agent_joint, verified_from (table/full_text/secondary/abstract).

- Dedupe: 44 cross-agent repeats (ANSUR heights, Roaas inversion/eversion). `range_low/high` is overloaded; `age_group` is free text; `segment_length` mixes endpoints.
- Do not use: row 856 (SD 35.18, probable typo), row 128 (textbook flexion 90). Row 605 is a Beighton point, not degrees.
- ANSUR heights are floor-to-landmark, not lengths. Do not pool disagreeing sources. Clinical angles are not 3D landmark angles. CDC dataset-summary rows include children. Per-subject calibration beats norms. Mean+3SD limit is unsourced.
- `elbow_angle_deg` is unsigned with 180 = straight, so flexion = 180 - angle; hyperextension needs a signed frame.
- Doc errors: FAA listed as 10 rows, CSV has 20; md says M knee flexion 137.7 verified but CSV lacks it; knee hyperextension claimed covered at >=2 primary, appendix says no norm; knuckle and foot_index definitions contradict between sections; "35 independent studies" overstated.
- Missing: shoulder extension/adduction/horizontal primary norms, thoracic extension, tibial rotation, hip-joint-centre separation. Lead: Fleisig 2023 Table A-1. TODO: verify foot_index placement on lateral video.

Feeds [[kinematic-model-proposal]] Layer 2.
