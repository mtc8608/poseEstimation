---
paths:
  - "**/*.py"
---

# Constants (single config surface)

Every fixed value lives in `constants.py`, imported as `import constants as C`.
Nothing in `constants.py` does any work; the `lib/` modules and
`interface/user_interface.py` import from it.

- **What belongs there**: model paths, folders, joint lists, edges, thresholds,
  model options, colours, camera and UI defaults, plot settings, video settings,
  CSV columns. Put a new one in the matching `# region`, with a comment giving
  its meaning and unit.
- **No hard-coded tunables** in the other files. Use a `C.NAME` default argument
  or a direct reference.
- **Overrides**: only the Settings window (`settings.py`) overrides a value. Do not add a
  second mechanism (env var, module global, config file).
- **Paths** are built from `C.PROJECT_DIR`, never from the working directory.
- **Joint lists**: the position in `MP_JOINT_NAMES` / `MN_JOINT_NAMES` IS the
  model's landmark index. Never reorder them. Look indices up by name, as
  `ARM_JOINT_IDX` does.
- **Colours**: `COLOUR_*` are OpenCV BGR tuples; `PLOT_COLOUR_*` are RGB hex for
  matplotlib and Tk. The left and right pairs must stay visually matched.
