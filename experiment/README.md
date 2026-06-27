# experiment/ — offline replication acquisition (Stage C)

PsychoPy/exptools2 experiment that plays the HCP 7T movie files while recording
binocular EyeLink — the offline replication that produces the calibrated normative
reference (Stage C; see `docs/PLAN.md`). This is the acquisition code that ran on the
stimulus PC; it is kept as-is and is not part of the installable `hcpet` package (it is
excluded from linting/type-checking).

Run:

```bash
python main.py <subject> <run>
```

- Geometry/EyeLink/movie config is in `settings.yml` (the offline rig: 1920×1080,
  69 cm wide, 165 cm distant; HV13 calibration).
- `movs/` holds the 8 HCP movie mp4s (~11 GB) at runtime — **gitignored**.
- The recorded raw data (the original `eyetracking_experiment/data/`) is re-homed under
  `data/raw/offline/` for analysis.

`session.py` writes exptools2 MSG markers (`start_type-stim_trial-N_phase-M`, the MRI
`t` pulse) into the EyeLink stream; Stage C uses the `phase-1` movie onset for alignment.
