# Plan: gaze data access API (`hcpet.access`) — PROPOSAL

*Drafted 2026-08-20 on restart; modeled on the lab's `aot_access` (AOT-Spinoza/aot_access,
import `AOTaccess`), adapted to gaze traces. Status: proposal for PI review — nothing built yet.*

## Goal

One obvious way for anyone (lab first, external users at release) to get a subject's gaze for
a movie without knowing the pipeline: no `data/generated/salvage_ap/traces/` paths, no
"which tier is this subject" bookkeeping, no unit/sign guessing. The API *is* the decision
cascade: it hands you the best available trace with `source`/`quality` attached, and it
refuses to fabricate (missing raises — never a silent center-bias fill, per `PLAN.md` Stage D).

## The storage contract comes first

`aot_access`'s real strength is that accessors resolve *named stores + filename templates*,
not code-embedded paths. For us that store should be the **released BEP020 derivative** —
which is already an open Stage-B item (`to_bids_physio` in `src/hcpet/gaze.py` has no callers).
So Phase 1 of this plan *is* that open item; the accessor then reads only the derivative:

```
data/derivatives/hcpet-gaze/
├── dataset_description.json                     # + pipeline version, model hash, QA thresholds
├── coverage.tsv                                 # subject x movie x source x quality (the manifest
│                                                #   discovery reads — filesystem truth, one file)
├── sub-<id>/func/
│   ├── sub-<id>_task-movie<N>_recording-eyelink1000_physio.tsv.gz    # 1 kHz cleaned (A subjects)
│   ├── sub-<id>_task-movie<N>_recording-gaze1Hz_physio.tsv.gz       # canonical TR grid, any source:
│   │     # tr, time_s, gaze_x_dva, gaze_y_dva, confidence, source, quality, segment (+pupil, events)
│   └── *_physio.json sidecars (units, +y-up, geometry provenance)
└── task-movie<N>_desc-normative_physio.tsv.gz   # offline C̄ + dispersion (reference derivative)
```

Interim (before the derivative exists / for internal-only layers): a `MANIFEST.yaml` of path
templates mapping the same API onto today's `data/generated/{eyelink_traces,salvage_ap/traces,
cbar}` — the AOT manifest-driven pattern, so the API is stable while storage migrates.

## API sketch (three tiers, the `AOTSubject` shape)

```python
from hcpet.access import discovery, GazeSubject, GazeGroup, Movie

discovery.subjects()                        # all covered subjects (ints)
discovery.subjects(source="deepmreye", trusted=True)
discovery.runs(100610)                      # (movie, source, quality) rows that exist
discovery.coverage()                        # the full polars coverage table

s = GazeSubject(100610)                     # accepts 100610 or "sub-100610"
s.gaze("MOVIE2")                            # BEST available: Tier-1 A+ -> Tier-2 trusted deepMReye;
                                            #   polars on the 1 Hz TR grid with source/quality/segment
s.gaze("MOVIE2", source="deepmreye")        # force a source; DataNotFoundError if absent (names path)
s.gaze_1khz("MOVIE1")                       # native cleaned EyeLink (A subjects only)
s.events("MOVIE1"); s.pupil("MOVIE1")       # saccade/blink table; pupil (EyeLink sources only)
s.regressors("MOVIE2")                      # the Stage-D desc-gaze1Hz confound matrix
s.path("MOVIE2", source="deepmreye")        # resolve without loading (path/read split)

m = Movie("MOVIE2")                         # movie-level data is not subject-bound
m.cbar()                                    # normative C̄ + inter-subject dispersion
m.segments(); m.n_tr                        # clip/rest/validation table; 918

g = GazeGroup(discovery.subjects(source="eyelink"))
g.gaze("MOVIE2")                            # {subject: DataFrame}; g.stack("MOVIE2", "gaze_x_dva")
g.shared_movies()
```

Contracts: dva, screen-centered, **+y up**, the canonical `GazeTrace` columns from
`src/hcpet/gaze.py` (defined once, imported here — never redefined); ids tolerant of
`100610`/`"100610"`/`"sub-100610"` (`naming.py` formatters); missing data **raises**
`DataNotFoundError(FileNotFoundError)` naming the resolved path; every trace carries per-TR
`source` and `quality` so downstream code can firewall (e.g. Aim-3's no-deepMReye rule).

**From `aot_access`, keep:** discovery-from-filesystem-truth (here: one `coverage.tsv`);
bind-identity-once subject object with cached metadata; group wrapper returning per-subject
dicts; one shared config with named stores + `root_dir` relocation + env override (reuse
`hcpet.config` / `HCPET_*`); `*_path()`/`read_*()` split; cluster-marked pytest tests that
skip without data + synthetic-fixture unit tests; sphinx-gallery quickstart examples.
**Avoid (their own lessons):** multiple names (this is `hcpet.access`, one name, lowercase);
a flat facade duplicating the subject object (no `read_gaze_from_subject(...)` layer);
hardcoded cluster paths in code (all in settings/manifest); eager-only loading — long 1 kHz
traces load lazily (parquet scan / column selection).

## Phases

1. ~~**Emit the derivative**~~ — **DONE 2026-08-22.** `to_bids_physio` is implemented
   (it was a stub that raised) and `scripts/build_bids_derivative.py` writes the
   derivative: Tier-1 EyeLink → Tier-2 gated deepMReye → otherwise the run is withheld and
   recorded as `missing`, never filled in. C̄ ships under `reference/` as a separate
   stimulus-level derivative. Emits `dataset_description.json`, a `coverage.tsv` manifest,
   and per-file sidecars carrying pipeline version, dva units, +y-up convention, the
   source `Levels`, and both release gates. Verified end-to-end on the Tier-1 set
   (145 runs / 58 subjects). Re-run it whenever the salvage set changes.
2. **Build `hcpet.access`** as a module of `hcpet` (submodule now, standalone
   `hcpet-access` repo only at public release, if ever): `errors.py`, `naming.py`,
   `store.py` (config + manifest), `discovery.py`, `movie.py`, `subject.py`, `group.py`.
   Tests per lab-conventions (synthetic fixtures; `@pytest.mark.cluster` for real-data).
3. **Docs**: quickstart gallery (3 examples: get a trace / build regressors / cohort ISC),
   README section, `data_dictionary.md` cross-links.
4. **Later**: external release packaging (OpenNeuro/zenodo alignment, pip), and the
   resting-state extension reuses the same store/API with `task-rest`.

## Open questions for review

- Derivative home: `data/derivatives/hcpet-gaze/` in-repo-tree (gitignored, DataLad in v2)
  vs a shared `/tank` location the accessor's settings point at?
- Does `s.gaze()`'s best-available cascade include usable-with-care EyeLink (flagged) above
  trusted deepMReye, or is UWC validation-only as `PLAN.md` says? (Proposal: UWC excluded
  from the cascade, reachable only by explicit `source=`/`quality=` request.)
- Ship the 62 untrusted salvage runs in the derivative as `quality="untrusted"` rows in
  `coverage.tsv` with files present, or as `missing`? (Interacts with ★11.)
