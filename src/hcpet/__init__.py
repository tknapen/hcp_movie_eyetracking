"""hcpet — HCP 7T movie eye-tracking reconstruction and fMRI analyses.

Three gaze-reconstruction strategies (in-scanner EyeLink, deepMReye, offline
replication) feed a fused BIDS gaze derivative and downstream fMRI analyses.

Subpackages/modules:
- ``config``    project configuration (pydantic-settings + configs/*.yaml)
- ``geometry``  the per-cohort px<->dva units contract (defined once, tested)
- ``gaze``      the canonical ``GazeTrace`` schema + IO (defined once)
- ``segments``  per-movie clip/REST/validation-clip timeline
- ``io``        EyeLink ``.asc``/``.edf`` + BIDS readers/writers
- ``manifest``  subject x run inventory and usability table
- ``eyelink``   Stage A — in-scanner EyeLink pipeline
- ``deepmreye`` Stage B — deepMReye gaze recovery (runs in its own env)
- ``offline``   Stage C — offline replication + normative trace
- ``validate``  cross-method comparison, baselines, fusion cascade
- ``nuisance``  Stage D aim 2 — eye-movement confound regressors
- ``encoding``  Stage D aim 3 — spatial-attention encoding/decoding
- ``viz``       all plotting
- ``errors``    project exception hierarchy

Version is derived from git tags via uv-dynamic-versioning.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hcpet")
except PackageNotFoundError:  # not installed (e.g. running from a source tree)
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
