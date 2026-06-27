"""Project exception hierarchy.

Domain exceptions let callers catch *what went wrong* without catching everything
(lab-style/04-errors.md). Entry-point functions validate inputs and raise these;
internal helpers trust their callers.
"""


class HcpetError(Exception):
    """Base for all project exceptions."""


class GeometryError(HcpetError):
    """Screen geometry is missing or inconsistent (e.g. HCP distance not yet known)."""


class BIDSValidationError(HcpetError):
    """A BIDS dataset or derivative fails validation."""


class AlignmentError(HcpetError):
    """fMRI<->eye-tracking temporal alignment failed (e.g. bad/absent TRIALID)."""


class InsufficientDataError(HcpetError):
    """Not enough valid data to compute a result (e.g. too few clean TRs)."""


class CoverageError(HcpetError):
    """deepMReye eyeball voxels are not adequately covered by the EPI FOV."""


class ConfigError(HcpetError):
    """Project configuration is missing or invalid."""
