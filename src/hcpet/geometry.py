"""Per-cohort pixel <-> degrees-of-visual-angle (dva) conversion.

This is the project's single units/coordinate contract (docs/data_dictionary.md).
Every stage imports ``ScreenGeometry`` from here; none re-derives px/deg.

Conventions
-----------
- EyeLink raw gaze is in screen pixels, origin **top-left, +y down**.
- dva output is screen-**centred**, **+x = right, +y = up** (vision convention).

Two screen models are supported, chosen by which fields are populated:

- **physical (tangent)** — flat-screen tangent model per axis, from measured size +
  distance: ``dva = degrees(atan2((px - centre_px) * cm_per_px, distance_cm))``.
  Used by the offline rig (measured 1920x1080, ~81 px/deg).
- **angular (linear)** — a constant degrees-per-pixel given the screen's angular
  subtense: ``dva = (px - centre_px) * deg_per_px``. Used by the HCP in-scanner
  projector, whose physical geometry is not (yet) published but whose angular extent is
  taken as a working assumption (16 deg tall over 768 px => 48 px/deg, square pixels).

The offline and HCP cohorts have *different* screens, so dva is the only valid common
frame and is computed from each cohort's own geometry.
"""

from pathlib import Path

import numpy as np
import yaml
from jaxtyping import Float
from numpy import ndarray as Array
from pydantic import BaseModel

from hcpet.errors import GeometryError


class ScreenGeometry(BaseModel):
    """Physical and/or angular geometry of one presentation screen.

    A screen is specified one of two ways (see module docstring):

    - physical: ``width_cm`` + ``height_cm`` + ``distance_cm`` (tangent model), or
    - angular: ``height_deg`` (linear model; ``width_deg`` defaults to square pixels).

    Attributes
    ----------
    name : str
        Cohort label, e.g. ``"offline"`` or ``"hcp"``.
    width_px, height_px : int
        Display resolution in pixels.
    width_cm, height_cm : float or None
        Physical display size (physical model). ``None`` if unknown.
    distance_cm : float or None
        Eye-to-screen distance (physical model). ``None`` if unknown.
    height_deg : float or None
        Vertical angular subtense of the display (angular model). ``None`` if unset.
    width_deg : float or None
        Horizontal angular subtense (angular model). If ``None`` but ``height_deg`` is
        set, it is derived assuming **square pixels**: ``height_deg * width_px / height_px``.
    sampling_rate_hz : float
        EyeLink sampling rate.
    binocular : bool
        Whether both eyes are recorded.
    """

    name: str
    width_px: int
    height_px: int
    width_cm: float | None = None
    height_cm: float | None = None
    distance_cm: float | None = None
    height_deg: float | None = None
    width_deg: float | None = None
    sampling_rate_hz: float = 1000.0
    binocular: bool = False

    @classmethod
    def from_yaml(cls, path: Path) -> "ScreenGeometry":
        """Load a geometry from a YAML file (see configs/geometry/)."""
        if not path.is_file():
            raise GeometryError(f"geometry file not found: {path}")
        return cls(**yaml.safe_load(path.read_text()))

    # --- model dispatch ----------------------------------------------------------

    def _has_physical(self) -> bool:
        return (
            self.width_cm is not None
            and self.height_cm is not None
            and self.distance_cm is not None
        )

    def _has_angular(self) -> bool:
        return self.height_deg is not None

    def _require_physical(self) -> tuple[float, float, float]:
        """Return (width_cm, height_cm, distance_cm), raising if any is unset."""
        w, h, d = self.width_cm, self.height_cm, self.distance_cm
        if w is None or h is None or d is None:
            raise GeometryError(
                f"screen '{self.name}' has unknown physical geometry "
                f"(width_cm={w}, height_cm={h}, distance_cm={d}); dva conversion is "
                f"impossible until these are filled in "
                f"(see configs/geometry/{self.name}.yaml)."
            )
        return w, h, d

    def _deg_per_px(self) -> tuple[float, float]:
        """Return (deg_per_px_x, deg_per_px_y) for the angular model.

        Square pixels are assumed when ``width_deg`` is not given explicitly, so the
        per-pixel scale is identical on both axes (``height_deg / height_px``).
        """
        height_deg = self.height_deg
        if height_deg is None:
            raise GeometryError(
                f"screen '{self.name}' has neither physical (cm + distance) nor angular "
                f"(height_deg) geometry; dva conversion is impossible "
                f"(see configs/geometry/{self.name}.yaml)."
            )
        deg_per_px_y = height_deg / self.height_px
        if self.width_deg is not None:
            deg_per_px_x = self.width_deg / self.width_px
        else:
            deg_per_px_x = deg_per_px_y  # square pixels
        return deg_per_px_x, deg_per_px_y

    # --- conversions -------------------------------------------------------------

    def pix2dva(
        self,
        x_px: Float[Array, "*batch"],
        y_px: Float[Array, "*batch"],
    ) -> tuple[Float[Array, "*batch"], Float[Array, "*batch"]]:
        """Convert top-left-origin pixel gaze to screen-centred dva (+x right, +y up).

        Uses the physical (tangent) model when measured size+distance are present,
        otherwise the angular (linear) model.

        Parameters
        ----------
        x_px, y_px : array
            Gaze in pixels, origin top-left, +y down (EyeLink raw frame).

        Returns
        -------
        (x_dva, y_dva) : tuple of arrays
            Gaze in degrees of visual angle, origin screen centre, +x right, +y up.

        Raises
        ------
        GeometryError
            If neither a physical nor an angular geometry is specified.
        """
        x = np.asarray(x_px, dtype=np.float64)
        y = np.asarray(y_px, dtype=np.float64)
        if self._has_physical():
            width_cm, height_cm, distance_cm = self._require_physical()
            cm_per_px_x = width_cm / self.width_px
            cm_per_px_y = height_cm / self.height_px
            x_cm = (x - self.width_px / 2.0) * cm_per_px_x
            y_cm = (y - self.height_px / 2.0) * cm_per_px_y
            x_dva = np.degrees(np.arctan2(x_cm, distance_cm))
            y_dva = -np.degrees(np.arctan2(y_cm, distance_cm))  # flip to +y up
            return x_dva, y_dva
        deg_per_px_x, deg_per_px_y = self._deg_per_px()
        x_dva = (x - self.width_px / 2.0) * deg_per_px_x
        y_dva = -(y - self.height_px / 2.0) * deg_per_px_y  # flip to +y up
        return x_dva, y_dva

    def dva2pix(
        self,
        x_dva: Float[Array, "*batch"],
        y_dva: Float[Array, "*batch"],
    ) -> tuple[Float[Array, "*batch"], Float[Array, "*batch"]]:
        """Inverse of :meth:`pix2dva` (screen-centred dva -> top-left pixels)."""
        x = np.asarray(x_dva, dtype=np.float64)
        y = np.asarray(y_dva, dtype=np.float64)
        if self._has_physical():
            width_cm, height_cm, distance_cm = self._require_physical()
            cm_per_px_x = width_cm / self.width_px
            cm_per_px_y = height_cm / self.height_px
            x_cm = distance_cm * np.tan(np.radians(x))
            y_cm = distance_cm * np.tan(np.radians(-y))  # undo the +y-up flip
            x_px = x_cm / cm_per_px_x + self.width_px / 2.0
            y_px = y_cm / cm_per_px_y + self.height_px / 2.0
            return x_px, y_px
        deg_per_px_x, deg_per_px_y = self._deg_per_px()
        x_px = x / deg_per_px_x + self.width_px / 2.0
        y_px = -y / deg_per_px_y + self.height_px / 2.0  # undo the +y-up flip
        return x_px, y_px

    def px_per_deg_at_center(self) -> float:
        """Approximate horizontal pixels-per-degree near screen centre (a sanity scale)."""
        if self._has_physical():
            width_cm, _, distance_cm = self._require_physical()
            cm_per_px_x = width_cm / self.width_px
            deg_per_px = np.degrees(np.arctan2(cm_per_px_x, distance_cm))
            return float(1.0 / deg_per_px)
        deg_per_px_x, _ = self._deg_per_px()
        return float(1.0 / deg_per_px_x)
