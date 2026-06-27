"""Per-cohort pixel <-> degrees-of-visual-angle (dva) conversion.

This is the project's single units/coordinate contract (docs/data_dictionary.md).
Every stage imports ``ScreenGeometry`` from here; none re-derives px/deg.

Conventions
-----------
- EyeLink raw gaze is in screen pixels, origin **top-left, +y down**.
- dva output is screen-**centred**, **+x = right, +y = up** (vision convention).
- A flat-screen tangent model is used per axis:
  ``dva = degrees(atan2((px - centre_px) * cm_per_px, distance_cm))``.

The offline and HCP cohorts have *different* screens (offline 1920x1080 binocular;
HCP in-scanner ~1024x768 monocular), so dva is the only valid common frame and is
computed from each cohort's own geometry.
"""

from pathlib import Path

import numpy as np
import yaml
from jaxtyping import Float
from numpy import ndarray as Array
from pydantic import BaseModel

from hcpet.errors import GeometryError


class ScreenGeometry(BaseModel):
    """Physical + pixel geometry of one presentation screen.

    Attributes
    ----------
    name : str
        Cohort label, e.g. ``"offline"`` or ``"hcp"``.
    width_px, height_px : int
        Display resolution in pixels.
    width_cm, height_cm : float or None
        Physical display size. ``None`` means unknown (HCP, until filled in).
    distance_cm : float or None
        Eye-to-screen distance. ``None`` means unknown.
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
    sampling_rate_hz: float = 1000.0
    binocular: bool = False

    @classmethod
    def from_yaml(cls, path: Path) -> "ScreenGeometry":
        """Load a geometry from a YAML file (see configs/geometry/)."""
        if not path.is_file():
            raise GeometryError(f"geometry file not found: {path}")
        return cls(**yaml.safe_load(path.read_text()))

    def _require_physical(self) -> tuple[float, float, float]:
        """Return (width_cm, height_cm, distance_cm), raising if any is unset."""
        if self.width_cm is None or self.height_cm is None or self.distance_cm is None:
            raise GeometryError(
                f"screen '{self.name}' has unknown physical geometry "
                f"(width_cm={self.width_cm}, height_cm={self.height_cm}, "
                f"distance_cm={self.distance_cm}); dva conversion is impossible until "
                f"these are filled in (see configs/geometry/{self.name}.yaml)."
            )
        return self.width_cm, self.height_cm, self.distance_cm

    def pix2dva(
        self,
        x_px: Float[Array, "*batch"],
        y_px: Float[Array, "*batch"],
    ) -> tuple[Float[Array, "*batch"], Float[Array, "*batch"]]:
        """Convert top-left-origin pixel gaze to screen-centred dva (+x right, +y up).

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
            If the screen's physical size/distance is unknown.
        """
        width_cm, height_cm, distance_cm = self._require_physical()
        x = np.asarray(x_px, dtype=np.float64)
        y = np.asarray(y_px, dtype=np.float64)
        cm_per_px_x = width_cm / self.width_px
        cm_per_px_y = height_cm / self.height_px
        x_cm = (x - self.width_px / 2.0) * cm_per_px_x
        y_cm = (y - self.height_px / 2.0) * cm_per_px_y
        x_dva = np.degrees(np.arctan2(x_cm, distance_cm))
        y_dva = -np.degrees(np.arctan2(y_cm, distance_cm))  # flip to +y up
        return x_dva, y_dva

    def dva2pix(
        self,
        x_dva: Float[Array, "*batch"],
        y_dva: Float[Array, "*batch"],
    ) -> tuple[Float[Array, "*batch"], Float[Array, "*batch"]]:
        """Inverse of :meth:`pix2dva` (screen-centred dva -> top-left pixels)."""
        width_cm, height_cm, distance_cm = self._require_physical()
        x = np.asarray(x_dva, dtype=np.float64)
        y = np.asarray(y_dva, dtype=np.float64)
        cm_per_px_x = width_cm / self.width_px
        cm_per_px_y = height_cm / self.height_px
        x_cm = distance_cm * np.tan(np.radians(x))
        y_cm = distance_cm * np.tan(np.radians(-y))  # undo the +y-up flip
        x_px = x_cm / cm_per_px_x + self.width_px / 2.0
        y_px = y_cm / cm_per_px_y + self.height_px / 2.0
        return x_px, y_px

    def px_per_deg_at_center(self) -> float:
        """Approximate horizontal pixels-per-degree near screen centre (a sanity scale)."""
        width_cm, _, distance_cm = self._require_physical()
        cm_per_px_x = width_cm / self.width_px
        deg_per_px = np.degrees(np.arctan2(cm_per_px_x, distance_cm))
        return float(1.0 / deg_per_px)
