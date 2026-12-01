"""Surface cracks at thread roots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
import numpy as np

from .._rust import plate_factors
from ..utils import make_axes
from ._ordered import (
    GeometryState,
    OrderedCrackGeometry,
    final_profile,
    plot_profiles,
)

if TYPE_CHECKING:
    from ..crack_growth import GrowthResult


@dataclass(frozen=True)
class RolledBoltThreadSurfaceCrack(OrderedCrackGeometry):
    """SC08 thumbnail at first contact in a rolled aerospace bolt thread.

    Parameters
    ----------
    major_diameter, minor_diameter : float
        Thread crest and root diameters in mm.
    depth : float
        Radial crack depth from the thread root in mm.

    Notes
    -----
    Use nominal axial tension on the minor-diameter section. The model
    interpolates the rolled-thread column of NLR-TP-99313 Table 2 for
    0 < a/d <= 0.5. The surface arc half-length is equal to the depth.
    """

    major_diameter: float
    minor_diameter: float
    depth: float

    def _growth_state(self) -> GeometryState:
        return (
            ("SC08", self.minor_diameter, self.major_diameter, None),
            (self.depth, 0.0),
            ("Depth",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Return deepest-point K in MPa sqrt(mm)."""
        section, sizes, _ = self._growth_state()
        factor, _ = plate_factors(section, sizes)
        return stress * factor

    def plot(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        result: GrowthResult | None = None,
    ) -> tuple[Figure, Axes]:
        """Draw a schematic thread section with initial and final fronts."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth,), result)
        root = self.minor_diameter / 2
        fig, ax = make_axes(fig, ax)
        angle = np.linspace(0, 2 * np.pi, 201)
        for radius, label in (
            (self.major_diameter / 2, "Thread crest"),
            (root, "Thread root"),
        ):
            ax.plot(radius * np.cos(angle), radius * np.sin(angle), label=label)
        phi = np.linspace(0, np.pi, 101)

        def front(depth: float) -> tuple[ArrayLike, ArrayLike]:
            radius = root - depth * np.sin(phi)
            circumferential = depth / root * np.cos(phi)
            return radius * np.cos(circumferential), radius * np.sin(
                circumferential
            )

        plot_profiles(
            ax,
            front(self.depth),
            front(final[0]) if final else None,
            "Crack front",
        )
        ax.set(
            xlabel="Section x (mm)",
            ylabel="Section y (mm)",
            title=(
                "SC08 · Rolled bolt thread\n"
                f"Root diameter {self.minor_diameter:g} mm, "
                f"crest diameter {self.major_diameter:g} mm\n"
                f"Initial depth and arc half-length {self.depth:g} mm"
            ),
            aspect="equal",
        )
        ax.legend()
        return fig, ax
