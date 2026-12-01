"""Through and surface cracks in plates under tensile membrane loading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike

from .._rust import plate_factors, plate_net_section_stress
from ..utils import make_axes
from ._ordered import (
    GeometryState,
    OrderedCrackGeometry,
    final_profile,
    plot_profiles,
)

if TYPE_CHECKING:
    from ..crack_growth import GrowthResult


class _PlateCrack(OrderedCrackGeometry):
    def net_section_stress(self, stress: float) -> float:
        """Return Appendix B membrane net-section stress in MPa."""
        section, sizes, _ = self._growth_state()
        return plate_net_section_stress(section, sizes, stress)


@dataclass(frozen=True)
class OffsetHoleThroughCrack(OrderedCrackGeometry):
    """TC03 single radial crack from a plate hole under remote tension.

    All dimensions are in mm. Measure `edge_distance` from the hole
    centre to the cracked edge and `length` from the bore to the tip.
    """

    width: float
    hole_diameter: float
    edge_distance: float
    length: float

    def _growth_state(self) -> GeometryState:
        return (
            ("TC03", self.width, self.hole_diameter, (self.edge_distance, 0.0)),
            (self.length, 0.0),
            ("Length",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Return opening-mode intensity in MPa sqrt(mm)."""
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
        """Draw the plate hole and the initial and final crack."""
        self.stress_intensity(1.0)
        final = final_profile((self.length,), result)
        fig, ax = make_axes(fig, ax)
        centre = self.width - self.edge_distance
        radius = self.hole_diameter / 2
        angle = np.linspace(0, 2 * np.pi, 101)
        ax.plot(
            centre + radius * np.cos(angle),
            radius * np.sin(angle),
            label="Hole",
        )
        for edge in (0, self.width):
            ax.plot([edge, edge], [-2 * radius, 2 * radius], color="0.5")
        start = centre + radius
        end = ([start, start + final[0]], [0, 0]) if final else None
        plot_profiles(ax, ([start, start + self.length], [0, 0]), end, "Crack")
        ax.set(
            xlabel="Position across plate (mm)",
            ylabel="Position along plate (mm)",
            title="TC03 · Single through crack from a plate hole",
            aspect="equal",
        )
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class CenterThroughCrack(_PlateCrack):
    """TC01 center crack with plate and crack half-widths in mm."""

    half_width: float
    half_length: float

    def _growth_state(self) -> GeometryState:
        return (
            ("TC01", self.half_width, None, None),
            (self.half_length, 0.0),
            ("Half-length",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Evaluate opening-mode intensity in MPa sqrt(mm)."""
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
        """Draw the crack and optionally overlay its last accepted profile."""
        final = final_profile((self.half_length,), result)
        end = ([-final[0], final[0]], [0, 0]) if final is not None else None
        fig, ax = make_axes(fig, ax)
        ax.plot(
            [-self.half_width, self.half_width], [0, 0], label="Plate width"
        )
        plot_profiles(
            ax, ([-self.half_length, self.half_length], [0, 0]), end, "Crack"
        )
        ax.set(
            xlabel="Position across plate (mm)",
            title=(
                "TC01 · Center through crack\n"
                f"Width {2 * self.half_width:g} mm, "
                f"initial half-length {self.half_length:g} mm"
            ),
        )
        ax.yaxis.set_visible(False)
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class EdgeThroughCrack(_PlateCrack):
    """TC02 single edge crack under remote tension with dimensions in mm.

    Supply the full plate width and the crack length measured from one
    edge. The tension solution is supported through a length/width of 0.8.
    """

    width: float
    length: float

    def _growth_state(self) -> GeometryState:
        return (
            ("TC02", self.width, None, None),
            (self.length, 0.0),
            ("Length",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Evaluate opening-mode intensity in MPa sqrt(mm)."""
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
        """Draw the crack and optionally overlay its last accepted profile."""
        final = final_profile((self.length,), result)
        end = ([0, final[0]], [0, 0]) if final is not None else None
        fig, ax = make_axes(fig, ax)
        ax.plot([0, self.width], [0, 0], label="Plate width")
        plot_profiles(ax, ([0, self.length], [0, 0]), end, "Crack")
        ax.set(
            xlabel="Position across plate (mm)",
            title=(
                "TC02 · Edge through crack\n"
                f"Width {self.width:g} mm, initial length {self.length:g} mm"
            ),
        )
        ax.yaxis.set_visible(False)
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class SemiEllipticalSurfaceCrack(_PlateCrack):
    """SC01 membrane-tension surface crack with dimensions in mm.

    The fit supports depth/half-length through 1.2, depth/thickness
    through 0.8 and half-length/half-width below 0.5.
    """

    half_width: float
    thickness: float
    depth: float
    half_length: float
    _title: ClassVar[str] = "SC01 · Semi-elliptical surface crack"

    def _growth_state(self) -> GeometryState:
        return (
            ("SC01", self.half_width, self.thickness, None),
            (self.depth, self.half_length),
            ("Depth", "Half-length"),
        )

    def stress_intensity(self, stress: float) -> tuple[float, float]:
        """Return deepest-point and surface intensities in MPa sqrt(mm)."""
        section, sizes, _ = self._growth_state()
        depth, surface = plate_factors(section, sizes)
        return stress * depth, stress * surface

    def plot(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        result: GrowthResult | None = None,
    ) -> tuple[Figure, Axes]:
        """Draw the crack front and optionally overlay its final profile."""
        final = final_profile((self.depth, self.half_length), result)
        fig, ax = make_axes(fig, ax)
        b, t = self.half_width, self.thickness
        ax.plot([-b, b, b, -b, -b], [0, 0, t, t, 0], label="Plate section")
        angle = np.linspace(0, np.pi, 101)
        cosine, sine = np.cos(angle), np.sin(angle)
        sine[[0, -1]] = 0.0
        end = (
            (final[1] * cosine, final[0] * sine) if final is not None else None
        )
        plot_profiles(
            ax,
            (self.half_length * cosine, self.depth * sine),
            end,
            "Crack front",
        )
        ax.set(
            xlabel="Position across plate (mm)",
            ylabel="Depth (mm)",
            title=(
                f"{self._title}\n"
                f"Width {2 * b:g} mm, thickness {t:g} mm\n"
                f"Initial depth {self.depth:g} mm, "
                f"half-length {self.half_length:g} mm"
            ),
            aspect="equal",
        )
        if not ax.yaxis_inverted():
            ax.invert_yaxis()
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class PlateSurfaceCrackWithStressProfile(SemiEllipticalSurfaceCrack):
    """SC02 plate crack under a proportional cubic opening-stress profile.

    All dimensions are in mm. The four coefficients multiply powers of
    `x/thickness`, where `x` starts at the cracked face. A load block
    scales the whole profile by its stress extrema in MPa.
    """

    profile: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    _title: ClassVar[str] = "SC02 · Plate surface crack with a stress profile"

    def _growth_state(self) -> GeometryState:
        return (
            ("SC02", self.half_width, self.thickness, self.profile),
            (self.depth, self.half_length),
            ("Depth", "Half-length"),
        )


@dataclass(frozen=True)
class HoleBoreSurfaceCrack(OrderedCrackGeometry):
    """SC11 bore crack at a centered circular hole under remote tension.

    Parameters
    ----------
    width, thickness, hole_diameter : float
        Full plate width and thickness and the hole diameter in mm.
    depth, half_length : float
        Radial depth into the ligament and half-length along the bore in
        mm. These are c and a, respectively, in NASA TM-85793.
    crack_count : int
        One crack, or two identical cracks on opposite sides of the bore.
        Each starts halfway through the plate.

    Notes
    -----
    NASA TM-85793 requires 0.2 <= a/c <= 2, a < t/2, 0.5 <= D/t <= 2,
    and (D + 2c)/W < 0.5, where t and W below denote full plate dimensions.
    """

    width: float
    thickness: float
    hole_diameter: float
    depth: float
    half_length: float
    crack_count: int

    def _growth_state(self) -> GeometryState:
        return (
            (
                "SC11",
                self.width,
                self.thickness,
                (self.hole_diameter, float(self.crack_count)),
            ),
            (self.depth, self.half_length),
            ("Radial depth", "Bore half-length"),
        )

    def stress_intensity(self, stress: float) -> tuple[float, float]:
        """Return radial-tip and bore-tip K in MPa sqrt(mm)."""
        section, sizes, _ = self._growth_state()
        radial, bore = plate_factors(section, sizes)
        return stress * radial, stress * bore

    def plot(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        result: GrowthResult | None = None,
    ) -> tuple[Figure, Axes]:
        """Draw the plate section and the initial and last accepted fronts."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth, self.half_length), result)
        fig, ax = make_axes(fig, ax)
        radius, width, height = (
            self.hole_diameter / 2,
            self.width / 2,
            self.thickness / 2,
        )
        for side, label in ((-1, "Left ligament"), (1, "Right ligament")):
            ax.plot(
                [
                    side * radius,
                    side * width,
                    side * width,
                    side * radius,
                    side * radius,
                ],
                [-height, -height, height, height, -height],
                label=label,
            )
        angle = np.linspace(-np.pi / 2, np.pi / 2, 101)
        cosine, sine = np.cos(angle), np.sin(angle)
        cosine[[0, -1]] = 0.0

        def fronts(depth: float, span: float) -> tuple[ArrayLike, ArrayLike]:
            radial = radius + depth * cosine
            bore = span * sine
            if self.crack_count == 2:
                return np.r_[radial, np.nan, -radial], np.r_[bore, np.nan, bore]
            return radial, bore

        plot_profiles(
            ax,
            fronts(self.depth, self.half_length),
            fronts(*final) if final else None,
            "Crack front",
        )
        ax.set(
            xlabel="Position across plate (mm)",
            ylabel="Position along bore (mm)",
            title=(
                f"SC11 · Plate hole ({self.crack_count} crack(s))\n"
                f"Width {self.width:g} mm, thickness {self.thickness:g} mm, "
                f"bore diameter {self.hole_diameter:g} mm\n"
                f"Initial radial depth {self.depth:g} mm, "
                f"bore half-length {self.half_length:g} mm"
            ),
            aspect="equal",
        )
        ax.legend()
        return fig, ax
