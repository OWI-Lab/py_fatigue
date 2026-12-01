"""Cylindrical geometries and crack models."""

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
    _ShellThroughCrack,
)

if TYPE_CHECKING:
    from ..crack_growth import GrowthResult


@dataclass(frozen=True)
class RoundBarSurfaceCrack(OrderedCrackGeometry):
    """SC07 circular-arc surface crack in a solid round bar in tension.

    Diameter and depth are in mm. The opening-mode solution applies for
    0 < depth < diameter / 2. The front meets the bar surface at right angles.
    """

    diameter: float
    depth: float

    def _growth_state(self) -> GeometryState:
        return (
            ("SC07", self.diameter, None, None),
            (self.depth, 0.0),
            ("Depth",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Return deepest-point stress intensity in MPa sqrt(mm)."""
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
        """Draw the bar cross section and the initial and final crack fronts."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth,), result)
        radius = self.diameter / 2
        end = None
        if final is not None:
            RoundBarSurfaceCrack(self.diameter, final[0]).stress_intensity(1.0)
            end = _round_bar_front(radius, final[0])
        fig, ax = make_axes(fig, ax)
        angle = np.linspace(0, 2 * np.pi, 201)
        ax.plot(radius * np.cos(angle), radius * np.sin(angle), label="Bar")
        plot_profiles(
            ax, _round_bar_front(radius, self.depth), end, "Crack front"
        )
        ax.set(
            xlabel="Position across bar (mm)",
            ylabel="Position across bar (mm)",
            title=(
                "SC07 · Surface crack in a solid round bar\n"
                f"Diameter {self.diameter:g} mm, "
                f"initial depth {self.depth:g} mm"
            ),
            aspect="equal",
        )
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class AxialCylinderSurfaceCrack(OrderedCrackGeometry):
    """SC04 axial crack in a pipe under internal pressure.

    Dimensions are in mm. Set `internal=False` for a dry crack on the
    outer wall of the pressurised pipe. For an inner-wall crack, bore
    pressure also acts on the crack faces.
    """

    inner_radius: float
    thickness: float
    depth: float
    half_length: float
    internal: bool = True

    def _growth_state(self) -> GeometryState:
        case = "SC04" if self.internal else "SC04-external"
        return (
            (case, self.inner_radius, self.thickness, None),
            (self.depth, self.half_length),
            ("Radial depth", "Axial half-length"),
        )

    def stress_intensity(self, pressure: float) -> tuple[float, float]:
        """Return deepest and free-surface K from bore pressure in MPa."""
        section, sizes, _ = self._growth_state()
        depth, surface = plate_factors(section, sizes)
        return pressure * depth, pressure * surface

    def plot(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        result: GrowthResult | None = None,
    ) -> tuple[Figure, Axes]:
        """Draw the axial plane through the pipe wall and crack front."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth, self.half_length), result)
        fig, ax = make_axes(fig, ax)
        inner = self.inner_radius
        outer = inner + self.thickness
        wall = inner if self.internal else outer
        direction = 1 if self.internal else -1
        extent = 1.2 * max(self.half_length, final[1] if final else 0.0)
        ax.plot([-extent, extent], [inner, inner], label="Inner wall")
        ax.plot([-extent, extent], [outer, outer], label="Outer wall")
        angle = np.linspace(0, np.pi, 101)
        cosine, sine = np.cos(angle), np.sin(angle)
        plot_profiles(
            ax,
            (self.half_length * cosine, wall + direction * self.depth * sine),
            (
                (final[1] * cosine, wall + direction * final[0] * sine)
                if final
                else None
            ),
            "Crack front",
        )
        ax.set(
            xlabel="Axial position (mm)",
            ylabel="Radius (mm)",
            title="SC04 · Axial surface crack in a pressurised pipe",
            aspect="equal",
        )
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class AnnularCylinderSurfaceCrack(OrderedCrackGeometry):
    """SC06 full circumferential crack under uniform axial tension.

    Give the inner radius, wall thickness and radial crack depth in mm.
    By default the crack starts at the outer wall. Set `internal=True`
    for an inner-wall crack.
    """

    inner_radius: float
    thickness: float
    depth: float
    internal: bool = False

    def _growth_state(self) -> GeometryState:
        case = "SC06-internal" if self.internal else "SC06"
        return (
            (case, self.inner_radius, self.thickness, None),
            (self.depth, 0.0),
            ("Radial depth",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Return the intensity around the front in MPa sqrt(mm)."""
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
        """Draw the annular section and the ring-shaped crack fronts."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth,), result)
        fig, ax = make_axes(fig, ax)
        outer_radius = self.inner_radius + self.thickness
        wall = self.inner_radius if self.internal else outer_radius
        direction = 1 if self.internal else -1
        angle = np.linspace(0, 2 * np.pi, 201)
        cosine, sine = np.cos(angle), np.sin(angle)
        for radius, label in (
            (outer_radius, "Outer wall"),
            (self.inner_radius, "Inner wall"),
        ):
            ax.plot(radius * cosine, radius * sine, label=label)
        front = wall + direction * self.depth
        last = wall + direction * final[0] if final else None
        plot_profiles(
            ax,
            (front * cosine, front * sine),
            (last * cosine, last * sine) if last is not None else None,
            "Crack front",
        )
        location = "Internal" if self.internal else "External"
        ax.set(
            xlabel="Section x (mm)",
            ylabel="Section y (mm)",
            title=f"SC06 · {location} annular pipe crack",
            aspect="equal",
        )
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class CircumferentialCylinderSurfaceCrack(OrderedCrackGeometry):
    """SC05 thumbnail crack subject to remote axial tension.

    Parameters
    ----------
    inner_radius, thickness : float
        Pipe inner radius and wall thickness in mm.
    depth, half_length : float
        Radial depth and arc half-length along the cracked wall in mm.
    internal : bool, optional
        Locate the crack at the inner wall. Defaults to the outer wall.

    Notes
    -----
    Interpolates NASA TM-111707 Table 9 for internal cracks and
    NASA TM-87594 Table 1 for external cracks within 1 <= R/t <= 10,
    0.2 <= a/t <= 0.8 and 0.6 <= a/c <= 1.
    """

    inner_radius: float
    thickness: float
    depth: float
    half_length: float
    internal: bool = False

    def _growth_state(self) -> GeometryState:
        case = "SC05-internal" if self.internal else "SC05"
        return (
            (case, self.inner_radius, self.thickness, None),
            (self.depth, self.half_length),
            ("Radial depth", "Surface arc half-length"),
        )

    def stress_intensity(self, stress: float) -> tuple[float, float]:
        """Return deepest and free-surface K in MPa sqrt(mm)."""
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
        """Draw the pipe section and the initial and last accepted fronts."""
        self.stress_intensity(1.0)
        final = final_profile((self.depth, self.half_length), result)
        fig, ax = make_axes(fig, ax)
        outer_radius = self.inner_radius + self.thickness
        radius = self.inner_radius if self.internal else outer_radius
        direction = -1 if self.internal else 1
        wall_name = "inner" if self.internal else "outer"
        location = "Internal" if self.internal else "External"
        angle = np.linspace(0, 2 * np.pi, 201)
        for wall, label in (
            (outer_radius, "Outer wall"),
            (self.inner_radius, "Inner wall"),
        ):
            ax.plot(wall * np.cos(angle), wall * np.sin(angle), label=label)
        plot_profiles(
            ax,
            _curved_surface_front(
                radius, direction * self.depth, self.half_length
            ),
            (
                _curved_surface_front(radius, direction * final[0], final[1])
                if final
                else None
            ),
            "Crack front",
        )
        ax.set(
            xlabel="Section x (mm)",
            ylabel="Section y (mm)",
            title=(
                f"SC05 · {location} circumferential pipe crack\n"
                f"Inner radius {self.inner_radius:g} mm, "
                f"wall thickness {self.thickness:g} mm\n"
                f"Initial radial depth {self.depth:g} mm, "
                f"{wall_name} arc half-length {self.half_length:g} mm"
            ),
            aspect="equal",
        )
        ax.legend()
        return fig, ax


@dataclass(frozen=True)
class AxialCylinderThroughCrack(_ShellThroughCrack):
    """TC07 axial through crack in a cylinder opened by hoop stress, in mm."""

    _case = "TC07"
    _title = "TC07 · Axial cylinder through crack"


@dataclass(frozen=True)
class CircumferentialCylinderThroughCrack(_ShellThroughCrack):
    """TC08 circumferential arc in a thin cylinder under axial tension.

    Use the mid-wall radius and arc half-length. Length is the cylinder's
    full axial length. All lengths are in mm. Supply Poisson's ratio.
    """

    length: float
    poisson: float
    _case = "TC08"
    _title = "TC08 · Circumferential cylinder through crack"

    def _growth_state(self) -> GeometryState:
        return (
            (
                self._case,
                self.mean_radius,
                self.thickness,
                (self.length, self.poisson),
            ),
            (self.half_length, 0.0),
            ("Half-length",),
        )


def _round_bar_front(
    radius: float, depth: float
) -> tuple[ArrayLike, ArrayLike]:
    # Orthogonal circles satisfy center² = bar radius² + front radius².
    tip = radius - depth
    ratio = tip / radius
    theta_limit = 2 * np.arctan(ratio)
    theta = np.linspace(-theta_limit, theta_limit, 101)
    # Divide the sine by the ratio before multiplying by the front radius.
    scaled_front_radius = depth * (1 + ratio) / 2
    x = tip + scaled_front_radius * (np.sin(theta / 2) / ratio) * (
        2 * np.sin(theta / 2)
    )
    y = scaled_front_radius * (np.sin(theta) / ratio)
    return x, y


def _curved_surface_front(
    radius: float, depth: float, half_length: float
) -> tuple[ArrayLike, ArrayLike]:
    # NASA TM-87594 Appendix. Signed depth sets the direction from the wall.
    angle = np.linspace(0, np.pi, 101)
    sine = np.sin(angle)
    sine[[0, -1]] = 0.0
    radial = radius * np.exp(np.log1p(-depth / radius) * sine)
    circumferential = half_length / radius * np.cos(angle)
    return radial * np.cos(circumferential), radial * np.sin(circumferential)
