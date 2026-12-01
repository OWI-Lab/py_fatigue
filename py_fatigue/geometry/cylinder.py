"""Cylindrical geometries and crack models."""

from __future__ import annotations

from dataclasses import dataclass as frozen_dataclass
from typing import TYPE_CHECKING, Dict, Optional

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

import matplotlib
import numpy as np
from pydantic import PositiveFloat, validator
from pydantic.dataclasses import dataclass

# Local imports
from .. import utils as pfu
from .._rust import hollow_cylinder_factor, plate_factors
from ..utils import make_axes
from ._ordered import (
    GeometryState,
    OrderedCrackGeometry,
    final_profile,
    plot_profiles,
    _ShellThroughCrack,
)
from .generic import AbstractCrackGeometry

if TYPE_CHECKING:
    from ..crack_growth import GrowthResult


@dataclass(repr=False)
class HollowCylinder(AbstractCrackGeometry):
    """Class to initalise and store the crack geometry data on a
    hollow cylindrical section.

    The crack is assumed to maintain its width to depth ratio.

    >>> # Example drawing of a hollow cylinder with external crack
    >>> #        ┌────────────────────────────────────────┐
    >>> #        │              ▄▄▄▀▀▀▀▀▀▀▚▄▄▖            │
    >>> #        │          ▗▄▀▀             ▝▀▚▄         │
    >>> #        │        ▄▀▘                    ▀▖       │
    >>> #        │       ▞    crack front         ▝▀▖     │
    >>> #        │     ▗▀     │      ▄▄▄▖           ▝▖    │
    >>> #        │    ▗███▄▖<─┘  ▗▟▀▀   ▀▀▚▖         ▐    │
    >>> #        │    ▟█████▖   ▟▘         ▀▙         ▌   │
    >>> #        │2c─>███████   ▌       r_i ▐         ▐   │
    >>> #        │    ███████   ▌     ↑<───>▐         ▐   │
    >>> #        │    ▜█████▘   ▜▖    │    ▄▛         ▌   │
    >>> #        │   │▝███▀▘│    ▝▜▄▄ │ ▄▄▞▘         ▐    │
    >>> #        │   │ ▝▄   │        ▀│▀▘           ▗▘    │
    >>> #        │   │   ▚  │      r_o│           ▗▄▘     │
    >>> #        │   │    ▚▄│         │          ▗▘       │
    >>> #        │   │   a  ▀▚▄▖      ↓       ▄▞▀▘        │
    >>> #        │   │<────>│  ▝▀▀▚▄▄▄▄▄▄▄▄▀▀▀            │
    >>> #        └────────────────────────────────────────┘
    >>> #

    Attributes
    ----------
    initial_depth : float
        The initial depth of the crack.
    outer_diameter : float
        The outer diameter of the part.
    thickness : float
        The thickness of the part.
    height : float
        The height of the part.
    crack_position : float
        The position of the crack on the part.
    width_to_depth_ratio : float
        The ratio of the width to the depth of the crack.
    """

    outer_diameter: PositiveFloat
    thickness: PositiveFloat
    height: PositiveFloat
    crack_position: str
    width_to_depth_ratio: PositiveFloat = 2.0

    _id = property(
        lambda self: (
            "HOL_CYL_00" if self.crack_position == "internal" else "HOL_CYL_01"
        )
    )

    @validator("thickness")
    @classmethod
    def thickness_validator(
        cls, v: PositiveFloat, values: dict
    ) -> PositiveFloat:
        """Validate the thickness of the part."""
        if v >= values["outer_diameter"] / 2:
            e_msg = "thickness is greater than or equal to the outer radius"
            raise ValueError(e_msg)
        if v <= values["initial_depth"]:
            e_msg = "thickness is less than or equal to the initial depth"
            raise ValueError(e_msg)
        return v

    @validator("crack_position")
    @classmethod
    def crack_position_validator(cls, v: str) -> str:
        """Validate the crack position string."""
        if v not in ["internal", "external"]:
            raise ValueError(
                "crack position must be either 'internal' or 'external'"
            )
        return v

    @property
    def geometry_factor(self) -> np.ndarray:
        """Get the geometric factor. This should be a function of the crack
        size. The default value is 1.0."""
        return np.empty(0)

    def __str__(self) -> str:
        return (
            super().__str__()[:-3]
            + f",\n  outer_diameter={self.outer_diameter}"
            + f",\n  thickness={self.thickness}"
            + f",\n  height={self.height}"
            + f",\n  width_to_depth_ratio={self.width_to_depth_ratio}"
            + f",\n  crack_position={self.crack_position},\n)"
        )

    def plot(
        self,
        fig: Optional[matplotlib.figure.Figure] = None,
        ax: Optional[matplotlib.axes.Axes] = None,
        **kwargs: dict,
    ) -> tuple:  # pragma: no cover
        """Draw the hollow cylinder cross-section and crack.

        For an internal crack, the line indicates depth from the inner wall.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, optional
            The figure to plot on.
        ax : matplotlib.axes.Axes, optional
            The axis to plot on.
        **kwargs : dict
            Keyword arguments to pass to the matplotlib plot function.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure that was plotted on.
        ax : matplotlib.axes.Axes
        """

        if self.crack_position == "external":
            return self._plot_external_crack(fig=fig, ax=ax, **kwargs)

        fig, axes = pfu.make_axes(fig, ax)
        outer_radius = self.outer_diameter / 2
        inner_radius = outer_radius - self.thickness
        radii = (outer_radius, inner_radius)
        angles = np.linspace(0, 2 * np.pi, 101)
        for radius in radii:
            axes.plot(radius * np.cos(angles), radius * np.sin(angles), c="k")
        axes.plot(
            [inner_radius, inner_radius + self.initial_depth],
            [0, 0],
            c="firebrick",
            label="Internal crack depth",
            **kwargs,
        )
        axes.set(
            aspect="equal",
            title=(
                "Hollow cylinder, internal crack\n"
                f"Outer diameter {self.outer_diameter:g}, "
                f"wall thickness {self.thickness:g}, "
                f"depth {self.initial_depth:g}"
            ),
        )
        axes.legend()
        return fig, axes

    def _plot_external_crack(
        self,
        depth: Optional[PositiveFloat] = None,
        fig: Optional[matplotlib.figure.Figure] = None,
        ax: Optional[matplotlib.axes.Axes] = None,
        **kwargs: dict,
    ) -> tuple:  # pragma: no cover
        """Plot the crack front when the crack is located on the external
        surface of the hollow cylinder.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, optional
            The figure to plot on.
        ax : matplotlib.axes.Axes, optional
            The axis to plot on.
        **kwargs : dict
            Keyword arguments to pass to the matplotlib plot function.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure that was plotted on.
        ax : matplotlib.axes.Axes
        """
        if depth is None:
            depth = self.initial_depth
        angles = np.linspace(0, 2 * np.pi, 100)
        r_o = self.outer_diameter / 2
        r_i = r_o - self.thickness

        x_o = r_o * np.cos(angles)
        y_o = r_o * np.sin(angles)
        x_i = r_i * np.cos(angles)
        y_i = r_i * np.sin(angles)

        crack_width = self.width_to_depth_ratio * depth
        c_angle = crack_width / r_o  # crack angle
        c_v = r_o * np.sin(c_angle)
        a_h = depth - r_o * (1 - np.cos(c_angle))
        r_e = (c_v**2 + a_h**2) / (2 * a_h)  # radius of crack-front arc
        # angle of crack-front arc
        beta = np.arcsin(c_v / r_e)
        theta = np.linspace(-beta, beta, 100)  # θ (crack-front angle)
        phi = np.linspace(np.pi - c_angle, np.pi + c_angle, 100)

        # crack-front arc
        x_c = r_e * np.cos(theta) - (r_o + r_e - depth)
        y_c = r_e * np.sin(theta)
        x_c = np.append(x_c, r_o * np.cos(phi))
        y_c = np.append(y_c, r_o * np.sin(phi))

        # plot
        fig, axes = pfu.make_axes(fig=fig, ax=ax)
        axes.set(
            aspect="equal",
            title=(
                "Hollow cylinder, external crack\n"
                f"Outer diameter {self.outer_diameter:g}, "
                f"wall thickness {self.thickness:g}\n"
                f"Depth {depth:g}, arc half-length {crack_width:g}"
            ),
        )
        axes.plot(x_o, y_o, c="k", lw=0.5, **kwargs)  # type: ignore
        axes.plot(x_i, y_i, c="k", lw=0.5, **kwargs)  # type: ignore
        axes.plot(x_c, y_c, c="r", lw=1.0, **kwargs)  # type: ignore
        return fig, axes


@dataclass(repr=False)
class Cylinder(AbstractCrackGeometry):
    """Class to initalise and store the crack geometry data on a
    cylindrical section.

    Parameters
    ----------
    diameter : float
        The outer diameter of the part.
    height : float
        The height of the part.
    """

    diameter: PositiveFloat
    height: PositiveFloat
    _id = property(lambda _: "FUL_CYL_00")

    def plot(
        self,
        fig: Optional[matplotlib.figure.Figure] = None,
        ax: Optional[matplotlib.axes.Axes] = None,
    ) -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Draw a side view with depth marked at a representative location."""
        fig, axes = pfu.make_axes(fig, ax)
        radius = self.diameter / 2
        axes.plot(
            [-radius, radius, radius, -radius, -radius],
            [0, 0, self.height, self.height, 0],
        )
        axes.plot(
            [radius, radius - self.initial_depth],
            [self.height / 2, self.height / 2],
            color="firebrick",
            label="Crack depth",
        )
        axes.set(
            xlabel="Position across diameter",
            ylabel="Height",
            title=(
                "Solid cylinder side view\n"
                f"Diameter {self.diameter:g}, height {self.height:g}, "
                f"depth {self.initial_depth:g}"
            ),
            aspect="equal",
        )
        axes.legend()
        return fig, axes

    def __post_init__(self):  # pragma: no cover
        if not all((self.diameter, self.height)) > 0.0:
            raise ValueError("Diameter and height must be positive.")

    @property
    def geometry_factor(self) -> np.ndarray:  # pragma: no cover
        """Get the geometric factor. This should be a function of the crack
        size. The default value is an empty."""
        return np.empty(0)

    def __str__(self) -> str:
        return (
            super().__str__()[:-3]
            + f",\n  diameter={self.diameter}"
            + f",\n  height={self.height},\n)"
        )


def cylinder_dimensions(
    geometry: Dict[str, float],
) -> tuple[float, float, float]:
    """Extract the dimensions used by the hollow-cylinder solution."""
    return (
        geometry["outer_diameter"],
        geometry["thickness"],
        geometry["width_to_depth_ratio"],
    )


def f_hol_cyl_01(crack_depth: float, crack_geometry: Dict[str, float]) -> float:
    """Calculate the factor for an external crack in a hollow cylinder."""
    if crack_depth >= crack_geometry["thickness"]:
        return 0.0
    return hollow_cylinder_factor(
        crack_depth, cylinder_dimensions(crack_geometry)
    )


@frozen_dataclass(frozen=True)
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


@frozen_dataclass(frozen=True)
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


@frozen_dataclass(frozen=True)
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


@frozen_dataclass(frozen=True)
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


@frozen_dataclass(frozen=True)
class AxialCylinderThroughCrack(_ShellThroughCrack):
    """TC07 axial through crack in a cylinder opened by hoop stress, in mm."""

    _case = "TC07"
    _title = "TC07 · Axial cylinder through crack"


@frozen_dataclass(frozen=True)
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
