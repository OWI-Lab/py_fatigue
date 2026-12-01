"""Shared geometry state and crack profiles for ordered propagation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, TYPE_CHECKING

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike

from .._rust import plate_factors
from ..plotting import PlotMixin
from ..utils import make_axes

if TYPE_CHECKING:
    from ..crack_growth import GrowthResult

GeometryState = tuple[
    tuple[
        str,
        float,
        float | None,
        tuple[float, float] | tuple[float, float, float, float] | None,
    ],
    tuple[float, float],
    tuple[str, ...],
]


class OrderedCrackGeometry(PlotMixin, ABC):
    """Geometry with a case identifier, crack state and solver dimensions."""

    @abstractmethod
    def _growth_state(self) -> GeometryState:
        """Return native geometry, initial sizes and result series names."""


@dataclass(frozen=True)
class _ShellThroughCrack(OrderedCrackGeometry):
    mean_radius: float
    thickness: float
    half_length: float
    _case: ClassVar[str]
    _title: ClassVar[str]

    def _growth_state(self) -> GeometryState:
        return (
            (self._case, self.mean_radius, self.thickness, None),
            (self.half_length, 0.0),
            ("Half-length",),
        )

    def stress_intensity(self, stress: float) -> float:
        """Return Mode I K in MPa sqrt(mm) from membrane stress in MPa."""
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
        """Draw the shell section and overlay the last accepted crack."""
        self.stress_intensity(1.0)
        final = final_profile((self.half_length,), result)
        fig, ax = make_axes(fig, ax)
        if self._case == "TC07":
            half_span = max(self.half_length, final[0] if final else 0.0)
            span = [-half_span, half_span]
            wall = self.thickness / 2
            ax.plot(span, [wall, wall], label="Outer wall")
            ax.plot(span, [-wall, -wall], label="Inner wall")
            initial = ([-self.half_length, self.half_length], [0, 0])
            end = ([-final[0], final[0]], [0, 0]) if final else None
            xlabel = "Axial position (mm)"
            ylabel = "Position through wall (mm)"
        else:
            radius = self.mean_radius
            angle = np.linspace(0, 2 * np.pi, 201)
            for surface, name in (
                (radius + self.thickness / 2, "Outer wall"),
                (radius - self.thickness / 2, "Inner wall"),
            ):
                ax.plot(
                    surface * np.cos(angle), surface * np.sin(angle), label=name
                )
            initial = shell_arc(radius, self.half_length)
            end = shell_arc(radius, final[0]) if final else None
            xlabel, ylabel = "Section x (mm)", "Section y (mm)"
            ax.set_aspect("equal")
        plot_profiles(ax, initial, end, "Crack")
        length_name = (
            "half-length" if self._case == "TC07" else "arc half-length"
        )
        ax.set(
            xlabel=xlabel,
            ylabel=ylabel,
            title=(
                f"{self._title}\n"
                f"Mid-wall radius {self.mean_radius:g} mm, "
                f"wall thickness {self.thickness:g} mm\n"
                f"Initial {length_name} {self.half_length:g} mm"
            ),
        )
        ax.legend()
        return fig, ax


def shell_arc(radius: float, half_length: float) -> tuple[ArrayLike, ArrayLike]:
    """Sample a mid-wall crack arc using its physical half-length."""
    angle = np.linspace(-half_length / radius, half_length / radius, 101)
    return radius * np.cos(angle), radius * np.sin(angle)


def final_profile(
    initial: tuple[float, ...], result: GrowthResult | None
) -> tuple[float, ...] | None:
    """Return the last accepted sizes after checking the starting profile."""
    if result is None or not result.history:
        return None
    final = result.history[-1].sizes
    if result.history[0].sizes != initial or len(final) != len(initial):
        raise ValueError(
            "growth history does not match the initial crack dimensions"
        )
    return final


def plot_profiles(
    ax: Axes,
    initial: tuple[ArrayLike, ArrayLike],
    final: tuple[ArrayLike, ArrayLike] | None,
    label: str,
) -> None:
    """Draw either the initial front or its overlay with the final front."""
    if final is None:
        ax.plot(*initial, color="firebrick", linewidth=3, label=label)
        return
    ax.plot(
        *initial, color="navy", linestyle="--", zorder=3, label="Initial crack"
    )
    ax.plot(
        *final, color="firebrick", linewidth=3, label="Final accepted crack"
    )
