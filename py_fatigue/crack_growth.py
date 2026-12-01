"""Crack growth under a sequence of opening loads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass, field

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ._rust import ordered_growth
from .damage.crack_growth import (
    CalcCrackGrowth,
    CrackGrowth,
    get_crack_growth,
    get_geometry_factor,
    get_sif,
)
from .geometry._ordered import OrderedCrackGeometry
from .material.crack_growth_curve import NasgroCurve, ParisCurve
from .plotting import PlotMixin
from .utils import make_axes

__all__ = [
    "CalcCrackGrowth",
    "CrackGrowth",
    "GrowthPoint",
    "GrowthResult",
    "LoadBlock",
    "get_crack_growth",
    "get_geometry_factor",
    "get_sif",
    "simulate_crack_growth",
]


@dataclass(frozen=True)
class LoadBlock:
    """One block of opening-load extrema in MPa and fractional cycles.

    The geometry defines the load. For SC04, use internal pressure.
    """

    minimum: float
    maximum: float
    cycles: float


@dataclass(frozen=True)
class GrowthPoint:
    """Accepted state at a cumulative cycle count in a zero-based load block."""

    cycles: float
    sizes: tuple[float, ...]
    k_min: tuple[float, ...]
    k_max: tuple[float, ...]
    block: int


@dataclass(frozen=True)
class GrowthResult(PlotMixin):
    """Accepted points and the reason propagation ended."""

    history: tuple[GrowthPoint, ...]
    termination: str
    dimension_names: tuple[str, ...] = field(
        default=(), compare=False, repr=False
    )

    @property
    def final_cycles(self) -> float:
        """Return the cycle count of the last accepted state, or zero."""
        return self.history[-1].cycles if self.history else 0.0

    def plot(
        self,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        label: str | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the accepted crack dimensions against cumulative cycles.

        Use `label` as a legend prefix when overlaying several simulations.
        """
        fig, ax = make_axes(fig, ax)
        ax.set(xlabel="Cycles", ylabel="Crack dimension (mm)")
        if not self.history:
            if not ax.has_data():
                ax.set_title("No accepted crack states")
            return fig, ax

        dimensions = self.dimension_names or (
            ("Half-length",)
            if len(self.history[0].sizes) == 1
            else ("Depth", "Half-length")
        )
        cycles = [point.cycles for point in self.history]
        for index, name in enumerate(dimensions):
            ax.plot(
                cycles,
                [point.sizes[index] for point in self.history],
                marker="o" if len(cycles) == 1 else None,
                label=f"{label} · {name}" if label else name,
            )
        ax.legend()
        return fig, ax


def simulate_crack_growth(
    geometry: OrderedCrackGeometry,
    curve: NasgroCurve | ParisCurve,
    loads: Sequence[LoadBlock],
    *,
    max_cycle_step: float,
    length_tolerance: float,
    cycle_tolerance: float,
    max_trials: int,
) -> GrowthResult:
    """Propagate a crack through the load blocks in the supplied order.

    Use MPa, mm and MPa sqrt(mm) throughout. Controls set the maximum step
    in cycles, absolute step error in mm, terminal bracket width in cycles and
    total number of trial steps. History contains accepted states. At a
    geometry or toughness limit, its last state is on the admissible side
    of the bracket. For SC01, the NASFLA free-surface correction scales the
    intensity range for growth at the surface tip. History reports applied
    intensities.

    Paris and piecewise Paris use the intensity range. Walker uses the
    ratio from each block and applies the zero-ratio threshold to the
    equivalent range. The Walker exponent must be between zero and one.
    For Paris and Walker, supply fracture toughness through ``critical``.
    All models stop when the applied maximum intensity reaches toughness
    at any tip.
    """
    if not isinstance(geometry, OrderedCrackGeometry):
        raise TypeError("expected a supported crack geometry")
    if isinstance(curve, NasgroCurve):
        parameters = astuple(curve)
    elif isinstance(curve, ParisCurve):
        parameters = (
            curve._growth_parameters()
        )  # pylint: disable=protected-access
    else:
        raise TypeError("expected a ParisCurve, WalkerCurve or NasgroCurve")
    section, initial, names = (
        geometry._growth_state()
    )  # pylint: disable=protected-access
    dimensions = len(names)
    raw, termination = ordered_growth(
        section,
        initial,
        parameters,
        [(load.minimum, load.maximum, load.cycles) for load in loads],
        (max_cycle_step, length_tolerance, cycle_tolerance, max_trials),
    )
    history = tuple(
        GrowthPoint(
            cycles,
            tuple(sizes[:dimensions]),
            tuple(k_min[:dimensions]),
            tuple(k_max[:dimensions]),
            block,
        )
        for cycles, sizes, k_min, k_max, block in raw
    )
    return GrowthResult(history, termination, names)
