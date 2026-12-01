# Packages from the Python Standard Library
import abc
from functools import wraps

# Packages from non-standard libraries
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike
from pydantic.dataclasses import dataclass
from pydantic.types import PositiveFloat

# Local imports
from ..plotting import PlotMixin
from ..utils import make_axes


def kwargs_only(cls):
    """Decorator to make a class's __init__ method accept only keyword
    arguments.

    This is useful for dataclasses, which by default accept positional
    arguments.
    """
    old_init = cls.__init__

    @wraps(old_init)
    def new_init(self, *args, **kwargs):
        if args:
            raise TypeError("This class only accepts keyword arguments.")
        old_init(self, **kwargs)

    cls.__init__ = new_init
    return cls


# @kwargs_only
@dataclass(repr=False)
class CrackGeometryMixin:
    """Mixin class to define the abstract methods for the
    AbstractCrackGeometry class.

    Parameters
    ----------
    initial_depth : float
        The initial depth of the crack.
    """

    initial_depth: PositiveFloat
    # crack_depth_: Optional[TypedArray] = None
    # count_cycle_: Optional[TypedArray] = None
    # sif_: Optional[TypedArray] = None
    # final_cycles_: Optional[PositiveFloat] = None


class AbstractCrackGeometry(
    CrackGeometryMixin, PlotMixin, metaclass=abc.ABCMeta
):
    """Abstract class to initalise and store the crack geometry data."""

    def __str__(self) -> str:

        str_ = "\n".join(
            [
                f"{self.__class__.__name__}(",
                f"  _id={self._id},",
                f"  initial_depth={self.initial_depth},",
                ")",
            ]
        )
        return str_

    def __repr__(self) -> str:
        return self.__str__()

    @property
    @abc.abstractmethod
    def _id(self) -> property:
        """Get the ID of the crack geometry."""

    # @property
    # def crack_depth(self) -> Optional[TypedArray]:
    #     """Get the crack_depth. This is the result of an analysis."""
    #     return self.crack_depth_

    # @crack_depth.setter
    # def crack_depth(self, value: TypedArray) -> None:
    #     """Set the crack_depth. This is the result of an analysis."""
    #     self.crack_depth_ = value

    # @crack_depth.deleter
    # def crack_depth(self) -> None:
    #     """Delete the crack_depth."""
    #     del self.crack_depth_

    # @property
    # def count_cycle(self) -> Optional[TypedArray]:
    #     """Get the count_cycle. This is the result of an analysis."""
    #     return self.count_cycle_

    # @count_cycle.setter
    # def count_cycle(self, value: TypedArray) -> None:
    #     """Set the count_cycle. This is the result of an analysis."""
    #     self.count_cycle_ = value

    # @count_cycle.deleter
    # def count_cycle(self) -> None:
    #     """Delete the count_cycle."""
    #     del self.count_cycle_

    # @property
    # def sif(self) -> Optional[TypedArray]:
    #     """Get the sif. This is the result of an analysis."""
    #     return self.sif_

    # @sif.setter
    # def sif(self, value: TypedArray) -> None:
    #     """Set the sif. This is the result of an analysis."""
    #     self.sif_ = value

    # @sif.deleter
    # def sif(self) -> None:
    #     """Delete the sif."""
    #     del self.sif_

    # @property
    # def final_cycles(self) -> Optional[PositiveFloat]:
    #     """Get the final_cycles. This is the result of an analysis."""
    #     return self.final_cycles_

    # @final_cycles.setter
    # def final_cycles(self, value: PositiveFloat) -> None:
    #     """Set the final_cycles. This is the result of an analysis."""
    #     self.final_cycles_ = value

    # @final_cycles.deleter
    # def final_cycles(self) -> None:
    #     """Delete the final_cycles."""
    #     del self.final_cycles_


class TabulatedGeometryFactor(AbstractCrackGeometry):
    """One growing crack dimension with measured or computed geometry factors.

    Use with `get_crack_growth`. The solver interpolates the factor
    linearly, evaluates ΔK = Δσ Y(a) √(πa), and stops at the last depth
    in the table. Supply depths in the length unit used by the Paris curve.

    Parameters
    ----------
    initial_depth : float
        Initial crack dimension inside the table, below its last depth.
    depths : array-like
        Positive, strictly increasing crack dimensions.
    factors : array-like
        Positive, dimensionless geometry factors at the supplied depths.
    """

    _id = property(lambda _: "TABULATED")

    def __init__(
        self, initial_depth: float, depths: ArrayLike, factors: ArrayLike
    ) -> None:
        super().__init__(initial_depth=initial_depth)
        self.depths = np.array(depths, dtype=float, copy=True)
        self.factors = np.array(factors, dtype=float, copy=True)
        if (
            self.depths.ndim != 1
            or self.depths.size < 2
            or self.depths.shape != self.factors.shape
        ):
            raise ValueError("Provide at least two depth and factor pairs.")
        if (
            not np.all(np.isfinite(self.depths) & (self.depths > 0))
            or not np.all(np.isfinite(self.factors) & (self.factors > 0))
            or not np.all(np.diff(self.depths) > 0)
        ):
            raise ValueError(
                "Depths must increase and all values must be "
                "positive and finite."
            )
        if not self.depths[0] <= self.initial_depth < self.depths[-1]:
            raise ValueError(
                "Initial depth must lie below the end of the factor table."
            )
        self.depths.setflags(write=False)
        self.factors.setflags(write=False)

    def plot(
        self, fig: Figure | None = None, ax: Axes | None = None
    ) -> tuple[Figure, Axes]:
        """Plot the factors and show the initial depth in a schematic inset."""
        fig, ax = make_axes(fig, ax)
        ax.plot(self.depths, self.factors, label="Tabulated factor")
        ax.axvline(self.initial_depth, linestyle="--", label="Initial depth")
        ax.set(xlabel="Crack dimension", ylabel="Geometry factor")
        ax.legend()
        section = ax.inset_axes([0.12, 0.13, 0.26, 0.31])
        plot_surface_depth(section, self.initial_depth)
        return fig, ax


def plot_surface_depth(ax: Axes, depth: float) -> None:
    """Draw a surface and mark the known depth on a schematic section."""
    ax.axhline(0.0, color="black")
    ax.plot([0, 0], [0, depth], "o-", color="firebrick")
    ax.set(ylabel="Depth", title=f"Initial depth {depth:g}")
    ax.xaxis.set_visible(False)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()


@dataclass(repr=False)
class InfiniteSurface(AbstractCrackGeometry):
    """Class to initalise and store the crack geometry data on a
    flat infinite surface, as per standard Paris' law.

    Attributes
    ----------
    initial_depth : float
        The initial depth of the crack.
    """

    _id = property(lambda _: "INF_SUR_00")

    def plot(
        self, fig: Figure | None = None, ax: Axes | None = None
    ) -> tuple[Figure, Axes]:
        """Draw a depth-only schematic of the crack at the infinite surface."""
        fig, ax = make_axes(fig, ax)
        plot_surface_depth(ax, self.initial_depth)
        return fig, ax

    # @property
    # def geometry_factor(self) -> np.ndarray:
    #     """Get the geometric factor. This should be a function of the crack
    #     size. The default value is an empty array."""
    #     return np.empty(0)

    # @property
    # def crack_depth(self) -> np.ndarray:
    #     """Get the crack_depth. This is the result of an analysis."""
    #     return np.empty(0)

    # @property
    # def stress_intensity_factor(self) -> np.ndarray:
    #     """Get the stress intensity factor. This is the result of an
    #     analysis."""
    #     return np.empty(0)

    # @property
    # def count_cycle(self) -> np.ndarray:
    #     """Get the growth cycles. This is the result of an analysis."""
    #     return np.empty(0)

    # @property
    # def final_cycles(self) -> Optional[PositiveFloat]:
    #     """Get the final cycles. This is the result of an analysis."""

    # @property
    # def final_depth(self) -> Optional[PositiveFloat]:
    #     """Get the final crack depth. This is the result of an analysis."""
