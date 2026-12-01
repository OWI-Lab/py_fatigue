# -*- coding: utf-8 -*-

"""Paris, Walker and NASGRO crack growth curves."""

# Standard "from" imports
from collections.abc import Collection
from dataclasses import astuple, dataclass
from functools import partial
from typing import Any, List, Optional, Tuple, Union

# Standard imports
import abc
import io

# import itertools
# import warnings

# Non-standard imports
import matplotlib.figure
import matplotlib.axis
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import ArrayLike, NDArray

# py_fatigue imports
from .._rust import (
    evaluate_curve,
    nasgro_long_crack_rate,
    nasgro_rate,
    nasgro_sif,
)
from ..plotting import PlotMixin, _CurveScale, _plot_curve
from ..utils import make_axes, calc_slope_intercept
from ..material.sn_curve import (
    _set_color,
    _get_name,
    _check_param_couple_types,
    ensure_array,
)


class AbstractCrackGrowthCurve(metaclass=abc.ABCMeta):
    """Abstract Paris curve. It also implements mean stress effect according
    to Walker's model.
    Concrete subclasses should define methods:

        _ `_repr_svg_`
        - `format_name`
        - `get_knee_sif`
        - `get_knee_growth_rate`
        - `get_sif`
        - `get_growth_rate`
    """

    # pylint: disable=too-many-instance-attributes
    # pylint: disable=too-many-positional-arguments
    # pylint: disable=too-many-arguments
    # Eight is reasonable in this case.

    def __init__(
        self,
        slope: Union[int, float, list, np.ndarray],
        intercept: Union[int, float, list, np.ndarray],
        threshold: Union[int, float] = 0,
        critical: Union[int, float] = np.inf,
        environment: Optional[str] = None,
        curve: Optional[str] = None,
        norm: Optional[str] = None,
        unit_string: str = "MPa √mm",
        color: Union[str, None] = None,
    ) -> None:
        """Define crack growth rate curve (Paris' law).
        See class docstring for more information.

        Parameters
        ----------
        slope : Union[int, float, list, np.ndarray]
            Paris curve slope
        intercept : Union[int, float, list, np.ndarray]
            crack growth rate axis intercept
        threshold : Union[int, float]
            propagation threshold, below which crack growth rate is null
        critical : Union[int, float]
            critical propagation stress intensity factor, imminent failure
        load_ratio : Union[int, float]
            load ratio. Used for mean stress-corrected Paris' law
        walker_exponent : Union[int, float]
            Walker's exponent. Used for mean stress-corrected Paris' law
        environment : str, optional
            Paris' law envirnoment, by default None
        curve : str, optional
            Paris' law category, by default None
        norm : str, optional
            Paris' law norm, by default None
        unit_string : str, optional
            units, by default "MPa"
        color : str, optional
            RGBS or HEX string for color, by default None
        """
        self.color, self.id = _set_color(color)
        self.norm = norm
        self.environment = environment
        self.curve = curve
        self.name = _get_name(curve, environment, norm)
        self.__slope, self.__intercept = _check_param_couple_types(
            slope, intercept
        )
        self.__linear = len(self.slope) == 1
        self.__threshold = threshold
        self.__critical = critical
        self.__unit = unit_string

    @classmethod
    @abc.abstractmethod
    def from_knee_points(
        cls,
        knee_sif: Union[np.ndarray, List[float]],
        knee_growth_rate: Union[np.ndarray, List[float]],
        environment: Optional[str] = None,
        curve: Optional[str] = None,
        norm: Optional[str] = None,
        unit_string: str = "MPa √mm",
        color: Union[str, None] = None,
    ) -> "AbstractCrackGrowthCurve":
        """Create a Paris curve from a set of knee points, i.e. build slopes
        and intercepts from pairs of SIF and crack growth rate. The first
        and last knee points are used to set the threshold and critical
        SIF values."""

    def __str__(self) -> str:
        """Crack growth curve __str__ method

        Returns:
            str: Crack growth curve string description
        """
        return self.name

    def __eq__(self, other: object) -> bool:
        """Compare different crack growth curves and assert that they
        contain same attributes values
        """
        if self.__class__ != other.__class__:
            return False

        def compare_exact(first, second):
            """Return whether two dicts of arrays are exactly equal"""
            if first.keys() != second.keys():
                return False
            return all(np.array_equal(first[key], second[key]) for key in first)

        return compare_exact(self.__dict__, other.__dict__)

    @property
    def linear(self) -> bool:
        """Preventing attribute modification outside of constructor

        Returns:
            bool: Is it a linear Paris' law?
        """
        return self.__linear

    @property
    def slope(self) -> np.ndarray:
        """Preventing attribute modification outside of constructor

        Returns:
            np.ndarray: Slope
        """
        return self.__slope

    @property
    def intercept(self) -> np.ndarray:
        """Preventing attribute modification outside of constructor

        Returns:
            np.ndarray: Intercept
        """
        return self.__intercept

    @property
    def threshold(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Threshold SIF
        """
        return self.__threshold

    @property
    def critical(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Critical SIF
        """
        return self.__critical

    @property
    def unit(self) -> str:
        """Preventing attribute modification outside of constructor

        Returns:
            unit: Units of measure, by default "MPa"
        """
        return self.__unit

    @abc.abstractmethod
    def format_name(self, html_format: bool = False) -> None:
        """Reformat ParisCurve name.

        Parameters
        ----------
        html_format : bool, optional
            Choose whether the name format shall be HTML or not,
            by default True
        """

    @property
    @abc.abstractmethod
    def threshold_growth_rate(self) -> float:
        """Calculates the crack growth rate at threshold, if threshold
        SIF is defined.

        Returns
        -------
        float
            threshold crack growth rate
        """

    @property
    @abc.abstractmethod
    def critical_growth_rate(self) -> float:
        """Calculates the crack growth rate at critical, if critical
        SIF is defined.

        Returns
        -------
        float
            critical crack growth rate
        """

    @abc.abstractmethod
    def get_knee_growth_rate(
        self,
        check_knee: Optional[Collection] = None,
        significant_digits: int = 2,
    ) -> np.ndarray:
        """Calculates the crack growth rate at the knee, if the Paris'
        law is more than linear.

        Parameters
        ----------
        check_knee : Collection, optional
            Iterable of SIF values to check for the knee, by default None
        significant_digits : int, optional
            Number of significant digits to round the knee to, by default 2

        Returns
        -------
        1darray
            knee crack growth rate
        """

    @abc.abstractmethod
    def get_knee_sif(
        self,
        check_knee: Optional[Collection] = None,
        significant_digits: int = 2,
    ) -> np.ndarray:
        """Calculates the SIF at the knee, if the Paris' law is more
        than linear.

        Parameters
        ----------
        check_knee : iterable, optional
            SIF values to check the knee SIF against, by default None
        significant_digits : int, optional
            number of significant digits to check the knee SIF against,
            by default 2

        Returns
        -------
        np.ndarray
            knee SIF
        """

    @abc.abstractmethod
    def get_growth_rate(
        self, sif_range: Union[int, float, list, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Return cycles value(s) for stress range(s).

        Parameters
        ---------
        sif_range: int or float or list or 1darray
           SIF range(s) to find the corresponding
           crack growth rate(s) for.

        Returns
        -------
        float or 1darray
            crack growth rate(s) for the
            SIF range(s) indicating `sif_range`.
        """

    @abc.abstractmethod
    def get_sif(
        self, growth_rate: Union[int, float, list, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Return SIF range(s) for the endurance(s) N.

        Parameters
        ---------
        cycles : int or float or list or 1darray
            crack growth rate(s) to find the
            corresponding SIF range(s) for.

        Returns
        -------
        float or 1darray
            SIF range(s) for corresponding
            crack growth rate(s).
        """


class ParisCurve(AbstractCrackGrowthCurve, PlotMixin):
    """Define a crack growth curve in the form of Paris' law that can
    have an arbitrary number of slopes/intercepts as well as a
    threshold and critical stress intensity factor. For example:

    >>> #
    >>> #         ^                log da/dN - log ΔK
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                             *  .
    >>> #         │                          *  │  .
    >>> #         │                       *     │ m2
    >>> #         │                    *        │  .
    >>> #         │                 *-----------┘  .
    >>> #         │              *                 .
    >>> #         │           .*│                  .
    >>> #         │        . *  │ m1               .
    >>> #         │     .  *    │                  .
    >>> #         │  .   *------┘                  .
    >>> # (da/dN)1+    *                           .
    >>> #         │  . *                           .
    >>> #         │.   *                           .
    >>> # (da/dN)2+----|---------------------------|--------------->
    >>> #             ΔK0                         ΔKc
    >>> #                          Stress intensity range

    The slope–intercept pairs `((m1, a1), (m2, a2))` define the
    Paris segments in log–log space. The threshold and critical stress
    intensities bound the curve. The critical intensity defaults to infinity.

    !!! note

        Use `WalkerCurve` to apply a mean stress correction. The default
        load ratio is zero, so the reference Paris curve is recovered.

    Example
    -------

    >>> from py_fatigue import ParisCurve
    >>> import numpy as np

    >>> # Define a Paris' law with 5 slopes and 5 intercepts
    >>> SIF = np.linspace(1,2500, 300)
    >>> SLOPE_5 = np.array([2.88, 5.1, 8.16, 5.1, 2.88])
    >>> INTERCEPT_5 = np.array([1E-16, 1E-20, 1E-27, 1E-19, 1E-13])
    >>> THRESHOLD = 20
    >>> CRITICAL = 2000

    >>> pc = ParisCurve(
    ...     slope=SLOPE_5, intercept=INTERCEPT_5,
    ...     threshold=THRESHOLD, critical=CRITICAL, norm="The norm",
    ...     environment="Environment", curve="nr. 4",
    ... )
    >>> np.round(pc.get_knee_sif(), 4).tolist()
    [63.358, 193.9017, 411.5088, 504.3159]

    """

    # pylint: disable=too-many-arguments
    # pylint: disable=too-many-positional-arguments

    def __init__(
        self,
        slope: Union[int, float, list, np.ndarray],
        intercept: Union[int, float, list, np.ndarray],
        threshold: Union[int, float] = 0,
        critical: Union[int, float] = np.inf,
        load_ratio: Union[int, float] = 0,
        walker_exponent: Union[int, float] = 0,
        environment: Optional[str] = None,
        curve: Optional[str] = None,
        norm: Optional[str] = None,
        unit_string: str = "MPa √mm",
        color: Union[str, None] = None,
    ) -> None:
        """Define crack growth rate curve (Paris' law).
        See class docstring for more information.

        Parameters
        ----------
        slope : Union[int, float, list, np.ndarray]
            Paris curve slope
        intercept : Union[int, float, list, np.ndarray]
            crack growth rate axis intercept
        threshold : Union[int, float]
            propagation threshold, below which crack growth rate is null
        critical : Union[int, float]
            critical propagation stress intensity factor, imminent failure
        load_ratio : Union[int, float]
            Accepted for compatibility. Use WalkerCurve to set the load ratio.
        walker_exponent : Union[int, float]
            Accepted for compatibility. Use WalkerCurve to set the exponent.
        environment : str, optional
            Paris' law envirnoment, by default None
        curve : str, optional
            Paris' law category, by default None
        norm : str, optional
            Paris' law norm, by default None
        unit_string : str, optional
            units, by default "MPa √mm"
        color : str, optional
            RGBS or HEX string for color, by default None
        """
        _ = (load_ratio, walker_exponent)
        super().__init__(
            slope=slope,
            intercept=intercept,
            threshold=threshold,
            critical=critical,
            environment=environment,
            curve=curve,
            norm=norm,
            unit_string=unit_string,
            color=color,
        )
        self.__threshold = threshold
        self.__critical = critical

    @classmethod
    def from_knee_points(
        cls,
        knee_sif: Union[np.ndarray, List[float]],
        knee_growth_rate: Union[np.ndarray, List[float]],
        environment: Optional[str] = None,
        curve: Optional[str] = None,
        norm: Optional[str] = None,
        unit_string: str = "MPa √mm",
        color: Union[str, None] = None,
    ) -> "ParisCurve":
        """Create a Paris curve from a set of knee points, i.e. build slopes
        and intercepts from pairs of SIF and crack growth rate. The first
        and last knee points are used to set the threshold and critical
        SIF values.

        Parameters
        ----------
        knee_sif : Union[np.ndarray, List[float]]
            SIF values at the knee
        knee_growth_rate : Union[np.ndarray, List[float]]
            crack growth rate at the knee
        environment : str, optional
            Paris' law environment, by default None
        curve : str, optional
            Paris' law category, by default None
        norm : str, optional
            Paris' law norm, by default None
        unit_string : str, optional
            units, by default "MPa"
        color : str, optional
            RGBS or HEX string for color, by default None

        Returns
        -------
        ParisCurve
            Paris curve instance
        """
        # We first need to prepend the threshold (x,y) and append the critical
        # (x, y) pairs
        _s, _i = calc_slope_intercept(
            np.log(knee_sif), np.log(knee_growth_rate)
        )

        return cls(
            slope=_s,
            intercept=np.exp(_i),
            threshold=np.min(knee_sif),
            critical=np.max(knee_sif),
            environment=environment,
            curve=curve,
            norm=norm,
            unit_string=unit_string,
            color=color,
        )

    def _repr_svg_(self) -> str:  # pragma: no cover
        fig, ax = self.plot()
        # fig.dpi = 100
        fig.set_figheight(5)
        fig.set_figwidth(7)
        max_x = np.max(ax.lines[0].get_xdata())
        max_y = np.max(ax.lines[0].get_ydata())
        cg_unit = "[L][CYCLE]$^{-1}$"
        if "√" in self.unit:
            split_unit = self.unit.split("√")
            cg_unit = "/".join((split_unit[1], "cycle"))

        ann_1 = f"{self.name},\nSlope: {[round(s, 2) for s in self.slope]}"
        ann_2 = f"Intercept: {[f'{i:.2E}' for i in self.walker_intercept]}".replace(  # noqa: E501
            "'", ""
        )
        ann_3 = f"Threshold: {self.threshold:.2f} {cg_unit}"
        ann_4 = f"Critical: {self.critical:.2f}, {self.unit}"
        annotation = "\n".join((ann_1, ann_2, ann_3, ann_4))
        ax.text(
            1.5 * max_x,
            max_y,
            annotation,
            horizontalalignment="left",
            verticalalignment="top",
            color="#435580",
            bbox={
                "facecolor": "#FFF",
                "alpha": 0.95,
                "pad": 10,
                "edgecolor": "#0E76BC",
            },
            fontsize=8,
            fontweight="semibold",
        )
        if not self.linear:
            knee_zip = zip(self.get_knee_sif(), self.get_knee_growth_rate())
            for j, (knee_sif, knee_gr) in enumerate(knee_zip):
                annotation = (
                    f"Knee {j + 1}: ({round(knee_sif, 2)}, {knee_gr:.2E})"
                )
                ax.plot(knee_sif, knee_gr, "o", color="#C40000")
                for item in (
                    [ax.title, ax.xaxis.label, ax.yaxis.label]
                    + ax.get_xticklabels()
                    + ax.get_yticklabels()
                ):
                    item.set_fontsize(10)
                ax.text(
                    1.1 * knee_sif,
                    self.get_growth_rate(knee_sif),
                    annotation,
                    horizontalalignment="left",  # if j % 2 == 0 else "left",
                    verticalalignment="center",
                    fontsize=8,
                    color="#C40000",
                )
        if self.critical < np.inf:
            annotation = (
                f"Critical: ({round(self.critical, 2)}, "
                + f"{self.critical_growth_rate:.2E})"
            )
            ax.plot(
                self.critical, self.critical_growth_rate, "d", color="#435580"
            )
            ax.text(
                0.9 * self.critical,
                self.critical_growth_rate,
                annotation,
                horizontalalignment="right",
                verticalalignment="center",
                fontsize=8,
                color="#435580",
            )
        if self.threshold > 0:
            annotation = (
                f"Threshold: ({round(self.threshold, 2)}, "
                + f"{self.threshold_growth_rate:.2E})"
            )
            ax.plot(
                self.threshold,
                self.threshold_growth_rate,
                "d",
                color="#435580",
            )
            ax.text(
                1.1 * self.threshold,
                self.threshold_growth_rate,
                annotation,
                horizontalalignment="left",
                verticalalignment="center",
                fontsize=8,
                color="#435580",
            )
        fig.tight_layout()

        output = io.BytesIO()
        fig.savefig(output, format="svg")
        data = output.getvalue()  # .encode('utf-8') doesn't change anything
        plt.close(fig)
        return data.decode("utf-8")

    def format_name(self, html_format: bool = False) -> None:
        if not html_format:
            self.name = self.name.replace("<br> ", "\n")
        else:
            self.name = self.name.replace("\n", "<br> ")

    @property
    def load_ratio(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Load ratio
        """
        return 0

    @property
    def walker_exponent(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Walker's exponent
        """
        return 0

    @property
    def walker_intercept(self) -> np.ndarray:
        """Return the uncorrected intercept of the Paris curve."""
        return self.intercept

    @property
    def threshold(self) -> Union[int, float]:
        """

        Returns:
            Union[int, float]: Threshold SIF
        """
        return self.__threshold * (1 - self.load_ratio) ** (
            1 - self.walker_exponent
        )

    @property
    def critical(self) -> Union[int, float]:
        """

        Returns:
            Union[int, float]: Critical SIF
        """
        return self.__critical * (1 - self.load_ratio) ** (
            1 - self.walker_exponent
        )

    def _growth_parameters(
        self,
    ) -> tuple[
        list[float], list[float], list[float], tuple[float, float], float
    ]:
        """Prepare the zero-ratio curve for the load-block integrator."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            knees = _growth_knees(self.slope, self.intercept)
        exponent = (
            self.walker_exponent if isinstance(self, WalkerCurve) else 1.0
        )
        return (
            self.slope.tolist(),
            self.intercept.tolist(),
            knees.tolist(),
            (self.__threshold, self.__critical),
            exponent,
        )

    @property
    def threshold_growth_rate(self) -> float:
        """Calculates the crack growth rate at threshold, if threshold
        SIF is defined.

        Returns
        -------
        float
            threshold crack growth rate
        """
        return self.get_growth_rate(self.threshold)[0]

    @property
    def critical_growth_rate(self) -> float:
        """Calculates the crack growth rate at critical, if critical
        SIF is defined.

        Returns
        -------
        float
            critical crack growth rate
        """
        return self.get_growth_rate(self.critical)[0]

    def get_knee_growth_rate(
        self,
        check_knee: Optional[Collection] = None,
        significant_digits: int = 2,
    ) -> np.ndarray:
        """Calculates the crack growth rate at the knee, if the Paris'
        law is more than linear.

        Parameters
        ----------
        check_knee : Iterable, optional
            Iterable of SIF values to check for the knee, by default None
        significant_digits : int, optional
            Number of significant digits to round the knee to, by default 2

        Returns
        -------
        np.ndarray
            knee crack growth rate
        """
        knee_growth_rate = np.empty(
            self.walker_intercept.size - 1, dtype=np.float64
        )
        if not self.linear:
            for i in range(self.walker_intercept.size - 1):
                m_i = self.slope[i + 1] / (self.slope[i + 1] - self.slope[i])
                m_i_p_1 = self.slope[i] / (self.slope[i + 1] - self.slope[i])
                knee_growth_rate[i] = (
                    self.walker_intercept[i] ** m_i
                    / self.walker_intercept[i + 1] ** m_i_p_1
                )
            if check_knee is not None:
                try:
                    iter(check_knee)
                except TypeError:
                    check_knee = np.asarray([check_knee])
                else:
                    check_knee = np.asarray(check_knee)
                if len(check_knee) != len(self.slope) - 1:  # type: ignore
                    raise ValueError(
                        f"{len(self.slope) - 1} knee points expected"
                    )
                check_knee_growth_rate = self.get_growth_rate(check_knee)
                _ = [
                    np.testing.assert_approx_equal(  # type: ignore
                        c_k_s, k_s, significant=significant_digits
                    )
                    for c_k_s, k_s in zip(
                        check_knee_growth_rate, knee_growth_rate
                    )
                ]
        else:
            if check_knee is not None:
                raise ValueError("0 knee points expected")
        return knee_growth_rate

    def get_knee_sif(
        self,
        check_knee: Optional[Collection] = None,
        significant_digits: int = 2,
    ) -> np.ndarray:
        """Calculates the SIF at the knee, if the Paris' law is more
        than linear.

        Parameters
        ----------
        check_knee : iterable, optional
            SIF values to check the knee SIF against, by default None
        significant_digits : int, optional
            number of significant digits to check the knee SIF against,
            by default 2

        Returns
        -------
        np.ndarray
            knee SIF
        """
        knee_sif = np.empty(self.walker_intercept.size - 1)
        if not self.linear:
            if self.walker_intercept.size > 1:
                for i in range(self.walker_intercept.size - 1):
                    knee_sif[i] = (
                        self.walker_intercept[i] / self.walker_intercept[i + 1]
                    ) ** (1 / (self.slope[i + 1] - self.slope[i]))
            if check_knee is not None:
                try:
                    len(check_knee)
                except TypeError:
                    check_knee = np.asarray([check_knee])
                else:
                    check_knee = np.asarray(check_knee)
                if len(check_knee) != len(self.slope) - 1:  # type: ignore
                    raise ValueError(
                        f"{len(self.slope) - 1} knee points expected"
                    )
                _ = [
                    np.testing.assert_approx_equal(  # type: ignore
                        c_k_s, k_s, significant=significant_digits
                    )
                    for c_k_s, k_s in zip(check_knee, knee_sif)  # type: ignore
                ]
        else:
            if check_knee is not None:
                raise ValueError("0 knee points expected")
        return knee_sif

    @ensure_array
    def get_growth_rate(
        self, sif_range: Union[int, float, list, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return _calc_growth_rate(
            sif_range,
            self.slope,
            self.walker_intercept,
            self.threshold,
            self.critical,
        )

    @ensure_array
    def get_sif(
        self, growth_rate: Union[int, float, list, np.ndarray]
    ) -> Union[float, np.ndarray]:
        return _calc_sif(
            growth_rate,
            self.slope,
            self.walker_intercept,
            self.threshold,
            self.critical,
        )

    def plot(  # pragma: no cover
        self,
        sif: Optional[list] = None,
        growth_rate: Optional[list] = None,
        dataset_name: Optional[str] = None,
        dataset_color: str = "#000",
        fig: Optional[matplotlib.figure.Figure] = None,
        ax: Optional[matplotlib.axes.Axes] = None,  # type: ignore
        *,
        scale: _CurveScale = "loglog",
        **kwargs: Any,
    ) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:  # type: ignore
        """Use matplotlib to plot the Paris' law and a da/dN vs ΔK
        history dataset.

        Example
        -------

        Use matplotlib to plot the Paris' law and a da/dN vs ΔK history

        >>> curve = ParisCurve(slope=3.0, intercept=1e-12, threshold=10.0)
        >>> fig, ax = curve.plot()
        >>> plt.close(fig)

        Parameters
        ----------
        sif : list, optional
            SIF value(s) in the dataset,
            by default None
        growth_rate : list, optional
            Crack growth rate(s) in the dataset,
            by default None
        dataset_name : str, optional
            history dataset name, by default None
        dataset_color : str, optional
            history dataset color, by default "#000"
        fig : matplotlib.figure.Figure, optional
            figure object, by default None
        ax : matplotlib.axes.Axes, optional
            axis object, by default None
        scale : {"loglog", "semilogx", "semilogy"}, optional
            Axis scales, by default "loglog".
        **kwargs : Any, optional
            additional keyword arguments

        Returns
        -------
        matplotlib.figure.Figure, matplotlib.axes.Axes
            The figure and axes.
        """
        fig, ax = make_axes(fig, ax)
        sif_plot, growth_rate_plot = _paris_curve_data_points(self)

        _plot_curve(
            ax,
            sif_plot,
            growth_rate_plot,
            scale,
            label=self.name,
            color=self.color,
            **kwargs,
        )
        if sif is not None and growth_rate is not None:
            sif, growth_rate = _check_param_couple_types(sif, growth_rate)
            ax.plot(  # type: ignore
                sif,
                growth_rate,
                label=dataset_name,
                color=dataset_color,
                linewidth=1,
                marker="o",
                markersize=4,
            )

        ax.grid(which="both", linestyle=":")
        ax.set_xlabel(f"SIF range (ΔK), {self.unit}")  # type: ignore
        if "√" in self.unit:
            split_unit = self.unit.split("√")
            y_unit = "/".join((split_unit[1], "cycle"))
        else:
            y_unit = "[L][CYCLE]$^{-1}$"
        ax.set_ylabel(f"Crack growth rate (da/dN), {y_unit}")  # type: ignore

        return fig, ax


class WalkerCurve(ParisCurve):
    """Define a crack growth curve in the form of Paris' law that can
    have an arbitrary number of slopes/intercepts as well as a
    threshold and critical stress intensity factor. For example:

    >>> #
    >>> #         ^                log da/dN - log ΔK
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                                *
    >>> #         │                             *  .
    >>> #         │                          *  │  .
    >>> #         │                       *     │ m2
    >>> #         │                    *        │  .
    >>> #         │                 *-----------┘  .
    >>> #         │              *                 .
    >>> #         │           .*│                  .
    >>> #         │        . *  │ m1               .
    >>> #         │     .  *    │                  .
    >>> #         │  .   *------┘                  .
    >>> # (da/dN)1+    *                           .
    >>> #         │  . *                           .
    >>> #         │.   *                           .
    >>> # (da/dN)2+----|---------------------------|--------------->
    >>> #             ΔK0                         ΔKc
    >>> #                          Stress intensity range

    The slope–intercept pairs `((m1, a1), (m2, a2))` define the
    Paris segments in log–log space. The threshold and critical stress
    intensities bound the curve. The critical intensity defaults to infinity.

    !!! note

        The multiplier on each intercept is
        `(1 - load_ratio) ** (-slope * (1 - walker_exponent))`.
        The threshold and critical intensities scale by
        `(1 - load_ratio) ** (1 - walker_exponent)`.
        The default load ratio is zero, which recovers the Paris curve.

    Example
    -------

    >>> from py_fatigue import WalkerCurve
    >>> import numpy as np

    >>> # Define a Paris' law with 5 slopes and 5 intercepts
    >>> SIF = np.linspace(1,2500, 300)
    >>> SLOPE_5 = np.array([2.88, 5.1, 8.16, 5.1, 2.88])
    >>> INTERCEPT_5 = np.array([1E-16, 1E-20, 1E-27, 1E-19, 1E-13])
    >>> THRESHOLD = 20
    >>> CRITICAL = 2000

    >>> pc = WalkerCurve(
    ...     slope=SLOPE_5, intercept=INTERCEPT_5,
    ...     threshold=THRESHOLD, critical=CRITICAL, norm="The norm",
    ...     environment="Environment", curve="nr. 4",
    ... )
    >>> np.round(pc.get_knee_sif(), 4).tolist()
    [63.358, 193.9017, 411.5088, 504.3159]

    """

    def __init__(  # pylint: disable=R0913, R0917
        self,
        slope: Union[int, float, list, np.ndarray],
        intercept: Union[int, float, list, np.ndarray],
        threshold: Union[int, float] = 0,
        critical: Union[int, float] = np.inf,
        load_ratio: Union[int, float] = 0,
        walker_exponent: Union[int, float] = 0,
        environment: Optional[str] = None,
        curve: Optional[str] = None,
        norm: Optional[str] = None,
        unit_string: str = "MPa √mm",
        color: Union[str, None] = None,
    ) -> None:
        """Define crack growth rate curve (Paris' law).
        See class docstring for more information.

        Parameters
        ----------
        slope : Union[int, float, list, np.ndarray]
            Paris curve slope
        intercept : Union[int, float, list, np.ndarray]
            crack growth rate axis intercept
        threshold : Union[int, float]
            propagation threshold, below which crack growth rate is null
        critical : Union[int, float]
            critical propagation stress intensity factor, imminent failure
        load_ratio : Union[int, float]
            load ratio. Used for mean stress-corrected Paris' law
        walker_exponent : Union[int, float]
            Walker's exponent. Used for mean stress-corrected Paris' law
        environment : str, optional
            Paris' law envirnoment, by default None
        curve : str, optional
            Paris' law category, by default None
        norm : str, optional
            Paris' law norm, by default None
        unit_string : str, optional
            units, by default "MPa √mm"
        color : str, optional
            RGBS or HEX string for color, by default None
        """
        super().__init__(
            slope=slope,
            intercept=intercept,
            threshold=threshold,
            critical=critical,
            environment=environment,
            curve=curve,
            norm=norm,
            unit_string=unit_string,
            color=color,
        )

        self.__slope, self.__intercept = _check_param_couple_types(
            slope, intercept
        )
        self.__load_ratio = load_ratio
        self.__walker_exponent = walker_exponent

    @property
    def load_ratio(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Load ratio
        """
        return self.__load_ratio

    @load_ratio.setter
    def load_ratio(self, value: Union[int, float]) -> None:
        self.__load_ratio = value

    @property
    def walker_exponent(self) -> Union[int, float]:
        """Preventing attribute modification outside of constructor

        Returns:
            Union[int, float]: Walker's exponent
        """
        return self.__walker_exponent

    @walker_exponent.setter
    def walker_exponent(self, value: Union[int, float]) -> None:
        self.__walker_exponent = value

    @property
    def walker_correction(self) -> np.ndarray:
        """Return the Walker multiplier for each Paris intercept."""
        return (1 - self.__load_ratio) ** (
            -self.__slope * (1 - self.__walker_exponent)
        )

    @property
    def walker_intercept(self) -> np.ndarray:
        """Walker-corrected intercept.

        $$
        a_w = \\frac{a}{(1 - R)^{m(1 - \\gamma)}}
        $$

        Preventing attribute modification outside of constructor

        Returns:
            np.ndarray: Corrected intercept
        """
        return self.__intercept * self.walker_correction


@dataclass(frozen=True)
class NasgroCurve(PlotMixin):
    """NASGRO 3.0 equation for nonnegative stress ratios.

    Supply the calibrated C and n, threshold and toughness exponents p and q,
    long-crack threshold at R=0, threshold fanning constant, fixed toughness,
    Newman constraint factor and fitted maximum-to-flow stress ratio. Use
    MPa sqrt(mm) for stress intensity parameters and mm/cycle for growth rates.
    """

    coefficient: float
    exponent: float
    p: float  # pylint: disable=invalid-name
    q: float  # pylint: disable=invalid-name
    threshold_zero: float
    threshold_fanning: float
    toughness: float
    constraint: float
    peak_to_flow: float

    def get_growth_rate(
        self, length: float, k_min: float, k_max: float
    ) -> float:
        """Evaluate growth at a crack dimension and two stress intensities."""
        return nasgro_rate(astuple(self), length, k_min, k_max)

    def get_sif(
        self,
        growth_rate: ArrayLike,
        *,
        length: float | None = None,
        stress_ratio: float = 0.0,
    ) -> float | NDArray[np.float64]:
        """Invert the NASGRO equation for the stress-intensity range ΔK.

        Parameters
        ----------
        growth_rate : array_like
            Finite, nonnegative growth rates in mm per cycle.
        length : float, optional
            Fixed crack dimension in mm. Omit for the long-crack limit.
        stress_ratio : float, optional
            Fixed ratio K_min / K_max in [0, 1). The default is zero.

        Returns
        -------
        float or numpy.ndarray
            ΔK in MPa √mm, with the shape of the supplied rates. A zero
            rate returns zero. Recover K_max as ΔK / (1 - stress_ratio).

        Raises
        ------
        ValueError
            An input is outside its domain, or a rate cannot be attained
            below the material's toughness.
        ArithmeticError
            The equation exceeds floating-point range at the solution.

        Examples
        --------
        >>> material = NasgroCurve(
        ...     1e-10, 2.0, 0.5, 1.0, 25.0, 0.0, 500.0, 2.0, 0.3
        ... )
        >>> rate = material.get_growth_rate(4.0, 20.0, 100.0)
        >>> round(material.get_sif(rate, length=4.0, stress_ratio=0.2), 8)
        80.0
        """
        rates = np.asarray(growth_rate, dtype=np.float64)
        parameters = astuple(self)
        if rates.ndim == 0:
            return nasgro_sif(parameters, length, rates.item(), stress_ratio)
        values = np.fromiter(
            (
                nasgro_sif(parameters, length, rate, stress_ratio)
                for rate in rates.flat
            ),
            dtype=np.float64,
            count=rates.size,
        )
        return values.reshape(rates.shape)

    def plot(
        self,
        length: float | None = None,
        k_min: ArrayLike = 0.0,
        k_max: ArrayLike | None = None,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        scale: _CurveScale = "loglog",
    ) -> tuple[Figure, Axes]:
        """Plot NASGRO growth rate against maximum stress intensity.

        By default, show the long-crack reference curve at stress ratio R = 0.

        Parameters
        ----------
        length : float, optional
            Fixed crack dimension in mm for the short-crack threshold
            correction. Omit to use the long-crack limit.
        k_min : array_like, optional
            Fixed minimum intensity in MPa √mm, by default zero. With explicit
            sample arrays, supply one value or one per sample.
        k_max : array_like, optional
            Omit to sample up to the curve's toughness. A scalar sets the
            upper bound of the sweep. An array supplies exact sample points,
            each strictly below toughness. To plot one point, pass a
            one-element array.
        fig, ax : matplotlib.figure.Figure and matplotlib.axes.Axes, optional
            Existing figure and axes for overlays.
        scale : {"loglog", "semilogx", "semilogy"}, optional
            Axis scales, by default "loglog". Use "semilogx" to display
            zero growth on a linear rate axis.

        Returns
        -------
        tuple of Figure and Axes
            Figure and axes containing the sampled curve.
        """
        minimum = np.asarray(k_min, dtype=float)
        maxima = np.asarray(
            self.toughness if k_max is None else k_max, dtype=float
        )
        sweep = maxima.ndim == 0
        if sweep:
            if minimum.ndim != 0:
                raise ValueError("A sweep requires a scalar k_min.")
            lower, upper = minimum.item(), maxima.item()
            if not (
                np.isfinite(upper) and 0 <= lower < upper <= self.toughness
            ):
                raise ValueError(
                    "Require 0 <= k_min < sweep upper bound <= toughness."
                )
            samples = np.linspace(lower, upper, 201)
            maxima = np.unique(
                samples[(samples > lower) & (samples < self.toughness)]
            )
        if maxima.ndim != 1 or not maxima.size:
            raise ValueError("k_max must contain at least one intensity")
        minima = np.broadcast_to(minimum, maxima.shape)
        if length is None:
            rate_at = partial(nasgro_long_crack_rate, astuple(self))
            label = "NASGRO long-crack growth rate"
        else:
            rate_at = partial(self.get_growth_rate, length)
            label = "NASGRO growth rate"
        rates = [rate_at(lower, upper) for lower, upper in zip(minima, maxima)]
        fig, ax = make_axes(fig, ax)
        _plot_curve(
            ax,
            maxima,
            rates,
            scale,
            marker="o" if maxima.size == 1 else None,
            label=label,
            nonpositive="mask",
        )
        ax.set(
            xlabel="Maximum stress intensity (MPa √mm)",
            ylabel="Growth rate (mm/cycle)",
        )
        if ax.get_yscale() == "linear":
            ax.set_ylim(bottom=0)
        if sweep:
            left = lower if lower > 0 or scale == "semilogy" else None
            ax.set_xlim(left=left, right=upper)
            if upper == self.toughness:
                ax.axvline(
                    upper, color="0.4", linestyle="--", label="Toughness"
                )
        return fig, ax


def get_array_min(values):
    """Return the minimum value of a one-dimensional array."""
    return np.min(values)


def _growth_knees(
    slope: NDArray[np.float64], intercept: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the intersection intensity between consecutive power laws."""
    return (intercept[:-1] / intercept[1:]) ** (1 / np.diff(slope))


def _calc_growth_rate(sif, slope, intercept, threshold, critical):
    assert intercept.size > 0 and intercept.size == slope.size
    assert 0 <= threshold < critical <= np.inf
    knees = _growth_knees(slope, intercept)
    assert np.all(np.diff(knees) > 0), "Knee(s) are not ordered."
    return evaluate_curve(
        2,
        np.ascontiguousarray(sif, dtype=float),
        np.ascontiguousarray(slope, dtype=float),
        np.ascontiguousarray(intercept, dtype=float),
        np.ascontiguousarray(knees, dtype=float),
        (threshold, critical),
    )


def _calc_sif(growth_rate, slope, intercept, threshold, critical):
    assert intercept.size > 0 and intercept.size == slope.size
    assert 0 <= threshold < critical <= np.inf
    denominator = np.diff(slope)
    knees = intercept[:-1] ** (slope[1:] / denominator) / (
        intercept[1:] ** (slope[:-1] / denominator)
    )
    lower = intercept[0] * (0.9999999999999999 * threshold) ** slope[0]
    upper = intercept[-1] * (critical / 0.9999999999999999) ** slope[-1]
    assert np.all(
        np.diff(np.r_[lower, knees, upper]) > 0
    ), "Knee(s) not in between threshold and critical SIF."
    return evaluate_curve(
        3,
        np.ascontiguousarray(growth_rate, dtype=float),
        np.ascontiguousarray(slope, dtype=float),
        np.ascontiguousarray(intercept, dtype=float),
        np.ascontiguousarray(knees, dtype=float),
        (threshold, critical),
    )


def _paris_curve_data_points(pc: ParisCurve) -> tuple:
    """Draw Paris' curve data points, including possible knees and
    threshold/critical SIF.

    Parameters
    ----------
    pc : ParisCurve
        Instance of [`ParisCurve`][py_fatigue.ParisCurve]

    Returns
    -------
    tuple
        tuple of arrays
    """

    # if pc.threshold == 0 and pc.critical == np.inf:
    threshold: Union[int, float] = 1.0
    critical: Union[int, float] = 1000.0
    if pc.threshold > 0 and pc.critical < np.inf:
        threshold = pc.threshold
        critical = pc.critical
    if pc.threshold == 0 and pc.critical < np.inf:
        threshold = pc.critical / 100
        critical = pc.critical
    if pc.threshold > 0 and pc.critical == np.inf:
        threshold = pc.threshold
        critical = pc.threshold * 100

    sif_plot = np.logspace(
        np.log10(threshold), np.log10(0.999999999999 * critical), 20
    )  # 0.999999999999 to avoid rounding errors

    if not pc.linear:
        knee_sif = np.array(pc.get_knee_sif())
        knee_sif = knee_sif[
            (knee_sif > pc.threshold)
            & (knee_sif < 0.999999999999 * pc.critical)
        ]
        sif_plot = np.sort(np.append(sif_plot, knee_sif))
    growth_rate_plot = pc.get_growth_rate(sif_plot)
    if pc.threshold > 0:
        growth_rate_plot = np.hstack(
            [growth_rate_plot[0] / 10, growth_rate_plot]
        )
        sif_plot = np.hstack([pc.threshold, sif_plot])
    if pc.critical < np.inf:
        growth_rate_plot = np.hstack(
            [growth_rate_plot, growth_rate_plot[-1] * 10]
        )
        # Again, 0.999999999999 to avoid rounding errors
        sif_plot = np.hstack([sif_plot, 0.999999999999 * pc.critical])
    return sif_plot, growth_rate_plot
