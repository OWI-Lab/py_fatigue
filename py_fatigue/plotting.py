"""Interactive rendering for Py-Fatigue's Matplotlib plots."""

from collections.abc import Callable
import re
from typing import TYPE_CHECKING, Any, Literal, overload

from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from pyecharts import options as opts
from pyecharts.charts import Line, Page
from pyecharts.commons.utils import JsCode
from pyecharts.globals import Locale

_CurveScale = Literal["loglog", "semilogx", "semilogy"]
_SUPERSCRIPTS = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")
_SUBSCRIPTS = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
)
_MATH_SYMBOLS = {
    "Delta": "Δ",
    "Gamma": "Γ",
    "Pi": "Π",
    "Sigma": "Σ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "theta": "θ",
    "omega": "ω",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "leq": "≤",
    "geq": "≥",
    "infty": "∞",
    "sqrt": "√",
}


def _chart_text(text: str) -> str:
    """Translate common MathText labels to readable ECharts text."""

    def replace_math(match: re.Match[str]) -> str:
        math = re.sub(
            r"\\(?:mathrm|mathit|mathbf|text)\{([^{}]*)\}", r"\1", match[1]
        )
        math = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", math)
        math = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", math)
        math = re.sub(
            r"\\([A-Za-z]+)",
            lambda command: _MATH_SYMBOLS.get(command[1], command[1]),
            math,
        )
        math = re.sub(r"\\[,;:! ]", " ", math)
        return re.sub(r"([_^])(?:\{([^{}]*)\}|([^\s]))", replace_script, math)

    def replace_script(match: re.Match[str]) -> str:
        marker, group, single = match.groups()
        script = group if group is not None else single
        table = _SUBSCRIPTS if marker == "_" else _SUPERSCRIPTS
        if all(ord(char) in table for char in script):
            return script.translate(table)
        return f"{marker}({script})"

    return re.sub(r"(?<!\\)\$([^$]+)\$", replace_math, text)


def _plot_curve(
    ax: Axes, x: ArrayLike, y: ArrayLike, scale: _CurveScale, **kwargs: Any
) -> None:
    """Draw a curve and set both axes so overlays use the requested scales."""
    if scale == "loglog":
        ax.loglog(x, y, **kwargs)
    elif scale == "semilogx":
        ax.set_yscale("linear")
        ax.semilogx(x, y, **kwargs)
    elif scale == "semilogy":
        ax.set_xscale("linear")
        ax.semilogy(x, y, **kwargs)
    else:
        raise ValueError("scale must be 'loglog', 'semilogx', or 'semilogy'.")


class PlotMixin:
    """Give single-panel plot methods an ECharts counterpart."""

    if TYPE_CHECKING:
        plot: Callable[..., tuple[Figure, Axes]]

    def echarts(self, *args: Any, **kwargs: Any) -> Line:
        """Return a pyecharts chart using the same arguments as `plot()`."""
        open_figures = set(plt.get_fignums())
        fig, ax = self.plot(*args, **kwargs)
        try:
            return to_echarts(ax)
        finally:
            if getattr(fig, "number", None) not in open_figures:
                plt.close(fig)


@overload
def to_echarts(plot: Axes) -> Line:  # noqa: E704
    ...


@overload
def to_echarts(plot: Figure) -> Line | Page:  # noqa: E704
    ...


def to_echarts(plot: Figure | Axes) -> Line | Page:
    """Render a Py-Fatigue plot as an interactive pyecharts chart.

    Built-in chart controls use English.

    Parameters
    ----------
    plot : matplotlib.figure.Figure or matplotlib.axes.Axes
        Figure or axes containing lines, bars or scatter points.

    Returns
    -------
    pyecharts.charts.Line or pyecharts.charts.Page
        A chart for one panel or a page for multiple panels. Use
        `render()` to save HTML or `render_embed()` to embed it.

    Examples
    --------
    >>> from py_fatigue import SNCurve
    >>> from py_fatigue.plotting import to_echarts
    >>> fig, ax = SNCurve(slope=3.0, intercept=12.0).plot()
    >>> chart = to_echarts(fig)
    >>> chart.options["xAxis"][0]["type"]
    'log'
    """
    if isinstance(plot, Axes):
        return _axes_chart(plot)

    colorbars = {
        collection.colorbar.ax
        for ax in plot.axes
        for collection in ax.collections
        if collection.colorbar is not None
    }
    panels: list[tuple[Axes, Line]] = []
    for ax in plot.axes:
        if ax in colorbars:
            continue
        chart = _axes_chart(ax)
        for primary, primary_chart in panels:
            if (
                not ax.xaxis.get_visible()
                and ax.get_shared_x_axes().joined(primary, ax)
                and primary.get_position().bounds == ax.get_position().bounds
            ):
                axis = chart.options["yAxis"][0]
                axis["position"] = "right"
                primary_chart.options["yAxis"].append(axis)
                for series in chart.options["series"]:
                    series["yAxisIndex"] = 1
                primary_chart.options["series"].extend(chart.options["series"])
                primary_chart.options["legend"]["data"].extend(
                    chart.options["legend"]["data"]
                )
                primary_chart.options["grid"]["right"] = 105
                break
        else:
            panels.append((ax, chart))
    if len(panels) == 1:
        return panels[0][1]

    page = Page(is_remove_br=True, layout=Page.SimplePageLayout)
    for ax, chart in panels:
        spec = ax.get_subplotspec()
        if spec is not None:
            span = len(spec.colspan)
            chart.width = f"{100 * span / spec.get_gridspec().ncols:g}%"
        page.add(chart)
    return page


def _append_bar_series(ax: Axes, series: list[dict], legend: list[str]) -> None:
    """Add the Matplotlib bar containers to an ECharts panel."""
    for bars in ax.containers:
        if not isinstance(bars, BarContainer) or not bars.patches:
            continue
        name = _chart_text(bars.get_label())
        if not name.startswith("_"):
            legend.append(name)
        series.append(
            {
                "name": name if name in legend else f"Series {len(series) + 1}",
                "type": "bar",
                "barMaxWidth": 22,
                "barGap": "-100%",
                "data": [
                    [patch.get_x() + patch.get_width() / 2, patch.get_height()]
                    for patch in bars
                ],
                "itemStyle": {"color": to_hex(bars.patches[0].get_facecolor())},
            }
        )


def _axes_chart(ax: Axes) -> Line:
    """Convert one Matplotlib panel."""
    chart = Line(init_opts=opts.InitOpts(width="100%", height="400px"))
    chart.locale = Locale.EN
    x_limits = ax.get_xlim()
    y_limits = ax.get_ylim()
    tick_format = JsCode("""function (value) {
            const magnitude = Math.abs(value);
            if (magnitude > 0 && (magnitude < 0.001 || magnitude >= 1e6)) {
                const [mantissa, exponent] = value.toExponential(2).split('e');
                const superscripts = '⁰¹²³⁴⁵⁶⁷⁸⁹';
                const power = String(Number(exponent)).replace(
                    /[0-9-]/g, char => char === '-' ? '⁻' : superscripts[char]
                );
                return mantissa + '×10' + power;
            }
            return Number(value.toPrecision(6)).toString();
        }""")
    for name, axis, limits in (
        ("xAxis", ax.xaxis, x_limits),
        ("yAxis", ax.yaxis, y_limits),
    ):
        scale = axis.get_scale()
        if scale not in ("linear", "log"):
            raise ValueError(
                f"ECharts rendering does not support {scale!r} axes"
            )
        axis_opts = chart.options[name][0]
        axis_opts.update(
            type="log" if scale == "log" else "value",
            name=_chart_text(axis.get_label_text()),
            show=axis.get_visible(),
            nameLocation="middle",
            nameGap=36 if name == "xAxis" else 58,
            min=min(limits),
            max=max(limits),
            inverse=bool(limits[0] > limits[1]),
            axisLine={"onZero": False},
            splitLine={
                "show": any(line.get_visible() for line in axis.get_gridlines())
            },
            axisLabel={"hideOverlap": True, "formatter": tick_format},
        )

    title = _chart_text(ax.get_title())
    chart.options.update(
        animation=False,
        aria={"enabled": True},
        title={"text": title, "left": "center"},
        grid={
            "top": 58 + 20 * title.count("\n"),
            "bottom": 80,
            "left": 105,
            "right": 38,
        },
        toolbox={
            "feature": {"dataZoom": {}, "restore": {}, "saveAsImage": {}},
        },
    )
    series = chart.options["series"]
    legend = []
    _append_bar_series(ax, series, legend)

    for line in ax.lines:
        if not line.get_visible():
            continue
        name = _chart_text(line.get_label())
        if name and not name.startswith("_"):
            legend.append(name)
        color = to_hex(line.get_color())
        linestyle = line.get_linestyle()
        marker = line.get_marker()
        symbol = {
            "D": "diamond",
            "d": "diamond",
            "s": "rect",
            "^": "triangle",
        }.get(marker, "circle")
        x, y = line.get_xydata().T
        if line.get_transform() == ax.get_xaxis_transform():
            y = np.asarray(y_limits)
        elif line.get_transform() == ax.get_yaxis_transform():
            x = np.asarray(x_limits)
        face = line.get_markerfacecolor()
        edge = line.get_markeredgecolor()
        series.append(
            {
                "name": name if name in legend else f"Series {len(series) + 1}",
                "type": "line",
                "data": _points(x, y, ax),
                "showSymbol": str(marker).strip().lower() not in ("", "none"),
                "symbol": symbol,
                "z": line.get_zorder(),
                "symbolSize": line.get_markersize(),
                "itemStyle": {
                    "color": (
                        "transparent" if str(face) == "none" else to_hex(face)
                    ),
                    "borderColor": (
                        "transparent" if str(edge) == "none" else to_hex(edge)
                    ),
                    "borderWidth": line.get_markeredgewidth(),
                },
                "lineStyle": {
                    "color": color,
                    "width": 0 if linestyle == "None" else line.get_linewidth(),
                    "type": {"--": "dashed", ":": "dotted", "-.": "dashed"}.get(
                        linestyle, "solid"
                    ),
                    "opacity": line.get_alpha(),
                },
            }
        )

    for collection in ax.collections:
        if (
            not isinstance(collection, PathCollection)
            or not collection.get_visible()
        ):
            continue
        name = _chart_text(collection.get_label())
        if name and not name.startswith("_"):
            legend.append(name)
        x, y = (
            np.ma.asarray(collection.get_offsets(), dtype=float)
            .filled(np.nan)
            .T
        )
        values = collection.get_array()
        scatter = {
            "name": name if name in legend else f"Series {len(series) + 1}",
            "type": "scatter",
            "data": _points(x, y, ax),
            "symbolSize": float(np.sqrt(collection.get_sizes()[0]) * 4 / 3),
            "z": collection.get_zorder(),
        }
        if values is None:
            colors = collection.get_facecolors()
            if len(colors):
                scatter["itemStyle"] = {"color": to_hex(colors[0])}
        else:
            values = np.ma.asarray(values, dtype=float).filled(np.nan)
            for point, value in zip(scatter["data"], values):
                point.append(float(value) if np.isfinite(value) else None)
            _set_color_scale(chart, collection, len(series), scatter)
        series.append(scatter)

    chart.options["legend"] = {
        "data": list(dict.fromkeys(legend)),
        "type": "scroll",
        "bottom": 0,
    }
    if ax.get_aspect() == 1:
        _keep_equal_aspect(chart)
    chart.add_js_funcs(
        f"new ResizeObserver(() => chart_{chart.chart_id}.resize())"
        f".observe(document.getElementById('{chart.chart_id}'));"
    )
    return chart


def _points(x: np.ndarray, y: np.ndarray, ax: Axes) -> list[list]:
    """Use nulls for gaps, including out-of-domain log values."""
    coordinates = np.column_stack((x, y))
    valid = np.isfinite(coordinates)
    if ax.get_xscale() == "log":
        valid[:, 0] &= x > 0
    if ax.get_yscale() == "log":
        valid[:, 1] &= y > 0
    return np.where(valid, coordinates, None).tolist()


def _set_color_scale(
    chart: Line, collection: PathCollection, index: int, scatter: dict
) -> None:
    """Use the same color range and dimension as the Matplotlib scatter."""
    collection.autoscale_None()
    lower, upper = collection.get_clim()
    if lower is None or upper is None:
        return
    colorbar = collection.colorbar
    label = "Value"
    if colorbar is not None:
        label = colorbar.ax.get_ylabel() or colorbar.ax.get_xlabel() or label
    label = _chart_text(label)
    scatter["dimensions"] = ["x", "y", label]
    scatter["encode"] = {"x": 0, "y": 1, "tooltip": [0, 1, 2]}
    chart.options["grid"].update(left=76, right=104)
    chart.options.setdefault("visualMap", []).append(
        {
            "type": "continuous",
            "min": lower,
            "max": upper,
            "seriesIndex": index,
            "dimension": 2,
            "orient": "vertical",
            "right": 8,
            "top": "middle",
            "itemWidth": 13,
            "itemHeight": 170,
            "calculable": True,
            "text": [label, ""],
            "inRange": {
                "color": [
                    to_hex(collection.to_rgba(value))
                    for value in np.linspace(lower, upper, 9)
                ]
            },
        }
    )


def _keep_equal_aspect(chart: Line) -> None:
    """Keep equal data units on the cylinder and stress histogram axes."""
    chart_var = f"chart_{chart.chart_id}"
    chart.add_js_funcs(f"""
        new ResizeObserver(() => {{
            const chart = {chart_var};
            const option = chart.getOption();
            const [x, y] = [option.xAxis[0], option.yAxis[0]];
            const scale = Math.min(
                Math.max(1, chart.getWidth() - 143) / (x.max - x.min),
                250 / (y.max - y.min)
            );
            chart.setOption({{grid: {{
                width: scale * (x.max - x.min), height: scale * (y.max - y.min)
            }}}});
        }}).observe(document.getElementById('{chart.chart_id}'));
        """)
