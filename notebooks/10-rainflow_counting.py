"""Example of rainflow counting."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(css_file="../docs/stylesheets/custom.css")


@app.cell
def introduction():
    import marimo as mo

    mo.md("""
        # Rainflow counting

        Count 120 randomly generated integer stresses and inspect the full
        and half cycles. The dashed trace joins the residual turning points
        that remain after the closed cycles are removed.
        Export the spectrum as a sparse dictionary with `as_dict()`, then
        rebuild it with `CycleCount.from_rainflow()`. Compare the summed
        counts by range before and after binning. The bars show the cycle
        weight in each bin and the lines show the cumulative cycle weight.
        Each half cycle contributes 0.5.
        """)
    return (mo,)


@app.cell
def calculate(mo):
    import matplotlib.pyplot as plt
    import numpy as np
    from py_fatigue import CycleCount
    from py_fatigue.cycle_count.rainflow import rainflow
    from py_fatigue.testing import get_random_data, get_sampled_time
    from _examples.charts import plot_views

    time = get_sampled_time(fs=1, duration=120)
    stress = get_random_data(
        time, seed=0, random_type="integers", low=1, high=13, min_=1, range_=11
    )
    cycles = CycleCount.from_timeseries(
        stress, unit="MPa", range_bin_width=1.0, mean_bin_width=1.0
    )
    exported = cycles.as_dict()
    restored = CycleCount.from_rainflow(exported, unit=cycles.unit)

    fig, (signal, counted) = plt.subplots(2, 1, layout="constrained")
    _, residuals, indices = rainflow(stress)
    signal.plot(time, stress, label="Full history")
    signal.plot(time[indices], residuals, "s--", label="Residuals")
    signal.set(
        xlabel="Time (s)",
        ylabel="Stress (MPa)",
        title=f"Input history · {stress.size} samples",
    )
    signal.legend()

    edges = np.arange(0, 13)
    centres = (edges[:-1] + edges[1:]) / 2
    cumulative = counted.twinx()
    for spectrum, label, offset, color in (
        (cycles, "Original", -0.2, "C0"),
        (restored, "Reloaded", 0.2, "C1"),
    ):
        counts, _ = np.histogram(
            spectrum.stress_range, bins=edges, weights=spectrum.count_cycle
        )
        counted.bar(
            centres + offset, counts, width=0.36, color=color, label=label
        )
        cumulative.plot(
            edges,
            np.r_[0, counts.cumsum()],
            "--",
            color=color,
            label=f"Cumulative · {label.lower()}",
        )
    counted.set(
        xlabel="Stress range (MPa)", ylabel="Cycles per bin", ylim=(0, None)
    )
    cumulative.set(ylabel="Cumulative cycles", ylim=(0, None))
    counted.legend(
        handles=[*counted.containers, *cumulative.lines], loc="upper left"
    )

    mo.vstack(
        [
            plot_views(fig, height="830px"),
            mo.md(
                f"**{cycles.count_cycle.sum():g}** cycles from the signal, "
                f"**{restored.count_cycle.sum():g}** after reloading. "
                "Binned cycles are represented by their bin centres."
            ),
            mo.ui.table(
                cycles.to_df()[["stress_range", "mean_stress", "count_cycle"]]
            ),
        ]
    )


@app.cell
def long_case():
    import matplotlib.pyplot as _plt
    import numpy as _np
    from _examples.synthetic import (
        long_case_view,
        synthetic_peaks,
        tensile_waveform,
    )
    from py_fatigue import CycleCount as _CycleCount

    peaks = synthetic_peaks()
    waveform = tensile_waveform(peaks)
    original = _CycleCount.from_timeseries(waveform)
    long_restored = _CycleCount.from_rainflow(original.as_dict())
    _edges = _np.histogram_bin_edges(
        _np.r_[original.stress_range, long_restored.stress_range], bins=60
    )
    _centres = (_edges[:-1] + _edges[1:]) / 2
    long_fig, ax = _plt.subplots()
    for long_label, long_spectrum in (
        ("Rainflow", original),
        ("After sparse reload", long_restored),
    ):
        _counts, _ = _np.histogram(
            long_spectrum.stress_range,
            bins=_edges,
            weights=long_spectrum.count_cycle,
        )
        ax.plot(_centres, _counts, label=long_label)
    ax.set(xlabel="Stress range (MPa)", ylabel="Counted cycles per bin")
    ax.legend()
    original_count = original.count_cycle.sum()
    restored_count = long_restored.count_cycle.sum()
    long_case_view(
        long_fig,
        f"Count **{waveform.size:,} samples** and repeat the round-trip. "
        f"The original contains **{original_count:,g} cycles** "
        f"and the reloaded spectrum contains **{restored_count:,g}**. "
        "Compare the two distributions on the same display bins.",
    )
    return


if __name__ == "__main__":
    app.run()
