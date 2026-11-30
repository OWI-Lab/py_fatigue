"""Compare whole-signal counting with segmented cycle count aggregation."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(css_file="../docs/stylesheets/custom.css")


@app.cell
def introduction():
    import marimo as mo

    mo.md("""
        # Add cycle counts and recover residuals

        Count a sampled history in two windows, add their `CycleCount` objects,
        then call `solve_lffd()` to recount the turning points left over at
        the window boundaries. Compare with counting the whole signal at once.

        The example uses two synthetic windows of 1,200 samples each. Check how both the spectrum
        and Miner damage change when the residuals are resolved.
        """)
    return (mo,)


@app.cell(hide_code=True)
def compare(mo):
    from datetime import datetime, timedelta, timezone

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from py_fatigue import CycleCount, SNCurve
    from py_fatigue.damage import get_pm
    from py_fatigue.cycle_count.rainflow import rainflow
    from _examples.charts import plot_views

    stress = np.array(
        [
            4,
            7,
            2,
            10,
            5,
            9,
            3,
            4,
            2,
            12,
            5,
            11,
            1,
            4,
            3,
            10,
            6,
            12,
            4,
            8,
            1,
            9,
            4,
            6,
        ],
        dtype=float,
    )
    midpoint = len(stress) // 2
    stress = np.tile(stress.reshape(2, midpoint), (1, 100)).ravel()
    split = len(stress) // 2
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    first = CycleCount.from_timeseries(stress[:split], timestamp=start)
    second = CycleCount.from_timeseries(
        stress[split:], timestamp=start + timedelta(seconds=split)
    )
    combined = first + second
    recovered = combined.solve_lffd()
    whole = CycleCount.from_timeseries(stress, timestamp=start)
    curve = SNCurve(slope=3, intercept=12)

    fig, (signal, spectrum) = plt.subplots(
        2, 1, figsize=(8, 8), layout="constrained"
    )
    for label, window, offset in (
        ("Window 1", stress[:split], 0),
        ("Window 2", stress[split:], split),
    ):
        signal.plot(np.arange(len(window)) + offset, window, "-", label=label)
        _, residual, indices = rainflow(window)
        signal.plot(
            indices + offset, residual, "s--", label=f"{label} residual"
        )
    signal.plot(
        [split - 1, split],
        stress[split - 1 : split + 1],
        "k:",
        label="Join in full record",
    )
    signal.axvline(split - 0.5, color="0.5", linestyle="--")
    signal.set(xlabel="Sample at 1 Hz", ylabel="Stress (MPa)")
    signal.legend(ncols=2)

    summary = []
    whole_damage = float(get_pm(whole, curve).sum())
    short_edges = np.arange(0.5, stress.max() - stress.min() + 1.6)
    for label, cc in (
        ("Added windows", combined),
        ("Residuals resolved", recovered),
        ("Whole signal", whole),
    ):
        counts, _ = np.histogram(
            cc.stress_range, bins=short_edges, weights=cc.count_cycle
        )
        x = np.repeat(short_edges, 2)[1:-1]
        spectrum.plot(x, np.repeat(counts, 2), label=label)
        damage = float(get_pm(cc, curve).sum())
        summary.append(
            {
                "Spectrum": label,
                "Remaining turning points": len(cc.residuals_sequence),
                "Miner damage": f"{damage:.6e}",
                "Difference from whole (%)": f"{100 * (damage / whole_damage - 1):.2f}",
            }
        )
    spectrum.set(xlabel="Stress range (MPa)", ylabel="Cycle count per bin")
    spectrum.legend()

    mo.vstack(
        [
            plot_views(fig, height="830px"),
            mo.Html(pd.DataFrame(summary).to_html(index=False, border=0)),
        ]
    )


@app.cell
def long_case():
    import matplotlib.pyplot as _plt
    import numpy as _np
    from _examples.synthetic import (
        count_windows,
        long_case_view,
        synthetic_peaks,
        tensile_waveform,
    )
    from py_fatigue import CycleCount as _CycleCount, SNCurve as _SNCurve
    from py_fatigue.damage import get_pm as _get_pm

    peaks = synthetic_peaks()
    waveform = tensile_waveform(peaks)
    long_combined = count_windows(waveform)
    resolved = long_combined.solve_lffd()
    reference = _CycleCount.from_timeseries(waveform)
    edges = _np.histogram_bin_edges(reference.stress_range, bins=60)
    centres = (edges[:-1] + edges[1:]) / 2
    sn = _SNCurve(slope=3, intercept=10.493)
    reference_damage, _ = _np.histogram(
        reference.stress_range, bins=edges, weights=_get_pm(reference, sn)
    )
    long_fig, ax = _plt.subplots()
    for long_label, long_spectrum in (
        ("Added windows", long_combined),
        ("Residuals resolved", resolved),
    ):
        damage_by_range, _ = _np.histogram(
            long_spectrum.stress_range,
            bins=edges,
            weights=_get_pm(long_spectrum, sn),
        )
        ax.plot(centres, damage_by_range - reference_damage, label=long_label)
    ax.set(
        xlabel="Stress range (MPa)",
        ylabel="Miner damage difference from whole-signal count",
    )
    ax.legend()
    long_case_view(
        long_fig,
        f"Count two consecutive pieces of a **{peaks.size:,}-cycle** waveform. "
        "Compare the damage in each range bin against the whole-signal result. "
        f"The whole-signal damage is **{reference_damage.sum():.5f}**.",
    )
    return


if __name__ == "__main__":
    app.run()
