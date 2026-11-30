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

        The first window draws 120 integer stresses from 1 to 12 MPa.
        The second draws 120 from 21 to 32 MPa. The fixed seeds reproduce
        the Handbook example. Look for the 31 MPa range in the recovered
        and whole-signal spectra.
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
    from py_fatigue.testing import get_random_data, get_sampled_time
    from _examples.charts import plot_views

    split = 120
    time = get_sampled_time(fs=1, duration=split)
    first_stress = get_random_data(
        time, seed=0, random_type="integers", low=1, high=13, min_=1, range_=11
    )
    second_stress = get_random_data(
        time, seed=1, random_type="integers", low=1, high=13, min_=21, range_=11
    )
    stress = np.concatenate((first_stress, second_stress))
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
    centres = (short_edges[:-1] + short_edges[1:]) / 2
    for label, cc, offset in (
        ("Added windows", combined, -0.26),
        ("Residuals resolved", recovered, 0.0),
        ("Whole signal", whole, 0.26),
    ):
        counts, _ = np.histogram(
            cc.stress_range, bins=short_edges, weights=cc.count_cycle
        )
        spectrum.bar(centres + offset, counts, width=0.25, label=label)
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


if __name__ == "__main__":
    app.run()
