"""Propagate an external pipe crack under repeated axial loads."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(css_file="../../docs/stylesheets/custom.css")


@app.cell
def inputs():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from notebooks._examples.synthetic import (
        display_indices,
        plot_views,
        synthetic_peaks,
    )
    from py_fatigue import ParisCurve
    from py_fatigue.crack_growth import LoadBlock, calc_crack_growth
    from py_fatigue.geometry.cylinder import CircumferentialCylinderSurfaceCrack

    mo.md("""
        # Paris growth of an external pipe crack

        Define the pipe dimensions and the initial flaw.
        Convert a synthetic axial force history to nominal stress using
        the gross annulus area. Give the solver one load block per
        tensile cycle and inspect the initial and final crack fronts.

        The dimensions, load history and Paris coefficients are
        illustrative. The SC05 model advances the deepest and surface
        tips independently under axial tension.
        """)
    geometry = CircumferentialCylinderSurfaceCrack(
        inner_radius=40.0, thickness=10.0, depth=4.0, half_length=5.0
    )
    curve = ParisCurve(
        slope=3.0, intercept=1e-10, threshold=20.0, critical=2000.0
    )
    outer_radius = geometry.inner_radius + geometry.thickness
    area = np.pi * (outer_radius**2 - geometry.inner_radius**2)
    force_max = synthetic_peaks()[:50_000]  # Illustrative axial force, kN.
    force_min = 10.0  # kN
    minimum = force_min * 1e3 / area
    maximum = force_max * 1e3 / area
    loads = [LoadBlock(minimum, float(peak), 1.0) for peak in maximum]
    return (
        calc_crack_growth,
        curve,
        display_indices,
        geometry,
        loads,
        maximum,
        minimum,
        mo,
        plot_views,
        plt,
    )


@app.cell
def analysis(
    calc_crack_growth,
    curve,
    display_indices,
    geometry,
    loads,
    maximum,
    minimum,
    mo,
    plot_views,
    plt,
):
    result = calc_crack_growth(
        geometry,
        curve,
        loads,
        max_cycle_step=1.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=2 * len(loads),
    )
    final_depth = result.history[-1].sizes[0]
    _fig, axes = plt.subplots(3, 2, figsize=(11, 11), layout="constrained")
    curve.plot(ax=axes[0, 0])
    indices = display_indices(maximum.size)
    axes[0, 1].plot(indices + 1, maximum[indices], label="Peak")
    axes[0, 1].axhline(minimum, linestyle="--", label="Minimum")
    axes[0, 1].set(xlabel="Cycle", ylabel="Axial stress (MPa)")
    axes[0, 1].legend()

    saved = [result.history[i] for i in display_indices(len(result.history))]
    recorded_cycles = [point.cycles for point in saved]
    axes[1, 0].plot(recorded_cycles, [point.sizes[0] for point in saved])
    axes[1, 1].plot(
        recorded_cycles, [point.k_max[0] - point.k_min[0] for point in saved]
    )
    axes[1, 0].set(xlabel="Cycles", ylabel="Radial crack depth (mm)")
    axes[1, 1].set(xlabel="Cycles", ylabel="Deepest-tip ΔK (MPa √mm)")
    geometry.plot(ax=axes[2, 0])
    geometry.plot(ax=axes[2, 1], result=result)
    for profile, title in zip(
        axes[2], ("Initial crack", "Initial and final crack fronts")
    ):
        profile.set(
            title=title, xlabel="Section x (mm)", ylabel="Section y (mm)"
        )

    mo.vstack(
        [
            mo.md(
                f"## Growth and stop\n\nOf **{maximum.size:,} prescribed cycles**, "
                f"the solver accepted **{result.final_cycles:,.0f}**. "
                f"Stop: `{result.termination}`. "
                f"The final accepted depth was **{final_depth:.3f} mm**. "
                "Compare the Paris curve, ΔK history, and the two cross sections."
            ),
            plot_views(_fig),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
