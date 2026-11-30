"""Example of plate stress intensity."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(css_file="../docs/stylesheets/custom.css")


@app.cell
def introduction():
    import marimo as mo

    mo.md("""
        # Plate stress intensity

        Compare the tip of a center crack with the deepest and free-surface
        points of a surface crack under tension up to 60 MPa. The slope of
        each line shows how much the intensity changes per MPa of stress.
        The sketches show where each intensity is evaluated. Then hold the
        stress and half-length fixed and increase the surface crack depth to
        see how the two front points respond.
        """)
    return (mo,)


@app.cell
def calculate(mo):
    from dataclasses import replace

    import matplotlib.pyplot as plt
    import numpy as np
    from py_fatigue.geometry.plate import (
        CenterThroughCrack,
        SemiEllipticalSurfaceCrack,
    )
    from _examples.charts import plot_views

    center = CenterThroughCrack(half_width=50.0, half_length=4.0)
    surface = SemiEllipticalSurfaceCrack(
        half_width=50.0, thickness=15.0, depth=4.0, half_length=8.0
    )
    stress = [0.0, 60.0]
    center_tip = [center.stress_intensity(value) for value in stress]
    deepest, surface_tip = zip(
        *(surface.stress_intensity(value) for value in stress)
    )

    fig, (ax, sweep) = plt.subplots(2, 1, layout="constrained")
    ax.plot(stress, center_tip, "o-", label="Center crack tip")
    ax.plot(stress, deepest, "o-", label="Surface crack, deepest point")
    ax.plot(
        stress, surface_tip, "o-", label="Surface crack, free-surface point"
    )
    ax.set(xlabel="Tensile stress (MPa)", ylabel="Stress intensity (MPa √mm)")
    ax.legend()

    depths = np.linspace(surface.depth, surface.half_length, 25)
    deepest_by_depth, surface_by_depth = zip(
        *(
            replace(surface, depth=float(depth)).stress_intensity(stress[-1])
            for depth in depths
        )
    )
    sweep.plot(
        depths / surface.thickness, deepest_by_depth, label="Deepest point"
    )
    sweep.plot(
        depths / surface.thickness, surface_by_depth, label="Free surface"
    )
    sweep.set(
        xlabel="Crack depth / plate thickness",
        ylabel="Stress intensity (MPa √mm)",
        title=f"Surface crack at {stress[-1]:g} MPa",
    )
    sweep.legend()

    plot_views(fig, height="830px")
    return center, surface


@app.cell
def geometry_views(center, surface):
    import matplotlib.pyplot as _plt
    from _examples.charts import plot_views as _plot_views

    profiles, (center_ax, surface_ax) = _plt.subplots(
        2, 1, figsize=(7, 7), layout="constrained"
    )
    center.plot(fig=profiles, ax=center_ax)
    surface.plot(fig=profiles, ax=surface_ax)
    _plot_views(profiles, height="830px")
    return


@app.cell
def long_case(center, surface):
    import matplotlib.pyplot as _long_plt
    import numpy as _np
    from _examples.synthetic import long_case_view, synthetic_peaks

    peaks = synthetic_peaks()
    depth_factor, surface_factor = surface.stress_intensity(1.0)
    intensities = {
        "Center tip": peaks * center.stress_intensity(1.0),
        "Surface crack · deepest point": peaks * depth_factor,
        "Surface crack · free surface": peaks * surface_factor,
    }
    edges = _np.histogram_bin_edges(
        _np.concatenate(list(intensities.values())), bins=60
    )
    centres = (edges[:-1] + edges[1:]) / 2
    long_fig, long_ax = _long_plt.subplots()
    for label, intensity in intensities.items():
        counts, _ = _np.histogram(intensity, bins=edges)
        long_ax.plot(centres, counts, label=label)
    long_ax.set(
        xlabel="Peak stress intensity (MPa √mm)", ylabel="Cycles per bin"
    )
    long_ax.legend()
    long_case_view(
        long_fig,
        f"Keep both crack geometries fixed and evaluate **{peaks.size:,} "
        "generated stress peaks** at their tips. The distribution shows "
        "how the same tensile loading maps to different peak intensities.",
    )
    return


@app.cell(hide_code=True)
def geometry_gallery(mo):
    from base64 import b64encode
    from io import BytesIO
    from matplotlib import pyplot as gallery_plt
    from py_fatigue.geometry import (
        Cylinder,
        HollowCylinder,
        InfiniteSurface,
        TabulatedGeometryFactor,
    )
    from py_fatigue.geometry.cylinder import (
        AxialCylinderThroughCrack,
        CircumferentialCylinderSurfaceCrack,
        CircumferentialCylinderThroughCrack,
        RoundBarSurfaceCrack,
    )
    from py_fatigue.geometry.plate import (
        CenterThroughCrack as _CenterThroughCrack,
        EdgeThroughCrack,
        HoleBoreSurfaceCrack,
        SemiEllipticalSurfaceCrack as _SemiEllipticalSurfaceCrack,
    )
    from py_fatigue.geometry.sphere import SphereThroughCrack
    from py_fatigue.geometry.threaded import RolledBoltThreadSurfaceCrack

    geometry_cases = {
        "TC01": _CenterThroughCrack(50.0, 4.0),
        "TC02": EdgeThroughCrack(100.0, 4.0),
        "TC06": SphereThroughCrack(100.0, 1.0, 4.0),
        "TC07": AxialCylinderThroughCrack(100.0, 1.0, 4.0),
        "TC08": CircumferentialCylinderThroughCrack(
            100.0, 1.0, 4.0, 2500.0, 0.3
        ),
        "SC01": _SemiEllipticalSurfaceCrack(50.0, 15.0, 4.0, 8.0),
        "SC05": CircumferentialCylinderSurfaceCrack(20.0, 10.0, 4.0, 5.0),
        "SC07": RoundBarSurfaceCrack(20.0, 2.0),
        "SC08": RolledBoltThreadSurfaceCrack(12.0, 10.0, 1.5),
        "SC11": HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 2.2, 2.5, 2),
        "Infinite surface": InfiniteSurface(initial_depth=1.0),
        "Hollow cylinder": HollowCylinder(
            initial_depth=1.0,
            outer_diameter=100.0,
            thickness=10.0,
            height=100.0,
            crack_position="external",
        ),
        "Solid cylinder": Cylinder(
            initial_depth=1.0, diameter=20.0, height=10.0
        ),
        "Tabulated factor": TabulatedGeometryFactor(
            1.5, [1.0, 2.0], [1.2, 1.3]
        ),
    }
    gallery = {}
    for case, shape in geometry_cases.items():
        figure, _ = shape.plot()
        with BytesIO() as svg:
            figure.savefig(svg, format="svg", bbox_inches="tight")
            encoded = b64encode(svg.getvalue()).decode("ascii")
        image = mo.image(
            f"data:image/svg+xml;base64,{encoded}", alt=f"{case} schematic"
        ).style({"filter": "var(--notebook-plot-filter, none)"})
        gallery_plt.close(figure)
        details = f"`{shape!r}`"
        if case[:2] in {"TC", "SC"}:
            details += (
                f"\n\nK at 45 MPa · {shape.stress_intensity(45.0)} MPa √mm"
            )
        gallery[case] = mo.vstack([mo.md(details), image])

    mo.vstack(
        [
            mo.md("## Geometry SVGs from the public plot methods"),
            mo.ui.tabs(gallery),
        ]
    )


if __name__ == "__main__":
    app.run()
