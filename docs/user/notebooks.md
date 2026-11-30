# Interactive notebooks { #run-the-example-notebooks }

From the repository root, use Python 3.11 or newer and have Rust's `cargo` on
your PATH.

```bash
uv sync --group dev --group docs
uv run --no-sync invoke docs.notebooks
```

[Open the live marimo gallery](http://127.0.0.1:8766) after the server
starts. Opening a notebook runs its cells in the project's `.venv`
with the installed Py-Fatigue Rust extension. To change the code, use
`uv run --no-sync marimo edit notebooks` from the repository root.

The catalogue below links to saved outputs that can be inspected
without running a server. [Marimo app gallery](https://docs.marimo.io/guides/apps/#gallery).

## Edit the Getting Started notebook

The [Getting Started guide](getting-started.md#runnable-notebook) is a
notebook with saved outputs. The documentation build generates it from
`notebooks/guides/getting-started.md`. Each worked guide also embeds
the notebook for its analysis, with outputs ready to inspect.

Generate and open the source in marimo to edit or rerun its cells.

```bash
uv run --no-sync invoke docs.getting-started
uv run --no-sync marimo edit _build/docs/user/getting-started-notebook.py
```

The embedded copy displays the saved outputs. The local editor runs
Python with the project's installed Rust extension.

## Example catalogue

The plots have **ECharts** and **Static** tabs. Choose ECharts for hover
values, zooming and image export, or Static for Matplotlib. The
ECharts tab loads Apache ECharts from jsDelivr.

Several lessons also run a **3,000,000-cycle** example using peaks from
`py_fatigue.testing.get_random_data`. History plots sample the calculated
results for display.

| Lesson | What it teaches |
| --- | --- |
| [Development guide](../notebooks/development-guide.html) | Compare ASTM and four-point residuals and overlay S–N curves. |
| [Rainflow counting](../notebooks/rainflow-counting.html) | Count full and half cycles, export a sparse spectrum, and compare it after reloading. |
| [Cycle count aggregation](../notebooks/cycle-count-aggregation.html) | Add adjacent windows, recover residuals, and compare the spectrum and Miner damage with a whole-signal count. |
| [S–N curves and Miner damage](../notebooks/sn-curves-and-miner-damage.html) | Build a curve from knee points and see the effect of the endurance limit on life and damage. |
| [Mean stress and equivalent loads](../notebooks/mean-stress-and-equivalent-loads.html) | Compare corrections, Miner damage, damage equivalent stress, and damage equivalent moment. |
| [Nonlinear damage](../notebooks/nonlinear-damage.html) | Compare Miner and Pavlou under reversed load orders and plot a Theil effective stress history. |
| [Plate stress intensity](../notebooks/plate-stress-intensity.html) | Sketch two plate geometries and compare stress intensities as crack depth changes. |
| [NASGRO growth rate](../notebooks/nasgro-growth-rate.html) | Sweep intensity up to toughness and compare two fixed stress ratios. |
| [Crack growth](../notebooks/crack-growth.html) | Inspect applied stresses, crack dimensions, and peak stress intensities on a shared cycle range. |
| [Synthetic signal to failure](../notebooks/synthetic-signal-to-failure.html) | Generate a long waveform and follow its ordered cycles to the Miner and crack-growth limits. |
| [Through-crack growth](../notebooks/through-crack-growth.html) | Propagate center and edge plate cracks under the same loads and compare their initial and final profiles. |
| [Surface-crack growth](../notebooks/surface-crack-growth.html) | Compare a semi-elliptical plate crack with an SC07 round-bar crack under the same tensile blocks. Plot their depth histories and crack-front profiles. |
| [AFGROW FAC-1 stress-intensity history](../notebooks/afgrow-fac1-sif-history.html) | Reconstruct the combined stress intensity for bypass tension and pin bearing and compare published finite-element and NASGRO results. |

The examples draw on workflows in the original OWI-Lab tutorials. They use
self-contained inputs so they can run from this checkout. [OWI-Lab tutorial notebooks](https://github.com/OWI-Lab/py-fatigue-tutorials)

## End-to-end tutorials

Each tutorial defines a material curve, a geometry and a load history, then
runs the analysis and plots the results. Crack-growth tutorials show the
initial and final crack profiles. Each analysis includes a seeded
3,000,000-cycle load spectrum and explains the outcome.

| Tutorial | Analysis |
| --- | --- |
| [Tube in bending](../notebooks/tutorials/tubular-stress-life.html) | Convert bending moments to stress, aggregate rainflow counts, and compare Miner damage and equivalent loads with an S–N curve. |
| [Through and surface cracks in a plate](../notebooks/tutorials/plate-crack-growth.html) | Compare the crack dimensions, stress intensities, and stop conditions under the same ordered loads. |
| [AFGROW FAC-1 loaded hole](../notebooks/tutorials/afgrow-fac1-loaded-hole.html) | Check Py-Fatigue against the handbook stress intensities and independently integrate an illustrative crack-growth history. |
| [AFGROW blend-out repair](../notebooks/tutorials/afgrow-blend-out-repair.html) | Compare the life of a repaired edge crack against the handbook's reported and printed calculations. |

Open the interactive tutorials from the repository root.

```bash
uv run --no-sync marimo edit notebooks/tutorials
```

Build the local documentation and HTML versions of all notebooks together.

```bash
uv run --no-sync invoke docs.build
```

Open `_build/docs/index.html` to browse the result.
