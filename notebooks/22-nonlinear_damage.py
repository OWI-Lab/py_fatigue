"""Compare every damage formulation under ordered stress blocks."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(css_file="../docs/stylesheets/custom.css")


@app.cell
def introduction():
    import marimo as mo

    mo.md("""
        # Nonlinear damage under ordered loading

        Apply 30 distinct stress ranges, each for 2,000 cycles, then reverse
        the block sequence. Each damage panel shows both Miner baselines.
        In the exponent-based panels, the sloped segments add the block's
        Miner increment and the vertical steps apply the exponent. A drop
        changes the model's equivalent damage state. The material accumulates
        fatigue throughout the history.

        Theil's effective-stress panel compares the two applied histories
        with the S–N curve up to 150 MPa.
        """)
    return (mo,)


@app.cell(hide_code=True)
def compare(mo):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from py_fatigue import SNCurve
    from py_fatigue.damage.stress_life import (
        calc_nonlinear_damage,
        calc_nonlinear_damage_with_dca,
        calc_pm,
        calc_theil_sn_damage,
    )
    from _examples.charts import plot_views
    from _examples.synthetic import display_indices as _display_indices

    ranges = np.linspace(50.0, 150.0, 30)
    counts = np.full(ranges.size, 2_000)
    curve = SNCurve(slope=[3, 5], intercept=[11.764, 15.606])
    damage_bands = np.array(
        [0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]
    )
    fig, axes = plt.subplots(4, 2, figsize=(10, 15), layout="constrained")
    panels = axes.flat
    rules = (
        ("Manson–Halford", "manson", {"base_exponent": 0.4}),
        ("Pavlou", "pavlou", {"ultimate_stress": 900, "base_exponent": -0.75}),
        ("Leve", "leve", {"base_exponent": 2.0}),
        ("Si–Jian", "si jian", {}),
        ("Pavlou damage curve approach", "pavlou", {}),
        ("Theil weighted damage", "theil", {}),
    )
    orders = (
        ("Low to high", ranges, counts),
        ("High to low", ranges[::-1], counts[::-1]),
    )
    end_damage = []
    for index, (title, rule, parameters) in enumerate(rules):
        damage_axis = panels[index]
        uses_exponent = index < 4
        for label, stress, cycles in orders:
            elapsed = np.r_[0.0, np.cumsum(cycles)]
            increments = calc_pm(stress, cycles, curve)
            if uses_exponent:
                damage = calc_nonlinear_damage(
                    rule, stress, cycles, curve, **parameters
                )
                before_exponent = np.r_[0.0, damage[:-1]] + increments
                plot_cycles = np.r_[0.0, np.repeat(elapsed[1:], 2)]
                plot_damage = np.r_[
                    0.0, np.column_stack((before_exponent, damage)).ravel()
                ]
            else:
                _, damage, _, _ = calc_nonlinear_damage_with_dca(
                    rule,
                    stress,
                    cycles,
                    curve,
                    damage_bands,
                    ultimate_stress=900.0,
                    base_exponent=-0.75,
                )
                plot_cycles = elapsed
                plot_damage = np.r_[0.0, damage]
            (line,) = damage_axis.plot(plot_cycles, plot_damage, label=label)
            miner = np.cumsum(increments)
            damage_axis.plot(
                elapsed,
                np.r_[0, miner],
                "--",
                color=line.get_color(),
                label=f"Miner · {label}",
            )
            end_damage.append(
                {
                    "Model": title,
                    "Order": label,
                    "Miner": miner[-1],
                    "Damage": damage[-1],
                }
            )
        damage_axis.set(
            title=title,
            xlabel="Cumulative cycles",
            ylabel="Equivalent damage" if uses_exponent else "Damage",
        )
        damage_axis.set_ylim(bottom=0)
        damage_axis.legend(fontsize="small")

    history = panels[6]
    fig.delaxes(panels[7])
    curve.plot(ax=history, scale="semilogx")
    history.lines[-1].set_label("S–N curve")
    for label, stress, cycles in orders:
        segments = calc_theil_sn_damage(stress, cycles, curve)
        elapsed = np.concatenate([segment[1] for segment in segments])
        effective = np.concatenate([segment[2] for segment in segments])
        block_ends = np.cumsum([segment[1].size for segment in segments]) - 1
        samples = np.union1d(_display_indices(elapsed.size), block_ends)
        history.plot(elapsed[samples], effective[samples], label=label)
    history.set(
        title="Theil effective stress",
        xlabel="Cumulative cycles",
        ylabel="Stress range (MPa)",
        ylim=(0, 150),
    )
    history.legend()

    mo.vstack(
        [
            plot_views(fig, height="1570px"),
            mo.Html(
                pd.DataFrame(end_damage).to_html(
                    index=False, border=0, float_format="{:.8g}".format
                )
            ),
        ]
    )
    return curve, damage_bands


@app.cell
def long_case(curve, damage_bands):
    import matplotlib.pyplot as _plt
    import numpy as _np
    from _examples.synthetic import (
        MINIMUM_STRESS,
        display_indices,
        long_case_view,
        synthetic_peaks,
    )
    from py_fatigue.damage.stress_life import (
        calc_nonlinear_damage_with_dca as _calc_dca,
        calc_pm as _calc_pm,
    )

    peaks = synthetic_peaks()
    long_ranges = peaks - MINIMUM_STRESS
    long_counts = _np.ones_like(long_ranges)
    long_fig, ax = _plt.subplots()
    totals = []
    for long_label, ordered_ranges in (
        ("Generated order", long_ranges),
        ("Reverse order", long_ranges[::-1]),
    ):
        long_miner = _np.r_[
            0, _np.cumsum(_calc_pm(ordered_ranges, long_counts, curve))
        ]
        _, cumulative_damage, _, _ = _calc_dca(
            "pavlou",
            ordered_ranges,
            long_counts,
            curve,
            damage_bands,
            ultimate_stress=900.0,
            base_exponent=-0.75,
        )
        long_pavlou = _np.r_[0, cumulative_damage]
        indices = display_indices(long_miner.size - 1) + 1
        ax.plot(
            indices,
            long_miner[indices],
            linestyle="--",
            label=f"Miner · {long_label}",
        )
        ax.plot(indices, long_pavlou[indices], label=f"Pavlou · {long_label}")
        totals.append(
            f"- **{long_label}** · Miner {long_miner[-1]:.8g}, "
            f"Pavlou {long_pavlou[-1]:.8g}."
        )
    ax.set(
        xlabel="Cumulative cycles", ylabel="Accumulated damage", yscale="log"
    )
    ax.legend()
    long_case_view(
        long_fig,
        f"Run both damage rules over **{peaks.size:,} cycles**, first as "
        "generated and then in reverse. The end totals show the effect of "
        "order. The logarithmic axis separates the two damage histories.\n\n"
        + "\n".join(totals),
    )
    return


if __name__ == "__main__":
    app.run()
