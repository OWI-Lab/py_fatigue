"""Generate the mean-stress and material-law figures for the Handbook."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import NullFormatter

from py_fatigue.material.crack_growth_curve import (
    NasgroCurve,
    ParisCurve,
    WalkerCurve,
)
from py_fatigue.mean_stress.corrections import (
    dnvgl_mean_stress_correction,
    goodman_haigh_mean_stress_correction,
    swt_mean_stress_correction,
    walker_mean_stress_correction,
)


def main() -> None:
    """Sweep the input mean or target ratio at fixed stress amplitude."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    destination = docs / "_static/_img/handbook"
    destination.mkdir(exist_ok=True)
    font_manager.fontManager.addfont(
        docs / "stylesheets/fonts/IBMPlexMono-Regular.ttf"
    )
    plt.rcParams.update(
        {
            "font.family": ["IBM Plex Mono", "DejaVu Sans"],
            "svg.hashsalt": "handbook",
        }
    )
    means = np.linspace(-65, 125, 241)
    amplitudes = np.full_like(means, 60)
    tensile = means + amplitudes > 0
    tensile_means = means[tensile]
    tensile_amplitudes = amplitudes[tensile]

    for name, x, series, ylabel in (
        (
            "dnv",
            means,
            {
                f"f = {factor}": dnvgl_mean_stress_correction(
                    means, amplitudes, detail_factor=factor
                )
                for factor in (0.6, 0.8)
            },
            "Corrected stress range (MPa)",
        ),
        (
            "walker",
            tensile_means,
            {
                f"γ = {gamma}": walker_mean_stress_correction(
                    tensile_means, tensile_amplitudes, gamma=gamma
                )
                for gamma in (0.35, 0.65, 1.0)
            },
            "Walker ordinate (MPa)",
        ),
        (
            "swt",
            tensile_means,
            {
                "Elastic SWT": swt_mean_stress_correction(
                    tensile_means, tensile_amplitudes
                )
            },
            "SWT stress ordinate (MPa)",
        ),
    ):
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        for label, values in series.items():
            ax.plot(x, values, label=label)
        ax.set(
            xlabel="Mean stress (MPa), input amplitude 60 MPa", ylabel=ylabel
        )
        ax.legend()
        fig.savefig(
            destination / f"{name}.svg",
            transparent=True,
            metadata={"Date": None},
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    ratios = np.linspace(-1, 0.995, 201)
    for exponent, label in ((1, "Goodman"), (2, "Gerber")):
        amplitude, mean = goodman_haigh_mean_stress_correction(
            [60.0], [80.0], ratios, 400.0, exponent
        )
        ax.plot(mean[:, 0], amplitude[:, 0], label=label)
        ax.plot(mean[0, 0], amplitude[0, 0], "o")
    ax.scatter(
        [80], [60], label="Input cycle", facecolor="yellow", edgecolor="black"
    )
    ax.set(
        xlabel="Equivalent mean stress (MPa)",
        ylabel="Equivalent amplitude (MPa)",
    )
    ax.legend()
    fig.savefig(
        destination / "goodman-haigh.svg",
        transparent=True,
        metadata={"Date": None},
    )
    plt.close(fig)

    curve = NasgroCurve(
        coefficient=1e-10,
        exponent=2.0,
        p=0.5,
        q=1.0,
        threshold_zero=25.0,
        threshold_fanning=0.0,
        toughness=500.0,
        constraint=2.0,
        peak_to_flow=0.3,
    )
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    curve.plot(ax=ax)
    ax.axvline(
        curve.threshold_zero,
        color="0.4",
        linestyle=":",
        label="Threshold at R = 0",
    )
    ax.legend()
    fig.savefig(
        destination / "nasgro.svg", transparent=True, metadata={"Date": None}
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    paris = ParisCurve(3.0, 1e-10)
    delta_k = np.geomspace(20.0, 400.0, 100)
    ax.loglog(
        delta_k,
        paris.get_growth_rate(delta_k),
        "--",
        label="Paris · R = 0 reference",
    )
    for ratio in (0.2, 0.5):
        walker = WalkerCurve(3.0, 1e-10, load_ratio=ratio, walker_exponent=0.5)
        ax.loglog(
            delta_k,
            walker.get_growth_rate(delta_k),
            label=f"Walker · R = {ratio:g}",
        )
    ax.set(
        xlabel="Stress-intensity range ΔK (MPa √mm)",
        ylabel="Growth rate (mm/cycle)",
    )
    ticks = [20, 50, 100, 200, 400]
    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend()
    fig.savefig(
        destination / "paris-walker.svg",
        transparent=True,
        metadata={"Date": None},
    )
    plt.close(fig)

    for filename in (
        "dnv",
        "walker",
        "swt",
        "goodman-haigh",
        "nasgro",
        "paris-walker",
    ):
        svg = destination / f"{filename}.svg"
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text(
            "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
