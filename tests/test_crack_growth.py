"""Reference and integration tests for ordered plate crack propagation."""

from dataclasses import replace
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from py_fatigue import CycleCount, SNCurve, damage
from py_fatigue.crack_growth import (
    GrowthPoint,
    GrowthResult,
    LoadBlock,
    calc_crack_growth,
    get_crack_growth,
)
from py_fatigue.geometry.cylinder import (
    AnnularCylinderSurfaceCrack,
    AxialCylinderSurfaceCrack,
    AxialCylinderThroughCrack,
    CircumferentialCylinderSurfaceCrack,
    CircumferentialCylinderThroughCrack,
    RoundBarSurfaceCrack,
)
from py_fatigue.geometry.plate import (
    CenterThroughCrack,
    EdgeThroughCrack,
    HoleBoreSurfaceCrack,
    OffsetHoleThroughCrack,
    PlateSurfaceCrackWithStressProfile,
    SemiEllipticalSurfaceCrack,
)
from py_fatigue.geometry.sphere import SphereThroughCrack
from py_fatigue.geometry.threaded import RolledBoltThreadSurfaceCrack
from py_fatigue.material.crack_growth_curve import (
    NasgroCurve,
    ParisCurve,
    WalkerCurve,
)
from py_fatigue.stress_life import CycleCount as SharedCycleCount
from py_fatigue.stress_life import SNCurve as StressLifeCurve


def a357_curve() -> NasgroCurve:
    """Convert the NASGRO 3.0 paper's Figure 1 fit to MPa and mm."""
    intensity = 6.894757293 * math.sqrt(25.4)
    return NasgroCurve(
        coefficient=25.4 * 0.623e-8 / intensity**2.180,
        exponent=2.180,
        p=0.5,
        q=2.0,
        threshold_zero=9.69 * intensity,
        threshold_fanning=3.873,
        toughness=27.7 * intensity,
        constraint=1.0,
        peak_to_flow=0.6,
    )


def test_existing_classes_keep_identity():
    assert SharedCycleCount is CycleCount
    assert StressLifeCurve is SNCurve


def test_crack_growth_exports_share_the_load_history_solver() -> None:
    assert get_crack_growth is calc_crack_growth
    assert damage.calc_crack_growth is calc_crack_growth
    assert damage.get_crack_growth is calc_crack_growth


@pytest.mark.parametrize(
    "geometry, curve, message",
    [
        (object(), ParisCurve(3.0, 1e-10), "supported crack geometry"),
        (CenterThroughCrack(50.0, 5.0), SNCurve(3.0, 12.0), "ParisCurve"),
    ],
)
def test_crack_growth_rejects_unsupported_inputs(
    geometry: object, curve: object, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        calc_crack_growth(
            geometry,
            curve,
            [LoadBlock(0.0, 50.0, 10.0)],
            max_cycle_step=1.0,
            length_tolerance=1e-6,
            cycle_tolerance=1e-4,
            max_trials=20,
        )


def test_geometry_plot_rejects_mismatched_growth_history() -> None:
    crack = CenterThroughCrack(50.0, 5.0)
    history = (GrowthPoint(0.0, (6.0,), (0.0,), (50.0,), 0),)
    with pytest.raises(ValueError, match="initial crack dimensions"):
        crack.plot(result=GrowthResult(history, "spectrum_exhausted"))


def test_center_crack_finite_width_reference():
    # NASA TM X-72709 center-cracked tension specimen and secant correction.
    geometry = CenterThroughCrack(half_width=50.0, half_length=25.0)
    intensity = 40.0 * math.sqrt(math.pi * 25.0 * math.sqrt(2.0))
    assert geometry.stress_intensity(40.0) == pytest.approx(intensity)


def test_ordered_paris_matches_constant_amplitude_solution() -> None:
    # A very wide plate has K = stress * sqrt(pi * a). With m=2 the
    # resulting crack-length equation has an exponential solution.
    initial = 2.0
    stress_range = 60.0
    cycles = 300.0
    coefficient = 1e-8
    result = calc_crack_growth(
        CenterThroughCrack(1e9, initial),
        ParisCurve(2, coefficient),
        [LoadBlock(10.0, 10.0 + stress_range, cycles)],
        max_cycle_step=0.25,
        length_tolerance=1e-8,
        cycle_tolerance=1e-4,
        max_trials=4000,
    )
    expected = initial * math.exp(
        coefficient * math.pi * stress_range**2 * cycles
    )
    assert result.termination == "spectrum_exhausted"
    assert result.final_cycles == cycles
    assert result.history[-1].sizes[0] == pytest.approx(expected, rel=1e-6)


def test_ordered_walker_uses_each_block_ratio() -> None:
    initial = 2.0
    coefficient = 1e-8
    exponent = 0.4
    curve = WalkerCurve(
        2, coefficient, load_ratio=0.1, walker_exponent=exponent
    )
    loads = [LoadBlock(0.0, 60.0, 120.0), LoadBlock(35.0, 95.0, 180.0)]
    result = calc_crack_growth(
        CenterThroughCrack(1e9, initial),
        curve,
        loads,
        max_cycle_step=0.25,
        length_tolerance=1e-8,
        cycle_tolerance=1e-4,
        max_trials=4000,
    )
    exposure = sum(
        load.cycles
        * (
            (load.maximum - load.minimum)
            / (1 - load.minimum / load.maximum) ** (1 - exponent)
        )
        ** 2
        for load in loads
    )
    expected = initial * math.exp(coefficient * math.pi * exposure)
    assert result.termination == "spectrum_exhausted"
    assert result.history[-1].sizes[0] == pytest.approx(expected, rel=1e-6)
    assert curve.load_ratio == 0.1


def test_ordered_piecewise_paris_crosses_a_knee() -> None:
    initial = 2.0
    knee_size = 2.5
    stress = 60.0
    knee_range = stress * math.sqrt(math.pi * knee_size)
    knee_rate = 0.002
    cycle_count = 500.0
    curve = ParisCurve.from_knee_points(
        [100.0, knee_range, 300.0],
        [
            knee_rate * (100.0 / knee_range) ** 2,
            knee_rate,
            knee_rate * (300.0 / knee_range) ** 4,
        ],
    )
    result = calc_crack_growth(
        CenterThroughCrack(1e9, initial),
        curve,
        [LoadBlock(0.0, stress, cycle_count)],
        max_cycle_step=0.25,
        length_tolerance=1e-8,
        cycle_tolerance=1e-4,
        max_trials=16000,
    )
    # Below the knee da/dN is proportional to a. Above it the rate is
    # proportional to a² and 1/a is linear in cycles.
    knee_cycles = knee_size * math.log(knee_size / initial) / knee_rate
    expected = 1 / (
        1 / knee_size - (cycle_count - knee_cycles) * knee_rate / knee_size**2
    )
    assert result.termination == "spectrum_exhausted"
    assert result.history[-1].sizes[0] == pytest.approx(expected, rel=4e-5)


def test_ordered_paris_activation_depends_on_load_sequence() -> None:
    # The low block begins below threshold and can grow only after the
    # high block has increased the crack size. Each active block has an
    # exponential solution for the wide-plate m=2 case.
    initial = 2.0
    coefficient = 1e-7
    curve = ParisCurve(2, coefficient, threshold=130.0)
    low, high = LoadBlock(0.0, 50.0, 100.0), LoadBlock(0.0, 80.0, 100.0)
    rates = [
        coefficient * math.pi * load.maximum**2 * load.cycles
        for load in (high, low)
    ]
    for loads, expected in (
        ([low, high], initial * math.exp(rates[0])),
        ([high, low], initial * math.exp(sum(rates))),
    ):
        result = calc_crack_growth(
            CenterThroughCrack(1e9, initial),
            curve,
            loads,
            max_cycle_step=0.25,
            length_tolerance=1e-8,
            cycle_tolerance=1e-4,
            max_trials=16000,
        )
        assert result.termination == "spectrum_exhausted"
        assert result.history[-1].sizes[0] == pytest.approx(expected, rel=4e-5)


def test_ordered_power_law_toughness_uses_applied_peak() -> None:
    geometry = CenterThroughCrack(50.0, 2.0)
    load = LoadBlock(55.0, 60.0, 100.0)
    limit = (
        geometry.stress_intensity(60.0) + geometry.stress_intensity(55.0)
    ) / 2
    result = calc_crack_growth(
        geometry,
        ParisCurve(2, 1e-8, critical=limit),
        [load],
        max_cycle_step=1.0,
        length_tolerance=1e-8,
        cycle_tolerance=1e-4,
        max_trials=100,
    )
    assert result.termination == "toughness"
    assert result.history == ()


def test_ordered_power_law_rejects_invalid_walker_exponent() -> None:
    with pytest.raises(ValueError, match="Material"):
        calc_crack_growth(
            CenterThroughCrack(50.0, 2.0),
            WalkerCurve(2, 1e-8, walker_exponent=1.2),
            [LoadBlock(0.0, 60.0, 100.0)],
            max_cycle_step=1.0,
            length_tolerance=1e-8,
            cycle_tolerance=1e-4,
            max_trials=100,
        )


def test_ordered_paris_preserves_sc01_tip_range_correction() -> None:
    geometry = SemiEllipticalSurfaceCrack(50.0, 15.0, 2.0, 4.0)
    load = LoadBlock(10.0, 50.0, 1e-4)
    coefficient = 1e-8
    result = calc_crack_growth(
        geometry,
        ParisCurve(2, coefficient),
        [load],
        max_cycle_step=load.cycles,
        length_tolerance=1e-9,
        cycle_tolerance=1e-6,
        max_trials=10,
    )
    expected_min = geometry.stress_intensity(load.minimum)
    expected_max = geometry.stress_intensity(load.maximum)
    initial = result.history[0]
    assert initial.k_min == pytest.approx(expected_min)
    assert initial.k_max == pytest.approx(expected_max)
    deep, surface = np.subtract(expected_max, expected_min)
    ratio_squared = (load.minimum / load.maximum) ** 2
    corrected = surface * (0.9 + 0.2 * ratio_squared - 0.1 * ratio_squared**2)
    expected_growth = coefficient * load.cycles * np.square([deep, corrected])
    assert np.subtract(
        result.history[-1].sizes, initial.sizes
    ) == pytest.approx(expected_growth, rel=1e-5)


def test_tc01_life_against_published_nasgro_run() -> None:
    """Reproduce the R=0 curve from Živojinović et al. (2011), Figs. 5 and 8."""
    inch = 25.4
    ksi = 6.894757293
    ksi_root_inch = ksi * math.sqrt(inch)
    curve = NasgroCurve(
        coefficient=2.09e-8 * inch / ksi_root_inch**2.947,
        exponent=2.947,
        p=0.5,
        q=1.0,
        threshold_zero=2.0 * ksi_root_inch,
        threshold_fanning=2.0,
        toughness=51.5 * ksi_root_inch,
        constraint=1.9,
        peak_to_flow=0.3,
    )
    result = calc_crack_growth(
        CenterThroughCrack(5.5 * inch, 0.1 * inch),
        curve,
        [LoadBlock(0.0, 10.0 * ksi, 200_000)],
        max_cycle_step=25.0,
        length_tolerance=1e-6,
        cycle_tolerance=0.01,
        max_trials=100_000,
    )
    assert result.termination == "toughness"
    # The paper prints the toughness to 0.1 ksi sqrt(in).
    assert result.final_cycles == pytest.approx(144_341, rel=0.003)
    assert result.history[-1].sizes[0] / inch == pytest.approx(3.850, rel=0.003)


def test_tc03_offset_hole_tension() -> None:
    """Check Appendix C Table C1 and the infinite-plate polynomial."""
    crack = OffsetHoleThroughCrack(100.0, 30.0, 50.0, 17.5)
    z = 6 / 13
    base = 0.7071 + 0.7548 * z + 0.3415 * z**2 + 0.642 * z**3 + 0.9196 * z**4
    expected = 1.309 * base * math.sqrt(math.pi * 17.5)
    assert crack.stress_intensity(1.0) == pytest.approx(expected)
    with pytest.raises(ValueError):
        replace(crack, length=35.0).stress_intensity(1.0)


@pytest.mark.parametrize(
    "profile, reference",
    [
        ((1.0, 0.0, 0.0, 0.0), (1.2442, 0.9456)),
        ((1.0, -2.0, 0.0, 0.0), (0.5170, 0.7856)),
    ],
)
def test_sc02_reproduces_reference_loads(
    profile: tuple[float, float, float, float], reference: tuple[float, float]
) -> None:
    """Check Appendix C Tables C8 and C9 at the same geometry."""
    crack = PlateSurfaceCrackWithStressProfile(125.0, 10.0, 5.0, 12.5, profile)
    q = 1 + 1.464 * 0.4**1.65
    scale = 45.0 * math.sqrt(math.pi * 5.0 / q)
    assert crack.stress_intensity(45.0) == pytest.approx(
        [scale * coefficient for coefficient in reference], rel=1e-12
    )


def test_sc04_internal_pressure_against_rajus_finite_element_plot() -> None:
    """Check the two tip values in NASA TM-80073 Figure 3."""
    crack = AxialCylinderSurfaceCrack(40.0, 10.0, 8.0, 8.0)
    pressure = 2.0
    reference_scale = pressure * 4.0 * math.sqrt(math.pi * 8.0 / 2.464)
    factors = np.asarray(crack.stress_intensity(pressure)) / reference_scale
    # The plotted points are read to roughly two decimal places. The
    # source used a cubic pressure fit and here the full Lamé field is used.
    assert factors == pytest.approx([1.33, 1.75], abs=0.05)


@pytest.mark.parametrize(
    "power, reference", [(2, (0.586, 0.088)), (3, (0.499, 0.046))]
)
def test_sc02_nonlinear_profile_against_wide_plate_fem(
    power: int, reference: tuple[float, float]
) -> None:
    """Compare with the flat-plate rows in NASA TM-111707 Table 3."""
    profile = (0.0, 0.0, float(power == 2), float(power == 3))
    crack = PlateSurfaceCrackWithStressProfile(1e6, 10.0, 5.0, 5.0, profile)
    scale = math.sqrt(math.pi * 5.0 / 2.464) * 0.5**power
    factors = np.asarray(crack.stress_intensity(1.0)) / scale
    # The independent finite-element rows were not used to fit the kernel.
    assert factors == pytest.approx(reference, rel=0.05)


@pytest.mark.parametrize("internal, reference", [(True, 1.076), (False, 0.536)])
def test_sc06_annular_tension(internal: bool, reference: float) -> None:
    """Check Appendix C Table C14/C15 and the different normalizations."""
    crack = AnnularCylinderSurfaceCrack(20.0, 5.0, 2.5, internal=internal)
    normalization = 1.0 if internal else 1 + 25 / 20
    expected = 30.0 * math.sqrt(math.pi * 2.5 / 0.5) * reference * normalization
    assert crack.stress_intensity(30.0) == pytest.approx(expected)
    with pytest.raises(ValueError):
        replace(crack, depth=4.8).stress_intensity(30.0)


@pytest.mark.parametrize(
    "crack",
    [
        OffsetHoleThroughCrack(100, 30, 50, 10),
        PlateSurfaceCrackWithStressProfile(125, 10, 4, 6, (1, 0, 1, 0)),
        AxialCylinderSurfaceCrack(40, 10, 4, 6),
        AxialCylinderSurfaceCrack(40, 10, 4, 6, internal=False),
        AnnularCylinderSurfaceCrack(20, 5, 2.5, internal=True),
        AnnularCylinderSurfaceCrack(20, 5, 2.5),
    ],
)
def test_new_catalogue_cases_grow_and_plot(crack) -> None:
    """Run each geometry through the same load-history and plot API."""
    load = LoadBlock(0.5, 2.0, 10.0)
    result = calc_crack_growth(
        crack,
        ParisCurve(2.0, 1e-9),
        [load],
        max_cycle_step=1.0,
        length_tolerance=1e-7,
        cycle_tolerance=1e-4,
        max_trials=200,
    )
    assert result.termination == "spectrum_exhausted"
    assert result.history[0].k_max == pytest.approx(
        np.atleast_1d(crack.stress_intensity(load.maximum))
    )
    assert all(
        final > initial
        for initial, final in zip(
            result.history[0].sizes, result.history[-1].sizes
        )
    )
    fig, ax = crack.plot(result=result)
    assert ax.lines
    plt.close(fig)


@pytest.mark.parametrize(
    "radius, depth, half_length, reference",
    [
        (20.0, 5.0, 6.25, [1.106, 1.155]),
        (40.0, 8.0, 8.0, [1.072, 1.381]),
        (30.0, 3.5, 5.0, [1.113, 1.053875]),
    ],
)
def test_sc05_external_pipe_tension(
    radius: float, depth: float, half_length: float, reference: list[float]
) -> None:
    """Reproduce NASA TM-87594 Table 1 and an eight-corner midpoint."""
    crack = CircumferentialCylinderSurfaceCrack(
        radius, 10.0, depth, half_length
    )
    q = 1 + 1.464 * (depth / half_length) ** 1.65
    scale = 30.0 * math.sqrt(math.pi * depth / q)
    assert crack.stress_intensity(30.0) == pytest.approx(
        [factor * scale for factor in reference]
    )


@pytest.mark.parametrize(
    "radius, depth, half_length, reference",
    [
        (20.0, 2.0, 2.0 / 0.6, (0.813, 0.703)),
        (20.0, 5.0, 6.25, (0.751, 0.752)),
        (40.0, 8.0, 8.0, (0.713, 0.827)),
        (30.0, 3.5, 5.0, (0.788125, 0.73775)),
    ],
)
def test_sc05_internal_pipe_tension(
    radius: float,
    depth: float,
    half_length: float,
    reference: tuple[float, float],
) -> None:
    """Reproduce NASA TM-111707 Table 9 and an eight-corner midpoint."""
    crack = CircumferentialCylinderSurfaceCrack(
        radius, 10.0, depth, half_length, internal=True
    )
    scale = 30.0 * math.sqrt(math.pi * depth)
    assert crack.stress_intensity(30.0) == pytest.approx(
        [factor * scale for factor in reference]
    )


@pytest.mark.parametrize(
    "depth, reference", [(0.5, 0.84), (2.5, 0.62), (5.0, 1.0)]
)
def test_sc08_rolled_thread_tension(depth: float, reference: float) -> None:
    """Use the minor diameter in NLR-TP-99313 Fig. 2 and Table 2."""
    crack = RolledBoltThreadSurfaceCrack(12.0, 10.0, depth)
    assert crack.stress_intensity(20.0) == pytest.approx(
        20.0 * math.sqrt(math.pi * depth) * reference
    )


def test_sc11_single_bore_crack_matches_published_curve() -> None:
    """Compare the two tips to the wide-plate NASA TM-85793 Fig. 9(c)."""
    crack = HoleBoreSurfaceCrack(1e6, 20.0, 20.0, 5.0, 5.0, 1)
    scale = math.sqrt(math.pi * 5.0 / 2.464)
    radial, bore = crack.stress_intensity(1.0)
    # The plot and fitted equations differ slightly at the two endpoints.
    assert radial / scale == pytest.approx(1.8, abs=0.11)
    assert bore / scale == pytest.approx(2.75, abs=0.11)
    two = replace(crack, crack_count=2)
    # Equation 64: when a/t=c/r=0.5, the product a*c/(t*r) is 0.25.
    factor = math.sqrt((4 / math.pi + 0.125) / (4 / math.pi + 0.25))
    assert crack.stress_intensity(1.0) == pytest.approx(
        [factor * value for value in two.stress_intensity(1.0)]
    )


def test_sc11_single_crack_plot_preserves_the_front_coordinates() -> None:
    crack = HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 2.2, 2.5, 1)
    fig, ax = crack.plot()
    try:
        coordinates = ax.lines[-1].get_xydata()
        assert np.isfinite(coordinates).all()
        np.testing.assert_allclose(
            coordinates[[0, len(coordinates) // 2, -1]],
            [[6.0, -2.5], [8.2, 0.0], [6.0, 2.5]],
            atol=1e-12,
        )
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "crack",
    [
        CircumferentialCylinderSurfaceCrack(20.0, 10.0, 1.0, 1.25),
        CircumferentialCylinderSurfaceCrack(20.0, 10.0, 4.0, 7.0),
        RolledBoltThreadSurfaceCrack(12.0, 10.0, 5.01),
        RolledBoltThreadSurfaceCrack(10.0, 12.0, 1.0),
        HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 4.0, 6.0, 1),
        HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 2.2, 2.5, 3),
    ],
)
def test_other_surface_cases_reject_invalid_geometry(
    crack: (
        CircumferentialCylinderSurfaceCrack
        | RolledBoltThreadSurfaceCrack
        | HoleBoreSurfaceCrack
    ),
) -> None:
    with pytest.raises(ValueError, match="Geometry"):
        crack.stress_intensity(25.0)


@pytest.mark.parametrize(
    "crack",
    [
        CircumferentialCylinderSurfaceCrack(20.0, 10.0, 4.0, 5.0),
        CircumferentialCylinderSurfaceCrack(
            20.0, 10.0, 4.0, 5.0, internal=True
        ),
        RolledBoltThreadSurfaceCrack(12.0, 10.0, 1.5),
        HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 2.2, 2.5, 2),
    ],
)
def test_ordered_surface_growth_and_profiles(
    crack: (
        CircumferentialCylinderSurfaceCrack
        | RolledBoltThreadSurfaceCrack
        | HoleBoreSurfaceCrack
    ),
) -> None:
    curve = NasgroCurve(1e-10, 2.0, 0.5, 1.0, 25.0, 0.0, 500.0, 2.0, 0.3)
    loads = [LoadBlock(10.0, 70.0, 1_000), LoadBlock(20.0, 90.0, 1_000)]
    result = calc_crack_growth(
        crack,
        curve,
        loads,
        max_cycle_step=10.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=400,
    )
    assert result.termination == "spectrum_exhausted"
    assert result.final_cycles == 2_000
    first, last = result.history[0], result.history[-1]
    assert first.k_max == pytest.approx(
        np.atleast_1d(crack.stress_intensity(70.0))
    )
    assert all(end > start for start, end in zip(first.sizes, last.sizes))
    fig, ax = crack.plot(result=result)
    try:
        initial, final = ax.lines[-2:]
        assert initial.get_label() == "Initial crack"
        assert final.get_label() == "Final accepted crack"
        assert not np.allclose(
            initial.get_xdata(), final.get_xdata(), equal_nan=True
        )
    finally:
        from matplotlib import pyplot as plt

        plt.close(fig)


def test_sc11_stops_on_the_admissible_side_of_the_aspect_limit() -> None:
    crack = HoleBoreSurfaceCrack(80.0, 12.0, 12.0, 2.2, 2.5, 2)
    curve = NasgroCurve(1e-10, 2.0, 0.5, 1.0, 25.0, 0.0, 500.0, 2.0, 0.3)
    loads = [LoadBlock(10.0, 70.0, 50_000), LoadBlock(20.0, 90.0, 25_005)]
    result = calc_crack_growth(
        crack,
        curve,
        loads,
        max_cycle_step=10.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=2 * sum(math.ceil(block.cycles / 10.0) for block in loads),
    )
    assert result.termination == "geometry_limit"
    assert 50_000 < result.final_cycles < 75_005
    depth, bore_span = result.history[-1].sizes
    assert bore_span / depth <= 2.0
    assert bore_span / depth == pytest.approx(2.0, abs=1e-6)
    replace(crack, depth=depth, half_length=bore_span).stress_intensity(90.0)


@pytest.mark.parametrize(
    "fraction, reference", [(0.1, 1.1892), (0.4, 2.1114), (0.8, 11.955)]
)
def test_edge_crack_uniform_tension_reference(
    fraction: float, reference: float
) -> None:
    """Compare the Tada fit to NASA NTRS 19860020138 Table 3."""
    crack = EdgeThroughCrack(50.0, 50.0 * fraction)
    factor = crack.stress_intensity(1.0) / math.sqrt(math.pi * crack.length)
    assert factor == pytest.approx(reference, rel=0.01)


def test_edge_crack_grows_and_checks_the_solution_domain() -> None:
    crack = EdgeThroughCrack(50.0, 5.0)
    result = calc_crack_growth(
        crack,
        a357_curve(),
        [LoadBlock(20.0, 115.0, 150.0)],
        max_cycle_step=1.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=150,
    )
    assert result.termination == "spectrum_exhausted"
    assert result.final_cycles == 150.0
    assert result.history[-1].sizes[0] > crack.length
    assert result.dimension_names == ("Length",)
    with pytest.raises(ValueError, match="Geometry"):
        EdgeThroughCrack(50.0, 41.0).stress_intensity(1.0)


def test_through_cracks_net_section_in_membrane_tension() -> None:
    assert CenterThroughCrack(50.0, 5.0).net_section_stress(90.0) == 100.0
    # Edge: 90 mm ligament, 5 mm load eccentricity and 0.74 of the
    # outer fibre distance. These are per unit plate thickness.
    area = 90.0
    bending = (100.0 * 100.0 * 5.0) * (0.74 * 45.0) / (area**3 / 12)
    crack = EdgeThroughCrack(100.0, 10.0)
    assert crack.net_section_stress(100.0) == pytest.approx(
        10000.0 / area + bending
    )
    with pytest.raises(ValueError, match="Load"):
        crack.net_section_stress(-1.0)


def test_surface_crack_net_section_against_section_integrals() -> None:
    """Independently integrate the removed half-ellipse's section moments."""
    width, thickness, depth, half_length = 20.0, 10.0, 4.0, 4.0
    points, weights = np.polynomial.legendre.leggauss(24)
    angle = (points + 1) * math.pi / 4
    z = depth * np.sin(angle)
    d_area = (
        weights * math.pi / 4 * 2 * half_length * depth * np.cos(angle) ** 2
    )
    area = width * thickness - d_area.sum()
    centroid = (width * thickness**2 / 2 - d_area @ z) / area
    inertia = width * thickness**3 / 3 - d_area @ z**2 - area * centroid**2
    force = 100.0 * width * thickness
    moment = force * (centroid - thickness / 2)
    expected = force / area + moment * 0.87 * centroid / inertia
    crack = SemiEllipticalSurfaceCrack(width / 2, thickness, depth, half_length)
    assert crack.net_section_stress(100.0) == pytest.approx(expected)


def test_surface_crack_finite_element_reference():
    # NASA TP-1578 Table I, tension, a/c=0.6, a/t=0.4 and c/b=0.2.
    a = 6.0
    shape = 0.6
    geometry = SemiEllipticalSurfaceCrack(50.0, 15.0, a, 10.0)
    depth, surface = geometry.stress_intensity(1.0)
    scale = math.sqrt(math.pi * a / (1 + 1.464 * shape**1.65))
    # The report compares fit error against the maximum K in the case.
    absolute_tolerance = 0.05 * 1.145
    assert depth / scale == pytest.approx(1.145, abs=absolute_tolerance)
    assert surface / scale == pytest.approx(1.015, abs=absolute_tolerance)


def test_sc01_deep_tension_solution() -> None:
    """Check the two endpoint factors from NASA TM-83200, Eqs. 16–25."""
    geometry = SemiEllipticalSurfaceCrack(50.0, 15.0, 6.0, 5.0)
    assert geometry.stress_intensity(1.0) == pytest.approx(
        (2.635128314028900, 3.310012076752532)
    )
    with pytest.raises(ValueError, match="Geometry"):
        replace(geometry, depth=6.01).stress_intensity(1.0)


def test_sc01_growth_shape_against_newman_raju() -> None:
    """Compare the 2219-T87 predicted path in NASA TP-1578, Fig. 12."""
    # In Appendix A both tips share a Paris exponent of 4 and the c-tip
    # range multiplier is 0.9. Applied stress, C and plate width only scale
    # the growth time, so use normalized inputs to compare shape at fixed a/t.
    curve = NasgroCurve(
        coefficient=1.0,
        exponent=4.0,
        p=0.0,
        q=0.0,
        threshold_zero=0.0,
        threshold_fanning=0.0,
        toughness=100.0,
        constraint=2.0,
        peak_to_flow=0.3,
    )
    result = calc_crack_growth(
        SemiEllipticalSurfaceCrack(10.0, 1.0, 0.08, 0.08),
        curve,
        [LoadBlock(0.0, 1.0, 100)],
        max_cycle_step=0.01,
        length_tolerance=1e-7,
        cycle_tolerance=1e-7,
        max_trials=100_000,
    )
    depth, half_length = np.array([point.sizes for point in result.history]).T
    assert result.termination == "geometry_limit"
    assert depth[-1] == pytest.approx(0.8, abs=1e-6)
    assert max(depth / half_length) > 1.0
    # Predicted line read from Figure 12, which resolves a/c to about 0.01.
    ratios = np.interp([0.2, 0.4, 0.6, 0.75], depth, depth / half_length)
    assert ratios == pytest.approx([1.015, 0.98, 0.93, 0.89], abs=0.015)


def test_sc01_depth_history_against_nasa_flagro() -> None:
    """Check NASA TM-100383 case 5576 before plate breakthrough."""
    inch = 25.4
    ksi = 6.894757293
    geometry = SemiEllipticalSurfaceCrack(
        2 * inch, 0.5 * inch, 0.06 * inch, 0.06 * inch
    )
    maximum = 57 * ksi
    minimum = 0.05 * maximum
    exponent = 3.54
    coefficient = 7.63e-11 * inch / (ksi * math.sqrt(inch)) ** exponent
    curve = NasgroCurve(
        coefficient=coefficient,
        exponent=exponent,
        p=0.0,
        q=0.0,
        threshold_zero=0.0,
        threshold_fanning=0.0,
        toughness=100 * ksi * math.sqrt(inch),
        constraint=2.0,
        peak_to_flow=0.3,
    )
    # At fixed R, cancel the constant Newman opening factor to recover
    # the reported Walker m=1 law. This uses no observed growth to fit C.
    k_min = geometry.stress_intensity(minimum)[0]
    k_max = geometry.stress_intensity(maximum)[0]
    walker_rate = coefficient * (k_max - k_min) ** exponent
    nasgro_rate = curve.get_growth_rate(geometry.depth, k_min, k_max)
    curve = replace(curve, coefficient=coefficient * walker_rate / nasgro_rate)
    result = calc_crack_growth(
        geometry,
        curve,
        [LoadBlock(minimum, maximum, 40_000)],
        max_cycle_step=8.0,
        length_tolerance=1e-7,
        cycle_tolerance=0.001,
        max_trials=200_000,
    )
    assert result.termination == "spectrum_exhausted"
    # The published 8 ksi sqrt(in) cutoff is below both effective ranges.
    for point in result.history:
        assert min(np.subtract(point.k_max, point.k_min)) > (
            8 * ksi * math.sqrt(inch) / 0.9
        )
    cycles, depth = np.array(
        [(point.cycles, point.sizes[0] / inch) for point in result.history]
    ).T
    # Plot estimates on report p. 17. The depth axis has 0.2 in intervals.
    sampled = np.interp([10_000, 20_000, 30_000, 40_000], cycles, depth)
    assert sampled == pytest.approx([0.08, 0.10, 0.15, 0.29], abs=0.01)


def test_nasgro_published_curve_and_threshold():
    curve = a357_curve()
    intensity = 6.894757293 * math.sqrt(25.4)
    # Figure 1, fitted R=0.4 curve at delta K=10 ksi sqrt(in). The
    # logarithmic plot supports an approximate, rather than tabular, value.
    observed_rate = curve.get_growth_rate(
        100.0, (10 / 0.6 - 10) * intensity, 10 / 0.6 * intensity
    )
    assert 1e-6 < observed_rate / 25.4 < 5e-6
    assert curve.get_growth_rate(100.0, 0.0, intensity) == 0.0
    with pytest.raises(ValueError, match="Load"):
        curve.get_growth_rate(100.0, 0.0, curve.toughness)


@pytest.mark.parametrize(
    "geometry, dimensions",
    [
        (CenterThroughCrack(50.0, 5.0), 1),
        (SemiEllipticalSurfaceCrack(50.0, 15.0, 6.0, 10.0), 2),
    ],
)
def test_ordered_loads_and_convergence(geometry, dimensions):
    curve = a357_curve()
    schedule = [LoadBlock(20.0, 115.0, 200.5), LoadBlock(0.0, 120.0, 150.0)]
    controls = dict(
        length_tolerance=1e-6, cycle_tolerance=1e-4, max_trials=10000
    )
    coarse = calc_crack_growth(
        geometry, curve, schedule, max_cycle_step=1.0, **controls
    )
    fine = calc_crack_growth(
        geometry, curve, schedule, max_cycle_step=0.5, **controls
    )
    reverse = calc_crack_growth(
        geometry, curve, schedule[::-1], max_cycle_step=0.5, **controls
    )
    assert fine.termination == "spectrum_exhausted"
    assert fine.final_cycles == 350.5
    assert len(fine.history[0].sizes) == dimensions
    for initial, final in zip(fine.history[0].sizes, fine.history[-1].sizes):
        assert final > initial
    if dimensions == 2:
        # Independent RK4 calculation of TP-1578 and NASGRO 3.0 including
        # the free-surface range correction, with 4,000 steps per block.
        assert fine.history[-1].sizes == pytest.approx(
            (6.012798579563954, 10.004135700773052), abs=2e-6
        )
    assert coarse.history[-1].sizes == pytest.approx(
        fine.history[-1].sizes, abs=2e-6
    )
    assert [point.block for point in fine.history] == sorted(
        point.block for point in fine.history
    )
    assert any(
        a != b
        for a, b in zip(fine.history[-1].sizes, reverse.history[-1].sizes)
    )


def test_budget_and_initial_toughness():
    geometry = CenterThroughCrack(50.0, 5.0)
    curve = a357_curve()
    controls = dict(
        max_cycle_step=1.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=1,
    )
    loads = [LoadBlock(0.0, 80.0, 10.0)]
    with pytest.raises(
        RuntimeError,
        match=r"1-trial budget in load block 1 after 1 cumulative cycles.*max_trials",
    ):
        calc_crack_growth(geometry, curve, loads, **controls)
    immediate = calc_crack_growth(
        geometry, replace(curve, toughness=1.0), loads, **controls
    )
    assert immediate.termination == "toughness"
    assert immediate.final_cycles == 0
    fig, ax = immediate.plot()
    try:
        assert not ax.has_data()
        assert ax.get_title() == "No accepted crack states"
        (line,) = ax.plot([0, 1], [5, 5.1])
        ax.set_title("Existing calculation")
        assert immediate.plot(ax=ax) == (fig, ax)
        assert list(ax.lines) == [line]
        assert ax.get_title() == "Existing calculation"
    finally:
        plt.close(fig)


def test_center_crack_life_against_separated_integral():
    """Compare the terminal cycle count to independent quadrature."""
    start, end, half_width = 5.0, 6.0, 50.0
    maximum, minimum = 20.0, 18.0
    coefficient = 1e-5
    target_toughness = maximum * math.sqrt(
        math.pi * end / math.cos(math.pi * end / (2 * half_width))
    )
    curve = NasgroCurve(
        coefficient=coefficient,
        exponent=2.0,
        p=0.0,
        q=0.0,
        threshold_zero=0.0,
        threshold_fanning=0.0,
        toughness=target_toughness,
        constraint=3.0,
        peak_to_flow=0.6,
    )

    # At R=0.9 these closure inputs give f=R. With n=2 and p=q=0,
    # integrating the reciprocal growth rate gives the life to the cutoff.
    def integrand(length):
        return math.cos(math.pi * length / (2 * half_width)) / (
            math.pi * length * coefficient * (maximum - minimum) ** 2
        )

    segments = 10_000
    width = (end - start) / segments
    expected = width * math.fsum(
        integrand(start + (i + 0.5) * width) for i in range(segments)
    )
    coarse = calc_crack_growth(
        CenterThroughCrack(half_width, start),
        curve,
        [LoadBlock(minimum, maximum, 2 * expected)],
        max_cycle_step=20.0,
        length_tolerance=1e-3,
        cycle_tolerance=1.0,
        max_trials=20_000,
    )
    result = calc_crack_growth(
        CenterThroughCrack(half_width, start),
        curve,
        [LoadBlock(minimum, maximum, 2 * expected)],
        max_cycle_step=0.25,
        length_tolerance=1e-7,
        cycle_tolerance=1e-5,
        max_trials=20_000,
    )
    assert result.termination == "toughness"
    assert coarse.termination == "toughness"
    assert abs(result.final_cycles - expected) < abs(
        coarse.final_cycles - expected
    )
    assert 0 < result.final_cycles < 2 * expected
    assert result.final_cycles == pytest.approx(expected, rel=2e-4)
    assert result.history[-1].sizes[0] == pytest.approx(end, abs=1e-6)


def test_toughness_crossing_at_start_of_next_block():
    geometry = CenterThroughCrack(50.0, 5.0)
    curve = replace(a357_curve(), toughness=geometry.stress_intensity(60.0))
    result = calc_crack_growth(
        geometry,
        curve,
        [LoadBlock(10.0, 10.0, 50.5), LoadBlock(10.0, 80.0, 100.0)],
        max_cycle_step=10.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=100,
    )
    assert result.termination == "toughness"
    assert result.final_cycles == 50.5
    assert result.history[-1].sizes == (5.0,)


def test_cycle_resolution_error_is_distinct_from_trial_budget():
    geometry = CenterThroughCrack(50.0, 5.0)
    result_curve = a357_curve()
    with pytest.raises(RuntimeError, match="too small.*load block 2"):
        calc_crack_growth(
            geometry,
            result_curve,
            [LoadBlock(1.0, 1.0, 2.0**54), LoadBlock(1.0, 1.0, 0.5)],
            max_cycle_step=2.0**54,
            length_tolerance=1e-6,
            cycle_tolerance=1e-4,
            max_trials=10,
        )


def test_sc07_tensile_intensity_against_flagro_reference() -> None:
    """NASA TM-102165 Table 5, RD1, in ksi and inches before conversion."""
    crack = RoundBarSurfaceCrack(diameter=0.90 * 25.4, depth=0.400 * 25.4)
    intensity = crack.stress_intensity(47.2 * 6.894757293)
    assert intensity / (6.894757293 * math.sqrt(25.4)) == pytest.approx(
        73.9, abs=0.05
    )


@pytest.mark.parametrize(
    "stress, initial, final, measured_life, flagro_ratio",
    [
        (23.57, 0.0421, 0.1317, 200014, 1.39),
        (18.82, 0.0637, 0.2780, 380855, 1.11),
        (15.64, 0.0657, 0.2030, 787332, 0.89),
    ],
    ids=["RD-1T", "RD-2T", "RD-3T"],
)
def test_sc07_geometry_against_flagro_life_prediction(
    stress: float,
    initial: float,
    final: float,
    measured_life: int,
    flagro_ratio: float,
) -> None:
    """Use the separate FNK law in NASA TM-102165 to check SC07 life.

    Table 12 gives measured lives and FLAGRO-to-measured ratios. Equations
    (2)–(9) and Table 10 define the Ti-6Al-4V rate law in inch/ksi units.
    The published prediction ratio is rounded to two decimal places.
    """
    inch = 25.4
    ksi = 6.894757293
    diameter = 0.9
    ratio = 0.1
    constraint = 2.0
    peak_to_flow = 0.3
    opening_zero = (
        0.825 - 0.34 * constraint + 0.05 * constraint**2
    ) * math.cos(math.pi * peak_to_flow / 2) ** (1 / constraint)
    opening_linear = (0.415 - 0.071 * constraint) * peak_to_flow
    opening_cubic = 2 * opening_zero + opening_linear - 1
    opening_quadratic = 1 - opening_zero - opening_linear - opening_cubic
    opening = (
        opening_zero
        + opening_linear * ratio
        + opening_quadratic * ratio**2
        + opening_cubic * ratio**3
    )
    threshold = 3.5 * 4 / math.pi * math.atan(1 - ratio)

    depths = np.linspace(initial, final, 1001)
    intensity = np.array(
        [
            RoundBarSurfaceCrack(
                diameter * inch, depth * inch
            ).stress_intensity(stress * ksi)
            / (ksi * math.sqrt(inch))
            for depth in depths
        ]
    )
    delta = (1 - ratio) * intensity
    rate = (
        2.42e-9
        * ((1 - max(ratio, opening)) * intensity) ** 3.007
        * (1 - threshold / delta) ** 0.25
        / (1 - intensity / 75.0) ** 0.75
    )
    increment = np.diff(depths) * (1 / rate[:-1] + 1 / rate[1:]) / 2
    assert increment.sum() / measured_life == pytest.approx(
        flagro_ratio, abs=0.005
    )


def test_sc07_propagates_depth_and_rejects_diameter_midpoint() -> None:
    crack = RoundBarSurfaceCrack(100.0, 4.0)
    result = calc_crack_growth(
        crack,
        replace(a357_curve(), threshold_zero=0.0),
        [LoadBlock(20.0, 120.0, 150.0)],
        max_cycle_step=1.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=150,
    )
    assert result.termination == "spectrum_exhausted"
    assert result.final_cycles == 150
    assert result.dimension_names == ("Depth",)
    assert result.history[-1].sizes[0] > crack.depth
    assert result.history[0].k_max == (crack.stress_intensity(120.0),)
    with pytest.raises(ValueError, match="Geometry"):
        RoundBarSurfaceCrack(100.0, 50.0).stress_intensity(120.0)


@pytest.mark.parametrize(
    "geometry, correction",
    [
        (SphereThroughCrack(100.0, 1.0, 10.0), 4.0**0.4),
        (AxialCylinderThroughCrack(100.0, 1.0, 10.0), math.sqrt(2.736)),
    ],
)
def test_through_shell_factors_at_unit_curvature(geometry, correction) -> None:
    """NASA CR-4706 A-27 and A-36 at c/sqrt(Rt) = 1."""
    assert geometry.stress_intensity(100.0) == pytest.approx(
        100.0 * math.sqrt(math.pi * 10.0) * correction
    )


@pytest.mark.parametrize(
    "radius_ratio, angle, reference", [(10.0, 10, 1.05), (40.0, 40, 2.16)]
)
def test_tc08_tension_factor_against_shell_finite_elements(
    radius_ratio: float, angle: float, reference: float
) -> None:
    """Compare Forman/Sanders factors with Rege, Table 8.2."""
    radius = 100.0
    half_length = radius * math.radians(angle)
    geometry = CircumferentialCylinderThroughCrack(
        radius, radius / radius_ratio, half_length, 3000.0, 0.3
    )
    factor = geometry.stress_intensity(1.0) / math.sqrt(math.pi * half_length)
    # The fit and the shell finite-element table are different solutions.
    assert factor == pytest.approx(reference, abs=0.02)


@pytest.mark.parametrize(
    "geometry, invalid",
    [
        (SphereThroughCrack(100.0, 1.0, 10.0), {"half_length": 30.1}),
        (AxialCylinderThroughCrack(100.0, 1.0, 10.0), {"half_length": 100.1}),
        (
            CircumferentialCylinderThroughCrack(100.0, 1.0, 10.0, 2500.0, 0.3),
            {"length": 1900.0},
        ),
    ],
)
def test_through_shell_growth_and_domain(geometry, invalid) -> None:
    result = calc_crack_growth(
        geometry,
        replace(a357_curve(), threshold_zero=0.0),
        [LoadBlock(0.0, 40.0, 10.0), LoadBlock(10.0, 50.0, 10.0)],
        max_cycle_step=1.0,
        length_tolerance=1e-6,
        cycle_tolerance=1e-4,
        max_trials=40,
    )
    assert result.final_cycles == 20
    assert result.history[-1].sizes[0] > geometry.half_length
    assert result.history[0].k_max == (geometry.stress_intensity(40.0),)
    with pytest.raises(ValueError, match="Geometry"):
        replace(geometry, **invalid).stress_intensity(40.0)
