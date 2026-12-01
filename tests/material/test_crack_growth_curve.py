# -*- coding: utf-8 -*-
"""Tests for the crack growth curve module."""

import pytest
import numpy as np
from matplotlib import pyplot as plt
from py_fatigue.material.crack_growth_curve import (
    NasgroCurve,
    ParisCurve,
    WalkerCurve,
)
from py_fatigue.material.crack_growth_curve import _calc_growth_rate, _calc_sif


def test_pure_paris_curve():
    paris_pure = ParisCurve(slope=3.1, intercept=1.2e-14)
    assert paris_pure.linear
    assert paris_pure.slope == 3.1
    assert paris_pure.intercept == 1.2e-14
    assert paris_pure.threshold == 0
    assert paris_pure.critical == np.inf
    assert paris_pure.threshold_growth_rate == paris_pure.get_growth_rate(
        paris_pure.threshold
    )
    assert np.isinf(paris_pure.critical_growth_rate)
    assert np.isinf(paris_pure.get_growth_rate(paris_pure.critical))
    assert len(paris_pure.get_knee_growth_rate()) == 0
    with pytest.raises(ValueError):
        paris_pure.get_knee_growth_rate(check_knee=True)
    with pytest.raises(ValueError):
        paris_pure.get_knee_sif(check_knee=True)
    assert paris_pure.__str__() == paris_pure.name
    paris_pure.format_name()
    assert paris_pure.name == paris_pure.name.replace("<br>", "\n")
    paris_pure.format_name(html_format=True)
    assert paris_pure.name == paris_pure.name.replace("\n", "<br>")
    with pytest.raises(ValueError):
        paris_pure.get_knee_growth_rate(check_knee=np.array([0]))
    with pytest.raises(ValueError):
        paris_pure.get_knee_sif(check_knee=np.array([0]))


def test_paris_curve_initialization():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    pc = ParisCurve(
        slope=slope, intercept=intercept, threshold=threshold, critical=critical
    )

    assert not pc.linear
    assert pc.__str__() == pc.name
    assert np.array_equal(pc.slope, slope)
    assert np.array_equal(pc.intercept, intercept)
    assert pc.threshold == threshold
    assert pc.critical == critical
    assert pc.get_growth_rate(threshold) == pc.threshold_growth_rate
    assert pc.get_growth_rate(critical) == pc.critical_growth_rate
    knee_gr = pc.get_knee_growth_rate()
    knee_sif = pc.get_knee_sif()
    assert len(knee_gr) == len(knee_sif)
    assert np.allclose(
        pc.get_knee_growth_rate(check_knee=knee_sif), knee_gr, rtol=1e-2
    )
    with pytest.raises(ValueError):
        pc.get_knee_growth_rate(check_knee=knee_sif[:-2])
    with pytest.raises(ValueError):
        pc.get_knee_growth_rate(check_knee=knee_sif[0])
    assert np.allclose(
        pc.get_knee_sif(check_knee=knee_sif), knee_sif, rtol=1e-2
    )
    with pytest.raises(ValueError):
        pc.get_knee_sif(check_knee=knee_gr[:-2])
    with pytest.raises(ValueError):
        pc.get_knee_sif(check_knee=knee_gr[0])
    # with pytest.raises(ValueError):
    #     pc.get_knee_sif(check_knee=knee_gr[:-2])
    assert np.all(knee_gr >= 0)
    assert np.all(knee_sif >= threshold)
    assert np.all(knee_sif <= critical)
    assert np.allclose(knee_gr, pc.get_growth_rate(knee_sif), rtol=1e-2)
    assert np.allclose(knee_sif, pc.get_sif(knee_gr), rtol=1e-2)
    assert np.allclose(
        pc.get_growth_rate(knee_sif),
        _calc_growth_rate(
            knee_sif, pc.slope, pc.intercept, pc.threshold, pc.critical
        ),
        rtol=1e-2,
    )
    assert np.allclose(
        pc.get_sif(knee_gr),
        _calc_sif(knee_gr, pc.slope, pc.intercept, pc.threshold, pc.critical),
        rtol=1e-2,
    )

    assert (
        _calc_growth_rate(
            np.array([threshold - 1e-2]),
            pc.slope,
            pc.intercept,
            pc.threshold,
            pc.critical,
        )
        == 0
    )

    assert (
        _calc_growth_rate(
            np.array([critical + 1e-2]),
            pc.slope,
            pc.intercept,
            pc.threshold,
            pc.critical,
        )
        == np.inf
    )


def test_paris_curve_from_knee_points():
    knee_sif = [20, 100, 500, 1000]
    knee_growth_rate = [1e-10, 1e-7, 1e-6, 1e-4]
    pc = ParisCurve.from_knee_points(
        knee_sif=knee_sif, knee_growth_rate=knee_growth_rate
    )

    assert np.allclose(pc.get_knee_sif(), knee_sif[1:-1], rtol=1e-2)
    assert np.allclose(
        pc.get_knee_growth_rate(), knee_growth_rate[1:-1], rtol=1e-2
    )


def test_paris_curve_equality_compares_parameters_and_type() -> None:
    curve = ParisCurve(3.0, 1e-12, color="blue")
    assert curve == ParisCurve(3.0, 1e-12, color="blue")
    assert curve != ParisCurve(4.0, 1e-12, color="blue")
    assert curve != WalkerCurve(3.0, 1e-12, color="blue")


@pytest.mark.parametrize(
    "threshold, critical, lower, upper",
    [(0.0, 200.0, 2.0, 200.0), (12.0, np.inf, 12.0, 1200.0)],
)
def test_paris_plot_uses_single_configured_limit(
    threshold: float, critical: float, lower: float, upper: float
) -> None:
    curve = ParisCurve(3.0, 1e-12, threshold=threshold, critical=critical)
    fig, axis = curve.plot()
    try:
        intensities = axis.lines[0].get_xdata()
        assert intensities[0] == pytest.approx(lower)
        assert intensities[-1] == pytest.approx(upper)
        assert np.all(np.isfinite(axis.lines[0].get_ydata()))
    finally:
        plt.close(fig)


def test_paris_curve_get_growth_rate():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    pc = ParisCurve(
        slope=slope, intercept=intercept, threshold=threshold, critical=critical
    )

    sif_range = np.linspace(20, 2000, 10)
    growth_rates = pc.get_growth_rate(sif_range)

    assert len(growth_rates) == len(sif_range)
    assert np.all(growth_rates >= 0)


def test_paris_curve_get_sif():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    pc = ParisCurve(
        slope=slope, intercept=intercept, threshold=threshold, critical=critical
    )

    growth_rate = np.logspace(-10, -4, 10)
    sif = pc.get_sif(growth_rate)

    assert len(sif) == len(growth_rate)
    assert np.all(sif >= threshold)
    assert np.all(sif <= critical)


def test_paris_curve_plot():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    pc = ParisCurve(
        slope=slope, intercept=intercept, threshold=threshold, critical=critical
    )

    fig, ax = pc.plot()
    assert fig is not None
    assert ax is not None


def test_pure_walker_curve():
    walker_pure = WalkerCurve(
        slope=3.1, intercept=1.2e-14, load_ratio=0.1, walker_exponent=0.5
    )
    assert walker_pure.linear
    assert walker_pure.slope == 3.1
    assert walker_pure.intercept == 1.2e-14
    assert walker_pure.threshold == 0
    assert walker_pure.critical == np.inf
    assert walker_pure.walker_exponent == 0.5
    assert walker_pure.load_ratio == 0.1
    assert walker_pure.threshold_growth_rate == walker_pure.get_growth_rate(
        walker_pure.threshold
    )
    assert np.isinf(walker_pure.critical_growth_rate)
    assert np.isinf(walker_pure.get_growth_rate(walker_pure.critical))
    assert len(walker_pure.get_knee_growth_rate()) == 0
    with pytest.raises(ValueError):
        walker_pure.get_knee_growth_rate(check_knee=True)
    with pytest.raises(ValueError):
        walker_pure.get_knee_sif(check_knee=True)
    assert walker_pure.__str__() == walker_pure.name
    walker_pure.format_name()
    assert walker_pure.name == walker_pure.name.replace("<br>", "\n")
    walker_pure.format_name(html_format=True)
    assert walker_pure.name == walker_pure.name.replace("\n", "<br>")
    with pytest.raises(ValueError):
        walker_pure.get_knee_growth_rate(check_knee=np.array([0]))
    with pytest.raises(ValueError):
        walker_pure.get_knee_sif(check_knee=np.array([0]))


def test_paris_curve_accepts_walker_parameters():
    slope = np.array([3.1])
    intercept = np.array([1.2e-14])

    curve = ParisCurve(
        slope=slope,
        intercept=intercept,
        load_ratio=0.1,
        walker_exponent=0.5,
    )

    assert curve.load_ratio == 0
    assert curve.walker_exponent == 0
    np.testing.assert_allclose(curve.walker_intercept, intercept)


def test_paris_curve_plot_filters_knees_above_critical():
    curve = ParisCurve(
        slope=[3.0, 4.0, 5.0],
        intercept=[1e-12, 1e-15, 1e-20],
        threshold=10.0,
        critical=50.0,
    )

    fig, ax = curve.plot()

    assert fig is not None
    assert ax is not None


def test_walker_curve_initialization():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=0.5,
        load_ratio=0.1,
    )

    assert not wc.linear
    assert wc.__str__() == wc.name
    assert np.array_equal(wc.slope, slope)
    assert np.array_equal(wc.intercept, intercept)
    assert wc.threshold <= threshold
    assert wc.critical <= critical
    assert wc.get_growth_rate(wc.threshold) == wc.threshold_growth_rate
    assert wc.get_growth_rate(wc.critical) == wc.critical_growth_rate
    knee_gr = wc.get_knee_growth_rate()
    knee_sif = wc.get_knee_sif()
    assert len(knee_gr) == len(knee_sif)
    assert np.allclose(
        wc.get_knee_growth_rate(check_knee=knee_sif), knee_gr, rtol=1e-2
    )
    with pytest.raises(ValueError):
        wc.get_knee_growth_rate(check_knee=knee_sif[:-2])
    with pytest.raises(ValueError):
        wc.get_knee_growth_rate(check_knee=knee_sif[0])
    assert np.allclose(
        wc.get_knee_sif(check_knee=knee_sif), knee_sif, rtol=1e-2
    )
    with pytest.raises(ValueError):
        wc.get_knee_sif(check_knee=knee_gr[:-2])
    with pytest.raises(ValueError):
        wc.get_knee_sif(check_knee=knee_gr[0])
    # with pytest.raises(ValueError):
    #     wc.get_knee_sif(check_knee=knee_gr[:-2])
    assert np.all(knee_gr >= 0)
    assert np.all(knee_sif >= threshold)
    assert np.all(knee_sif <= critical)
    assert np.allclose(knee_gr, wc.get_growth_rate(knee_sif), rtol=1e-2)
    assert np.allclose(knee_sif, wc.get_sif(knee_gr), rtol=1e-2)
    assert np.allclose(
        wc.get_growth_rate(knee_sif),
        _calc_growth_rate(
            knee_sif, wc.slope, wc.walker_intercept, wc.threshold, wc.critical
        ),
        rtol=1e-2,
    )
    assert np.allclose(
        wc.get_sif(knee_gr),
        _calc_sif(
            knee_gr, wc.slope, wc.walker_intercept, wc.threshold, wc.critical
        ),
        rtol=1e-2,
    )

    assert (
        _calc_growth_rate(
            np.array([wc.threshold - 1e-2]),
            wc.slope,
            wc.intercept,
            wc.threshold,
            wc.critical,
        )
        == 0
    )

    assert (
        _calc_growth_rate(
            np.array([critical + 1e-2]),
            wc.slope,
            wc.intercept,
            wc.threshold,
            wc.critical,
        )
        == np.inf
    )


def test_walker_curve_from_knee_points():
    knee_sif = [20, 100, 500, 1000]
    knee_growth_rate = [1e-10, 1e-7, 1e-6, 1e-4]
    wc = WalkerCurve.from_knee_points(
        knee_sif=knee_sif, knee_growth_rate=knee_growth_rate
    )

    assert np.allclose(wc.get_knee_sif(), knee_sif[1:-1], rtol=1e-2)
    assert np.allclose(
        wc.get_knee_growth_rate(), knee_growth_rate[1:-1], rtol=1e-2
    )


def test_walker_curve_get_growth_rate():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=0.5,
        load_ratio=0.2,
    )

    sif_range = np.linspace(20, 2000, 10)
    growth_rates = wc.get_growth_rate(sif_range)

    assert len(growth_rates) == len(sif_range)
    assert np.all(growth_rates >= 0)


def test_walker_curve_get_sif():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=0.4,
        load_ratio=0.3,
    )

    growth_rate = np.logspace(-10, -4, 10)
    sif = wc.get_sif(growth_rate)

    assert len(sif) == len(growth_rate)
    assert np.all(sif >= threshold)
    assert np.all(sif <= critical)


def test_walker_curve_plot():
    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=0.5,
        load_ratio=0.1,
    )

    fig, ax = wc.plot()
    assert fig is not None
    assert ax is not None


def test_walker_curve_multiple_load_ratios():
    """Assert that increasing the load ratios reduces the threshold and critical
    SIF"""

    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc_old = None
    w_exp = 0.5
    for r in [0, 0.1, 0.3, 0.5, 0.7, 0.9]:
        wc = WalkerCurve(
            slope=slope,
            intercept=intercept,
            threshold=threshold,
            critical=critical,
            walker_exponent=w_exp,
            load_ratio=r,
        )
        if wc_old is not None:
            assert np.all(wc.walker_intercept >= wc_old.walker_intercept)
            assert wc.critical <= wc_old.critical
        wc_old = wc


def test_walker_curve_change_load_ratios():
    """Assert that increasing the load ratios reduces the threshold and critical
    SIF"""
    import copy

    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc_old = None
    w_exp = 0.5
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=w_exp,
        load_ratio=0,
    )
    for r in [0.1, 0.3, 0.5, 0.7, 0.9]:
        wc_old = copy.copy(wc)
        wc.load_ratio = r
        assert np.all(wc.walker_intercept >= wc_old.walker_intercept)
        assert wc.critical <= wc_old.critical


def test_walker_curve_change_exponent():
    """Assert that increasing the Walker exponent towards 1 moves the curve
    closer to the Paris curve"""
    import copy

    slope = [2.88, 5.1, 8.16, 5.1, 2.88]
    intercept = [1e-16, 1e-20, 1e-27, 1e-19, 1e-13]
    threshold = 20
    critical = 2000
    wc_old = None
    w_exp = 0.5
    wc = WalkerCurve(
        slope=slope,
        intercept=intercept,
        threshold=threshold,
        critical=critical,
        walker_exponent=w_exp,
        load_ratio=0,
    )
    for w_e in [0, 0.25, 0.5, 0.75, 1]:
        wc_old = copy.copy(wc)
        wc.walker_exponent = w_e
        assert np.all(wc.walker_intercept >= wc_old.walker_intercept)
        assert wc.critical >= wc_old.critical
        assert wc.threshold >= wc_old.threshold

    pc = ParisCurve(
        slope=slope, intercept=intercept, threshold=threshold, critical=critical
    )

    # Assert that the two curves are the same when the exponent is 1
    assert wc.threshold == pc.threshold
    assert wc.critical == pc.critical
    assert np.allclose(wc.get_knee_sif(), pc.get_knee_sif(), rtol=1e-2)
    assert np.allclose(
        wc.get_knee_growth_rate(), pc.get_knee_growth_rate(), rtol=1e-2
    )


@pytest.mark.parametrize("ratio", [0.0, 0.35, 0.95])
def test_nasgro_inverse_recovers_stress_intensity_range(ratio: float) -> None:
    """A fixed crack dimension and ratio determine the positive branch."""
    curve = NasgroCurve(1e-10, 2.0, 0.5, 1.0, 25.0, 0.0, 500.0, 2.0, 0.3)
    maxima = np.array([160.0, 375.0, 499.9])
    rates = [curve.get_growth_rate(4.0, ratio * peak, peak) for peak in maxima]
    rates = np.array(rates)
    positive = rates > 0
    np.testing.assert_allclose(
        curve.get_sif(rates.reshape(1, -1), length=4.0, stress_ratio=ratio),
        np.where(positive, maxima * (1 - ratio), 0.0).reshape(1, -1),
        rtol=1e-10,
    )


def test_nasgro_inverse_long_crack_and_unattainable_rate() -> None:
    """Check an analytic case and the bounded rate when q is zero."""
    curve = NasgroCurve(1e-10, 2.0, 0.0, 0.0, 0.0, 0.0, 500.0, 2.0, 0.3)
    rate = curve.get_growth_rate(4.0, 0.0, 175.0)
    assert curve.get_sif(rate) == pytest.approx(175.0)
    assert curve.get_sif(0.0) == 0.0
    with pytest.raises(ValueError, match="below toughness"):
        curve.get_sif(1.0)
    for rate, length, ratio in [
        (np.nan, None, 0.0),
        (-1.0, None, 0.0),
        (0.0, None, 1.0),
        (0.0, -1.0, 0.0),
    ]:
        with pytest.raises(ValueError):
            curve.get_sif(rate, length=length, stress_ratio=ratio)


@pytest.mark.parametrize(
    "k_min, k_max, message",
    [
        ([0.0, 10.0], 100.0, "A sweep requires a scalar k_min"),
        (0.0, 501.0, "sweep upper bound <= toughness"),
        (0.0, [], "k_max must contain at least one intensity"),
    ],
)
def test_nasgro_plot_rejects_invalid_sample_domains(
    k_min: float | list[float], k_max: float | list[float], message: str
) -> None:
    curve = NasgroCurve(1e-10, 2.0, 0.5, 1.0, 25.0, 0.0, 500.0, 2.0, 0.3)
    with pytest.raises(ValueError, match=message):
        curve.plot(k_min=k_min, k_max=k_max)
