"""Regression checks against the USAF Damage Tolerant Design Handbook."""

import numpy as np
import pytest

from notebooks._examples.afgrow import (
    FAC1_CRACK_RATIOS,
    FAC1_SIF,
    MERC3_COEFFICIENT,
    MERC3_EXPONENT,
    MERC3_FINAL_LENGTH,
    MERC3_INITIAL_LENGTH,
    MERC3_PUBLISHED_CYCLES,
    MERC3_STRESS_RANGE,
    crack_history,
    fac1_totals,
    merc3_beta_histories,
    merc3_constant_beta,
    paris_reference_cycles,
)


def test_merc3_constant_beta_life() -> None:
    """The reference quadrature reproduces Eq. (11)."""
    length = np.linspace(MERC3_INITIAL_LENGTH, MERC3_FINAL_LENGTH, 4801)
    exact_lives = []
    for beta in (1.0, 1.1):
        delta_k = beta * MERC3_STRESS_RANGE * np.sqrt(np.pi * length)
        cycles = paris_reference_cycles(
            length, delta_k, MERC3_COEFFICIENT, MERC3_EXPONENT
        )
        exact = merc3_constant_beta(beta, length)
        assert cycles[-1] == pytest.approx(exact[-1], rel=5e-5)
        exact_lives.append(exact[-1])
    reference, increased = exact_lives
    assert increased / reference == pytest.approx(1.1**-3.6)


def test_merc3_digitized_beta_life() -> None:
    """Figure MERC-3.5 is an approximate check on the digitized input."""
    length = np.linspace(MERC3_INITIAL_LENGTH, MERC3_FINAL_LENGTH, 1201)
    histories = merc3_beta_histories(length)
    finer = merc3_beta_histories(
        np.linspace(MERC3_INITIAL_LENGTH, MERC3_FINAL_LENGTH, 2401)
    )

    for case, published in MERC3_PUBLISHED_CYCLES.items():
        _, cycles = histories[case]
        assert np.all(np.diff(cycles) > 0)
        assert cycles[-1] == pytest.approx(finer[case][1][-1], abs=1)
        assert cycles[-1] == pytest.approx(published, rel=0.02)


@pytest.mark.parametrize("source", list(FAC1_SIF))
def test_fac1_mode_i_superposition(source: str) -> None:
    """Tables FAC-1.1 and FAC-1.2 round components and totals separately."""
    np.testing.assert_allclose(
        fac1_totals()[source], FAC1_SIF[source][2], atol=0.015, rtol=0
    )


def test_paris_growth_under_proportionally_scaled_loads() -> None:
    """At constant reference K, each cycle makes a known crack increment."""
    length = np.array([0.1, 1.1])
    reference = paris_reference_cycles(length, np.array([2.0, 2.0]), 0.125, 2.0)
    np.testing.assert_allclose(reference, [0.0, 2.0])

    fractions = np.array([0.5, 1.0, 0.5, 1.0, 1.0])
    history, reached = crack_history(length, reference, fractions, 2.0)
    assert reached
    np.testing.assert_allclose(history, [0.1, 0.225, 0.725, 0.85, 1.1])

    history, reached = crack_history(length, reference, fractions[:3], 2.0)
    assert not reached
    np.testing.assert_allclose(history, [0.1, 0.225, 0.725, 0.85])


@pytest.mark.parametrize("source", list(FAC1_SIF))
def test_fac1_variable_paris_life(source: str) -> None:
    """Compare the gridded life with the exact piecewise-linear K integral."""
    table_length = FAC1_CRACK_RATIOS
    length = np.union1d(
        np.linspace(table_length[0], table_length[-1], 1001), table_length
    )
    total = fac1_totals()[source]
    delta_k = np.interp(length, table_length, total)
    load_fraction = np.tile([0.5, 0.75, 1.0], 20_000)
    reference = paris_reference_cycles(
        length, delta_k, MERC3_COEFFICIENT, MERC3_EXPONENT
    )
    power = 1 - MERC3_EXPONENT
    gradient = np.diff(total) / np.diff(table_length)
    exact_life = np.sum(
        np.diff(total**power) / (power * MERC3_COEFFICIENT * gradient)
    )
    assert reference[-1] == pytest.approx(exact_life, rel=1e-6)
    history, reached = crack_history(
        length, reference, load_fraction, MERC3_EXPONENT
    )
    assert reached
    assert history[0] == length[0] and history[-1] == length[-1]
    equivalent_cycles = 0.0
    for applied, load in enumerate(load_fraction, start=1):
        equivalent_cycles += load**MERC3_EXPONENT
        if equivalent_cycles >= exact_life:
            break
    assert history.size - 1 == applied
