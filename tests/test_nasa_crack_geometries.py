"""Published NASA stress-intensity comparisons for cylindrical cracks."""

from math import pi, sqrt

import pytest

from py_fatigue.geometry.cylinder import (
    AnnularCylinderSurfaceCrack,
    CircumferentialCylinderSurfaceCrack,
)


@pytest.mark.parametrize(
    "depth_ratio, internal, reference",
    [
        (0.3, True, 1.060),
        (0.3, False, 1.317),
        (0.4, True, 1.085),
        (0.4, False, 1.427),
        (0.5, True, 1.131),
        (0.5, False, 1.572),
    ],
)
def test_sc06_against_nied_erdogan(
    depth_ratio: float, internal: bool, reference: float
) -> None:
    """Compare pure axial tension with NASA CR-165988 Tables 8–13."""
    # https://ntrs.nasa.gov/api/citations/19820018833/downloads/19820018833.pdf#page=21
    thickness = 10.0
    depth = depth_ratio * thickness
    geometry = AnnularCylinderSurfaceCrack(
        thickness, thickness, depth, internal=internal
    )
    # The source defines k = K / sqrt(pi), so its k / (S * sqrt(a))
    # equals the ratio below for a unit axial stress.
    normalized = geometry.stress_intensity(1.0) / sqrt(pi * depth)
    # A 1% regression tolerance allows for the different numerical methods.
    assert normalized == pytest.approx(reference, rel=0.01)


def test_external_sc05_against_delale_erdogan() -> None:
    """Compare the deepest point with the line-spring result in TM-87594."""
    # https://ntrs.nasa.gov/api/citations/19850027111/downloads/19850027111.pdf#page=10
    aspect = 0.775
    depth = 8.0
    geometry = CircumferentialCylinderSurfaceCrack(
        53.74, 10.0, depth, depth / aspect
    )
    shape_factor = 1.0 + 1.464 * aspect**1.65
    deepest, _ = geometry.stress_intensity(1.0)
    normalized = deepest / sqrt(pi * depth / shape_factor)
    # Use the difference between the two methods reported on page 9.
    line_spring = 1.276
    finite_element = 1.161
    assert normalized == pytest.approx(
        line_spring, abs=line_spring - finite_element
    )
