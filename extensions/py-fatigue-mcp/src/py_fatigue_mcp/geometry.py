"""Evaluate stress intensity for supported Py-Fatigue geometries."""

from typing import Annotated

from mcp.server.mcpserver.exceptions import ToolError
import numpy as np
from pydantic import BaseModel, Field

from .crack_growth import CrackGeometry, GEOMETRY_TYPES
from .models import Nonnegative, Number


class IntensityResult(BaseModel):
    """One row per supplied tensile stress, in native crack-tip order."""

    stress_mpa: list[Number]
    intensity_mpa_sqrt_mm: list[list[Number]]


def geometry_stress_intensity(
    geometry: CrackGeometry,
    stress_mpa: Annotated[
        list[Nonnegative], Field(min_length=1, max_length=1000)
    ],
) -> IntensityResult:
    """Evaluate opening-mode stress intensity for any ordered geometry.

    Use the opening stress specified by the geometry case. The intensities
    are returned in MPa sqrt(mm), in the native crack-tip order.
    """
    try:
        crack = GEOMETRY_TYPES[geometry.case](
            **geometry.model_dump(exclude={"case"})
        )
        values = [
            np.atleast_1d(crack.stress_intensity(stress))
            for stress in stress_mpa
        ]
    except (ValueError, OverflowError) as error:
        raise ToolError(f"Cannot evaluate the geometry: {error}") from error
    if any(not np.isfinite(row).all() for row in values):
        raise ToolError("Geometry evaluation produced a non-finite intensity.")
    return IntensityResult(
        stress_mpa=stress_mpa,
        intensity_mpa_sqrt_mm=[row.tolist() for row in values],
    )
