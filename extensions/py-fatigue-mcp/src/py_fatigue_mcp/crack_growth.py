"""MCP tool for load-history crack growth."""

from typing import Annotated, Iterator, Literal, Sequence

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field, FiniteFloat, StrictBool

from py_fatigue.crack_growth import (
    GrowthPoint,
    GrowthResult,
    LoadBlock,
    simulate_crack_growth,
)

from py_fatigue.geometry.plate import (
    CenterThroughCrack,
    EdgeThroughCrack,
    HoleBoreSurfaceCrack,
    OffsetHoleThroughCrack,
    PlateSurfaceCrackWithStressProfile,
    SemiEllipticalSurfaceCrack,
)
from py_fatigue.geometry.cylinder import (
    AnnularCylinderSurfaceCrack,
    AxialCylinderSurfaceCrack,
    AxialCylinderThroughCrack,
    CircumferentialCylinderSurfaceCrack,
    CircumferentialCylinderThroughCrack,
    RoundBarSurfaceCrack,
)
from py_fatigue.geometry.sphere import SphereThroughCrack
from py_fatigue.geometry.threaded import RolledBoltThreadSurfaceCrack
from py_fatigue.material.crack_growth_curve import (
    NasgroCurve,
    ParisCurve,
    WalkerCurve,
)

from .csv_io import CsvExport, CsvFile, read_csv_rows, write_csv_rows
from .models import InputModel, Nonnegative, Number, Positive, preview_indices
from .synthetic import (
    LOAD_COLUMNS,
    MAX_LOAD_BLOCKS,
    SyntheticLoads,
    TensileLoad,
    synthetic_loads,
)

MAX_TRIALS = 100_000


class TC01(InputModel):
    """Center through crack with plate half-width and crack half-length."""

    case: Literal["TC01"]
    half_width: Positive
    half_length: Positive


class TC02(InputModel):
    """Single edge through crack with full plate width and crack length."""

    case: Literal["TC02"]
    width: Positive
    length: Positive


class TC03(InputModel):
    """Single radial crack from a plate hole under remote tension."""

    case: Literal["TC03"]
    width: Positive
    hole_diameter: Positive
    edge_distance: Positive
    length: Positive


class ShellDimensions(InputModel):
    """Shell dimensions with mid-wall radius and crack half-length."""

    mean_radius: Positive
    thickness: Positive
    half_length: Positive


class TC06(ShellDimensions):
    """Sphere through crack opened by membrane tension."""

    case: Literal["TC06"]


class TC07(ShellDimensions):
    """Axial cylinder through crack opened by hoop membrane stress."""

    case: Literal["TC07"]


class TC08(ShellDimensions):
    """Circumferential cylinder through crack under axial tension."""

    case: Literal["TC08"]
    length: Positive
    poisson: Number


class SC01(InputModel):
    """Semi-elliptical surface crack under membrane tension."""

    case: Literal["SC01"]
    half_width: Positive
    thickness: Positive
    depth: Positive
    half_length: Positive


class SC02(InputModel):
    """Plate surface crack under a proportional cubic opening profile."""

    case: Literal["SC02"]
    half_width: Positive
    thickness: Positive
    depth: Positive
    half_length: Positive
    profile: Annotated[
        tuple[Number, Number, Number, Number], Field(strict=False)
    ] = (1.0, 0.0, 0.0, 0.0)


class SC04(InputModel):
    """Axial surface crack in a cylinder under bore pressure."""

    case: Literal["SC04"]
    inner_radius: Positive
    thickness: Positive
    depth: Positive
    half_length: Positive
    internal: bool = True


class SC05(InputModel):
    """Circumferential pipe surface crack under axial tension."""

    case: Literal["SC05"]
    inner_radius: Positive
    thickness: Positive
    depth: Positive
    half_length: Positive
    internal: bool = False


class SC06(InputModel):
    """Annular surface crack in a pipe under uniform axial tension."""

    case: Literal["SC06"]
    inner_radius: Positive
    thickness: Positive
    depth: Positive
    internal: bool = False


class SC07(InputModel):
    """Round-bar surface crack under remote tension."""

    case: Literal["SC07"]
    diameter: Positive
    depth: Positive


class SC08(InputModel):
    """Surface crack in a rolled bolt thread under axial tension."""

    case: Literal["SC08"]
    major_diameter: Positive
    minor_diameter: Positive
    depth: Positive


class SC11(InputModel):
    """Centered plate-hole bore crack under remote tension."""

    case: Literal["SC11"]
    width: Positive
    thickness: Positive
    hole_diameter: Positive
    depth: Positive
    half_length: Positive
    crack_count: Annotated[int, Field(ge=1, le=2)]


CrackGeometry = Annotated[
    TC01
    | TC02
    | TC03
    | TC06
    | TC07
    | TC08
    | SC01
    | SC02
    | SC04
    | SC05
    | SC06
    | SC07
    | SC08
    | SC11,
    Field(discriminator="case"),
]

GEOMETRY_TYPES = {
    "TC01": CenterThroughCrack,
    "TC02": EdgeThroughCrack,
    "TC03": OffsetHoleThroughCrack,
    "TC06": SphereThroughCrack,
    "TC07": AxialCylinderThroughCrack,
    "TC08": CircumferentialCylinderThroughCrack,
    "SC01": SemiEllipticalSurfaceCrack,
    "SC02": PlateSurfaceCrackWithStressProfile,
    "SC04": AxialCylinderSurfaceCrack,
    "SC05": CircumferentialCylinderSurfaceCrack,
    "SC06": AnnularCylinderSurfaceCrack,
    "SC07": RoundBarSurfaceCrack,
    "SC08": RolledBoltThreadSurfaceCrack,
    "SC11": HoleBoreSurfaceCrack,
}


class NasgroParameters(InputModel):
    """Calibrated NASGRO parameters in the MPa and mm unit system."""

    coefficient: Positive
    exponent: Positive
    p: Nonnegative
    q: Nonnegative
    threshold_zero: Nonnegative
    threshold_fanning: Number
    toughness: Positive
    constraint: Annotated[Number, Field(ge=1, le=3)]
    peak_to_flow: Annotated[Number, Field(ge=0, lt=1)]


PositiveSeries = Annotated[list[Positive], Field(min_length=2, max_length=1000)]


class ParisCoefficients(InputModel):
    """Common inputs for the single-slope power laws."""

    slope: Positive
    intercept: Positive
    threshold: Nonnegative = 0.0
    critical: Positive | None = None

    def toughness(self) -> float:
        """Return the supplied fracture limit or an unbounded limit."""
        return self.critical if self.critical is not None else float("inf")


class ParisParameters(ParisCoefficients):
    """Paris law inputs for a single slope and coefficient."""

    law: Literal["paris"]

    def material(self) -> ParisCurve:
        """Build the corresponding Python material curve."""
        return ParisCurve(
            self.slope,
            self.intercept,
            threshold=self.threshold,
            critical=self.toughness(),
        )


class WalkerParameters(ParisCoefficients):
    """Walker law inputs with the ratio taken from each load block."""

    law: Literal["walker"]
    walker_exponent: Annotated[Number, Field(ge=0, le=1)]

    def material(self) -> WalkerCurve:
        """Build the corresponding Python material curve."""
        return WalkerCurve(
            self.slope,
            self.intercept,
            threshold=self.threshold,
            critical=self.toughness(),
            walker_exponent=self.walker_exponent,
        )


class PiecewiseParisParameters(InputModel):
    """Log-linear Paris branches defined by increasing knee points."""

    law: Literal["piecewise_paris"]
    knee_sif: PositiveSeries
    knee_growth_rate: PositiveSeries

    def material(self) -> ParisCurve:
        """Build a Paris curve after validating the knee pairs."""
        if len(self.knee_sif) != len(self.knee_growth_rate) or any(
            high <= low
            for values in (self.knee_sif, self.knee_growth_rate)
            for low, high in zip(values, values[1:])
        ):
            raise ValueError(
                "Supply equal numbers of strictly increasing intensities and rates."
            )
        return ParisCurve.from_knee_points(self.knee_sif, self.knee_growth_rate)


PowerLawParameters = Annotated[
    ParisParameters | WalkerParameters | PiecewiseParisParameters,
    Field(discriminator="law"),
]
GrowthCurveParameters = NasgroParameters | PowerLawParameters


InlineLoads = (
    Annotated[
        list[TensileLoad], Field(min_length=1, max_length=MAX_LOAD_BLOCKS)
    ]
    | SyntheticLoads
)
LoadInput = InlineLoads | CsvFile


class SolverControls(InputModel):
    """Step cap in cycles, length tolerance in mm, and trial controls."""

    max_cycle_step: Positive
    length_tolerance: Positive
    cycle_tolerance: Positive
    max_trials: Annotated[int, Field(gt=0, le=MAX_TRIALS)]


class CrackGrowthSummary(BaseModel):
    """Solver outcome and accepted states in cycles, mm, and MPa sqrt(mm)."""

    termination: str
    final_cycles: FiniteFloat
    final_state: GrowthPoint | None
    dimension_names: tuple[str, ...]
    row_count: int
    preview: list[GrowthPoint]
    export: CsvExport | None = None


def growth_csv_rows(
    history: Sequence[GrowthPoint],
) -> Iterator[tuple[float, ...]]:
    """Flatten accepted crack states for a CSV with ordered tip columns."""
    for point in history:
        yield (
            point.cycles,
            point.block,
            *point.sizes,
            *point.k_min,
            *point.k_max,
        )


def run_ordered_growth(
    geometry: CrackGeometry,
    curve: GrowthCurveParameters,
    loads: LoadInput,
    controls: SolverControls,
) -> GrowthResult:
    """Resolve the load input and run the library's ordered solver."""
    crack = GEOMETRY_TYPES[geometry.case](
        **geometry.model_dump(exclude={"case"})
    )
    if isinstance(loads, CsvFile):
        blocks = [
            LoadBlock(*row)
            for row in read_csv_rows(loads, LOAD_COLUMNS, MAX_LOAD_BLOCKS)
        ]
    else:
        rows = (
            synthetic_loads(loads)
            if isinstance(loads, SyntheticLoads)
            else loads
        )
        blocks = [LoadBlock(**row.model_dump()) for row in rows]
    if not blocks:
        raise ToolError("Supply at least one ordered load block.")
    for index, block in enumerate(blocks):
        if (
            not 0 <= block.minimum <= block.maximum
            or block.maximum <= 0
            or block.cycles <= 0
        ):
            raise ToolError(
                f"Load block {index} requires 0 <= minimum <= maximum, "
                "with positive maximum and cycles."
            )
    try:
        new_material = (
            NasgroCurve(**curve.model_dump())
            if isinstance(curve, NasgroParameters)
            else curve.material()
        )
        return simulate_crack_growth(
            crack,
            new_material,
            blocks,
            **controls.model_dump(),
        )
    except (ValueError, RuntimeError) as error:
        raise ToolError(str(error)) from error


def ordered_crack_growth(
    geometry: CrackGeometry,
    curve: GrowthCurveParameters,
    loads: LoadInput,
    controls: SolverControls,
    export_csv: StrictBool = False,
) -> CrackGrowthSummary:
    """Simulate crack growth using a calibrated material curve.

    Supply applied blocks, a local CSV, or a synthetic load specification.
    Use MPa, mm, and MPa sqrt(mm). Use bore pressure for SC04 and
    the profile scale for SC02. A final state at a toughness or geometry
    limit is the last accepted point on the admissible side.
    """
    result = run_ordered_growth(geometry, curve, loads, controls)
    history = result.history
    summary = CrackGrowthSummary(
        termination=result.termination,
        final_cycles=result.final_cycles,
        final_state=history[-1] if history else None,
        dimension_names=result.dimension_names,
        row_count=len(history),
        preview=[history[index] for index in preview_indices(len(history))],
    )
    if export_csv:
        columns = (
            "cycles",
            "block",
            *(
                f"{label}_{index}"
                for label in (
                    "size_mm",
                    "k_min_mpa_sqrt_mm",
                    "k_max_mpa_sqrt_mm",
                )
                for index in range(1, len(result.dimension_names) + 1)
            ),
        )
        summary.export = write_csv_rows(
            "crack-growth", columns, growth_csv_rows(history), len(history)
        )
    return summary
