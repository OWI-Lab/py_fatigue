# Crack growth

<span id="ordered-crack-growth"></span>
<span id="py_fatigue.crack_growth.simulate_crack_growth"></span>

Use `calc_crack_growth` with a Paris, Walker or NASGRO material curve,
a crack geometry, and a sequence of tensile `LoadBlock` instances. See
[Calculate crack growth](../../user/examples/crack-growth-analysis.md) for a walkthrough.
For the equations, see [How crack growth works](../../user/additional/crack-growth.md).
`get_crack_growth` calls the same solver with the same arguments.

## Geometry cases and public objects { #what-each-new-name-does }

Import the listed geometry classes from `py_fatigue.geometry.plate`,
`py_fatigue.geometry.cylinder`, `py_fatigue.geometry.sphere`, or
`py_fatigue.geometry.threaded`. Import the NASGRO curve from
`py_fatigue.material.crack_growth_curve`. The
[3.1 migration table](../../user/migrate-v3.md#move-geometry-and-material-imports-for-31)
maps each class to its module.

| Name | Inputs and output |
| --- | --- |
| `CenterThroughCrack(half_width, half_length)` | [TC01](../../user/guide/crack-propagation/geometries/tc01.md) symmetric center crack. Its `stress_intensity(stress)` method returns one opening-mode intensity. Both dimensions are half-dimensions. |
| `EdgeThroughCrack(width, length)` | [TC02](../../user/guide/crack-propagation/geometries/tc02.md) single edge crack. Give the full plate width and the distance from the edge to the tip. Its `stress_intensity(stress)` method returns one opening-mode intensity. |
| `OffsetHoleThroughCrack(width, hole_diameter, edge_distance, length)` | [TC03](../../user/guide/crack-propagation/geometries/tc03.md) single radial through crack from an unloaded, offset circular hole under remote tension. See the [tension width correction](../../user/guide/crack-propagation/geometries/tc03.md#tension-width-correction) for the coefficient grid. |
| `SphereThroughCrack(mean_radius, thickness, half_length)` | [TC06](../../user/guide/crack-propagation/geometries/tc06.md) through-wall arc on a great circle. The half-length follows the mid-wall arc. |
| `AxialCylinderThroughCrack(mean_radius, thickness, half_length)` | [TC07](../../user/guide/crack-propagation/geometries/tc07.md) longitudinal through-wall crack. Use hoop membrane stress to open the crack. |
| `CircumferentialCylinderThroughCrack(mean_radius, thickness, half_length, length, poisson)` | [TC08](../../user/guide/crack-propagation/geometries/tc08.md) through-wall arc in a thin cylinder. The half-length follows the mid-wall arc and `length` is the full axial cylinder length. Use axial membrane stress. |
| `SemiEllipticalSurfaceCrack(half_width, thickness, depth, half_length)` | [SC01](../../user/guide/crack-propagation/geometries/sc01.md) surface crack. Its `stress_intensity(stress)` method returns a pair ordered as deepest point, free surface. |
| `PlateSurfaceCrackWithStressProfile(half_width, thickness, depth, half_length, profile)` | [SC02](../../user/guide/crack-propagation/geometries/sc02.md) Semi-elliptical plate crack with a proportional cubic stress profile through the thickness. Two-tip weight function. |
| `AxialCylinderSurfaceCrack(inner_radius, thickness, depth, half_length, internal=True)` | [SC04](../../user/guide/crack-propagation/geometries/sc04.md) Axial surface crack on either pipe wall under internal pressure. Two-tip weight function with the Lamé hoop stress. |
| `CircumferentialCylinderSurfaceCrack(inner_radius, thickness, depth, half_length, internal=False)` | [SC05](../../user/guide/crack-propagation/geometries/sc05.md) internal or external pipe crack under axial tension. `half_length` follows the cracked wall. Intensities are ordered as deepest point, free surface. |
| `AnnularCylinderSurfaceCrack(inner_radius, thickness, depth, internal=False)` | [SC06](../../user/guide/crack-propagation/geometries/sc06.md) Full circumferential inner- or outer-wall crack of constant depth. One intensity under uniform axial tension. |
| `RoundBarSurfaceCrack(diameter, depth)` | [SC07](../../user/guide/crack-propagation/geometries/sc07.md) circular surface crack in a solid bar. Its `stress_intensity(stress)` method returns one deepest-point intensity for remote tension. |
| `RolledBoltThreadSurfaceCrack(major_diameter, minor_diameter, depth)` | [SC08](../../user/guide/crack-propagation/geometries/sc08.md) thumbnail in a rolled thread. The single intensity is at the deepest point. |
| `HoleBoreSurfaceCrack(width, thickness, hole_diameter, depth, half_length, crack_count)` | [SC11](../../user/guide/crack-propagation/geometries/sc11.md) one or two symmetric cracks at a plate hole. Give the full plate dimensions. Intensities are ordered as radial tip, bore tip. |
| `NasgroCurve` | Stores calibrated material inputs. `get_growth_rate(length, k_min, k_max)` evaluates one growth rate in mm/cycle at a crack-front point. This is a material calculation without integration. |
| `LoadBlock(minimum, maximum, cycles)` | Represents repeated loading between two stress extrema. A sequence of blocks preserves the applied order. |
| `calc_crack_growth(geometry, curve, loads, ...)` | Advances the crack under the load history using `NasgroCurve`, `ParisCurve`, `WalkerCurve`, or a piecewise Paris curve built with `ParisCurve.from_knee_points()`. |
| `GrowthResult` and `GrowthPoint` | The result contains accepted points and a termination reason. A point records cycles, crack dimensions, per-tip intensities, and the zero-based block index. |

[Open the plate intensity example](../../notebooks/plate-stress-intensity.html) or
[open the NASGRO rate example](../../notebooks/nasgro-growth-rate.html) to see these
operations on their own.

## Plate solutions and loads

The geometry defines the opening load. Use bore pressure for SC04
and the scale of the stress profile for SC02. TC01 uses the finite-width
secant solution, TC02 uses Tada's single-edge tension equation for lengths
through 0.8 of the plate width, and SC01 uses the Newman–Raju finite-width
surface-crack tension solution. TC02 was checked against a published
uniform-tension strip benchmark. [Tada equation and loading conventions](https://ntrs.nasa.gov/citations/20240000858)
· [NASA strip benchmark, Table 3](https://ntrs.nasa.gov/citations/19860020138)
· [Newman–Raju surface crack](https://ntrs.nasa.gov/citations/19800005257)

## Through cracks in thin shells

TC06 and TC07 use the FLAGRO 2.0 expressions reproduced in NASA CR-4706,
with `half_length / sqrt(mean_radius * thickness)` limited to 3 and 10,
respectively. The inputs to `stress_intensity()` and `LoadBlock` are
opening membrane stresses in MPa. If starting from pressure `p`, use
`p * mean_radius / (2 * thickness)` for TC06 and
`p * mean_radius / thickness` for TC07. [NASA CR-4706, TC06](https://ntrs.nasa.gov/api/citations/19960016651/downloads/19960016651.pdf#page=150)
· [NASA CR-4706, TC07](https://ntrs.nasa.gov/api/citations/19960016651/downloads/19960016651.pdf#page=141)

TC08 uses the Forman–Sanders solution for axial membrane tension. The
supported domain requires a total arc angle below 270°, an axial length
of at least `2 * mean_radius * sqrt(mean_radius / thickness)`, and a
mean radius at least ten times the wall thickness. The last restriction
keeps the implementation in the thin-shell range used for comparison.
The bending component and net-section stress for the shell models
remain outside this implementation. [NASFLA geometry, Fig. 2.2.6](https://www.swri.org/sites/default/files/industries/k-solutions-nasgro-manual.pdf#page=10)
· [Rege, Table 8.2](https://ebooks.uis.no/index.php/USPS/catalog/view/31/29/126)

## Surface cracks in pipes, bars, threads and plate holes

**SC05** takes gross-section axial stress in MPa and measures the arc
half-length `c` along the cracked wall. Both branches use the same grid
and interpolate linearly along each axis. The equations use different
normalizations for the two walls. See the
[internal tension coefficients](../../user/guide/crack-propagation/geometries/sc05.md#internal-tension-coefficient-table)
and [external tension coefficients](../../user/guide/crack-propagation/geometries/sc05.md#external-tension-coefficient-table).

**SC06** takes uniform gross-section axial stress in MPa and advances a
constant-depth crack around the whole inner or outer circumference.
See the [annular crack equations and tables](../../user/guide/crack-propagation/geometries/sc06.md#tension-coefficient-tables).

**SC07** uses the Forman–Shivakumar round-bar tension factor for
`0 < depth < diameter / 2`. The solver advances the deepest point and
the plot constructs the circular front from depth. This case supports
remote tension. [Handbook, Table 11.3.13](https://www.afgrow.net/applications/DTDHandbook/Sections/page11_3.aspx)
· [NASFLA Fig. 2.2.52](https://www.swri.org/sites/default/files/industries/k-solutions-nasgro-manual.pdf#page=41)

**SC08** covers a thumbnail at first contact in a rolled aerospace bolt
thread. Use `S₀ = 4F/(πd²)` in MPa, where `F` is the applied axial
force in N and `d` is the minor diameter in mm. Supply the actual tensile
extrema, including any known preload. The deepest tip uses
`K = S₀ F₀ √(πa)`, with the `a/c = 1` column of Table 2 interpolated
linearly over `0 < a/d ≤ 0.5`. Fig. 2 identifies `d` as the reference
diameter for this branch. The thread cross section is a schematic that
preserves the radial depth and surface arc length.
[Mettu et al., NLR-TP-99313, §5, Table 2 and Fig. 2](https://reports.nlr.nl/server/api/core/bitstreams/e8e307d8-250e-4aa5-a89b-baa9ba94e62d/content#page=9)

**SC11** uses Newman and Raju's finite-width tension equations for a
centered hole and either one crack or two identical cracks, both at the
plate mid-plane. Supply gross-section remote tensile stress in MPa.
The public `depth` is the radial distance into the ligament and
`half_length` is the half-length along the bore. The source calls these
`c` and `a`, respectively. The fit requires
`0.2 ≤ half_length/depth ≤ 2`, `half_length < thickness/2`,
`0.5 ≤ hole_diameter/thickness ≤ 2` and
`(hole_diameter + 2·depth)/width < 0.5`.
[NASA TM-85793, Eqs. 53–64 and Table 1](https://ntrs.nasa.gov/api/citations/19840015857/downloads/19840015857.pdf#page=18)

Each geometry accepts the opening load defined on its case page.
Machined SC08 threads, SC11 pin bearing, and independent bending loads
need separate geometry or load models. Growth stops at the supported
domain boundary and returns the last accepted profile.

### Net-section stress

For TC01, TC02 and SC01, `geometry.net_section_stress(stress)` returns
the peak net-section stress $S_n$ in MPa from the applied, nonnegative
gross-section membrane stress. The axial contribution is $P/A_{\rm net}$,
where $P$ is the tensile force and $A_{\rm net}$ is the uncracked area.
TC02 and SC01 also have a bending contribution $My/I$. The moment $M$
comes from the offset between the load axis and the remaining section
centroid. The case determines the evaluation distance $y$ and the
second moment of area $I$. See the complete equations for
[TC01](../../user/guide/crack-propagation/geometries/tc01.md#net-section-stress),
[TC02](../../user/guide/crack-propagation/geometries/tc02.md#net-section-stress)
and [SC01](../../user/guide/crack-propagation/geometries/sc01.md#net-section-stress).

NASGRO 3 Appendix B compares $S_n$ with the material yield strength
$S_y$ and the flow stress $S_{\rm flow}=(S_y+S_u)/2$, where $S_u$ is
the ultimate tensile strength. It warns when $S_n$ exceeds $S_y$ and
stops life calculations when $S_n$ exceeds $S_{\rm flow}$. To apply
these checks in Py-Fatigue, compare the diagnostic with the material
strengths in your analysis. The propagation solver uses the applied
gross-section stress in its stress-intensity and toughness checks.

## Schematic export

A geometry's `plot()` returns a Matplotlib figure and axes. Save the figure
as SVG for vector artwork. Pass the simulation result as `result=` if you
want to overlay the last accepted crack.

```python
from py_fatigue.geometry.plate import SemiEllipticalSurfaceCrack

crack = SemiEllipticalSurfaceCrack(half_width=50, thickness=15, depth=4, half_length=8)
fig, _ = crack.plot()
fig.savefig("surface-crack.svg", bbox_inches="tight")
```

### NASFLA geometry schematics

[Browse all supported geometries and schematics in the Handbook](../../user/guide/crack-propagation/geometries/index.md#nasfla-geometry-schematics).

## Material inputs

`coefficient` and `exponent` set the scale and power of the NASGRO equation.
The coefficient depends on the units and the exponent. `threshold_zero`
is the long-crack threshold at stress ratio zero. `threshold_fanning`
controls how the threshold changes with stress ratio. `p` controls the
threshold term, which is disabled at `p = 0`. `toughness` is the critical
maximum stress intensity. `q` controls the near-toughness term. The solver's
toughness stop still applies at `q = 0`. `constraint` and `peak_to_flow`
parameterize the crack-opening law. Both stay fixed for the current run.

The pointwise rate method requires a positive crack length and
`0 ≤ k_min < k_max < toughness`. The propagation solver handles a
zero-range block and checks toughness before evaluating the rate.

## Solver controls and result

The current solver requires four controls. `max_cycle_step` caps a single
integration step in cycles. `length_tolerance` controls the absolute
difference in mm between one full step and two half steps.
`cycle_tolerance` controls the terminal bracket width in cycles.
`max_trials` is an implementation limit that counts accepted and rejected
trials. Exhausting it raises an error. Its design is under review.

`termination` identifies spectrum exhaustion, a toughness stop, or a geometry
limit. `final_cycles` reports the last accepted cycle count, or zero if no state
was accepted. At a stop inside a step, it reports the admissible side of the
bracket. Treat the output accordingly when comparing against a reference life.

Use `calc_crack_growth` for an ordered sequence of tensile membrane load
blocks. Each block carries a minimum stress, a maximum stress, and a fractional
cycle count. Preserve the order in which the blocks occur. A binned cycle count
does not establish that order.

The plate geometries use crack dimensions and plate dimensions in mm. Use MPa
for applied stresses and MPa √mm for stress intensity. A center crack takes
crack and plate half-widths. A surface crack takes depth and half-length and
returns intensities at the deepest point and the free surface in that order.

The implemented center-crack range is $0 < a/b \le 0.8$, and the surface fit
uses $0 < a/c \le 1.2$, $0 < a/t \le 0.8$, and $0 < c/b < 0.5$.
For surface cracks deeper than their half-length, SC01 uses the companion
Newman–Raju fit in NASA TM-83200.
The solution uses linear-elastic stress intensity in uniform membrane tension.
The solver stops at a toughness or geometry limit. Its final point is the
last accepted state on the admissible side of the terminal cycle bracket.

`NasgroCurve` uses the NASGRO 3.0 growth and threshold equations with a fixed,
user-supplied toughness and the Newman opening law at nonnegative stress ratios.
For SC01 growth at the free surface, the solver scales $\Delta K$ by
$\beta_R=0.9+0.2R^2-0.1R^4$. Intensity plots, history and the toughness
check use the applied intensities. [SwRI release notes, pp. 5–6](https://member-nasgro.swri.org/system/tdf/nasgro_v8.0_release_notes.pdf?file=1&force=0&id=29658&type=node)

Supply calibrated material inputs in the stated unit system. Bending,
retardation, geometry transitions, and the NASGRO material database are outside
this implementation.

The TC01 regression reproduces the published 7075-T6 constant-amplitude life
within 0.3% using the rounded inputs in Figures 5 and 8. The SC01 regression
checks the crack shape at several depths against the published 2219-T87
tension prediction. It also reproduces the NASA/FLAGRO specimen 5576
pre-breakthrough depth history within 0.01 in at four cycle counts through
40,000 cycles. That comparison uses the reported Walker law at fixed stress
ratio. Exact version-specific NASFLA agreement requires a matching input deck
and output history.

- [Center crack finite-width solution](https://ntrs.nasa.gov/citations/19750019342)
- [TC01 life reference](https://hrcak.srce.hr/file/111988)
- [Newman–Raju surface crack fit and growth shape, Figure 12](https://ntrs.nasa.gov/citations/19800005257)
- [Deep surface crack fit, equations 16–25](https://ntrs.nasa.gov/citations/19810023035)
- [SC01 depth history, NASA TM-100383, pp. 15–17](https://ntrs.nasa.gov/citations/19900016044)
- [NASGRO 3.0 rate and threshold equations](https://ntrs.nasa.gov/citations/19990028759)
- [Newman opening law](https://ntrs.nasa.gov/citations/19840050000)

## Scope of validation

The numerical suite checks the source equations, tables and interpolation
domains separately from published engineering comparisons. TC01 has a
published life comparison, and SC01 has predicted shape and pre-breakthrough
depth histories. For SC07, an independent integration of the published FNK rate law
reproduces the rounded FLAGRO-to-measured life ratios for three tensile
specimens in Table 12. The reported ratios range from 0.89 to 1.39.
This comparison uses the historical material law and does not validate
the current NASGRO equation against those specimens. The other
cases have the stress-intensity evidence cited above. Version-specific
NASGRO parity requires matched inputs and outputs from an identified
program build and remains unverified.
[NASA TM-102165, Table 12](https://ntrs.nasa.gov/api/citations/19910009960/downloads/19910009960.pdf#page=29)

::: py_fatigue.crack_growth

::: py_fatigue.geometry.plate

::: py_fatigue.geometry.sphere

::: py_fatigue.geometry.threaded

See [Cylinders](../geometry/cylinder.md) for the cylindrical geometry API.
