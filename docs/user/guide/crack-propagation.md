# Crack propagation

Use MPa for stress, mm for crack dimensions, MPa √mm for stress intensity
and mm/cycle for growth rates in the examples. Fit material coefficients
in the same units. Choose a geometry and reference stress before applying
the growth law at each crack-front point.

## Paris law and its extensions

Classical Paris growth follows $da/dN=C(\Delta K)^m$, with
$\Delta K=K_\max-K_\min$. The coefficient $C$ depends on the units and on
the exponent $m$. Use the fit over its calibrated Paris regime. Py-Fatigue
also accepts threshold and critical ranges. Its rate is zero below the
threshold and infinite above the critical range.

`WalkerCurve` multiplies each Paris coefficient by
$(1-R)^{-m(1-\gamma)}$, where $R$ is the reference load ratio supplied to
the curve and $\gamma$ is the fitted Walker exponent. Its range limits
are also scaled by $(1-R)^{1-\gamma}$. At $R=0$ the correction is unity.
A piecewise Paris curve interpolates consecutive rates in log–log space.
For adjoining knee points $(K_i,g_i)$ and $(K_{i+1},g_{i+1})$, a segment
has $m_i=\log(g_{i+1}/g_i)/\log(K_{i+1}/K_i)$ and
$C_i=g_i/K_i^{m_i}$. Its first and last knees set the threshold and
critical ranges for the piecewise curve.

```python
from py_fatigue.material.crack_growth_curve import ParisCurve, WalkerCurve

paris = ParisCurve(3.0, 1e-10, threshold=20, critical=500)
walker = WalkerCurve(3.0, 1e-10, load_ratio=0.2, walker_exponent=0.5)
piecewise = ParisCurve.from_knee_points([20, 50, 100], [1e-8, 1e-6, 3e-5])
fig, ax = paris.plot()
walker.plot(ax=ax)
piecewise.plot(ax=ax)
print(piecewise.get_growth_rate([30.0, 75.0]))
```

[Open lesson 30](../../30-legacy_paris_growth.html) for the rate plots and
geometry comparisons. [Crack growth curve API](../../api/material/crack_growth_curve.md)
· [Paris and Erdogan](https://doi.org/10.1115/1.3656900)
· [Walker, ASTM STP 462](https://doi.org/10.1520/STP32032S).

## NASGRO law

`NasgroCurve` combines crack closure, the growth threshold and acceleration
near toughness. For $0\le K_\min<K_\max<K_c$, let
$R=K_\min/K_\max$, $f=K_\mathrm{op}/K_\max$ and
$\Delta K_\mathrm{eff}=(1-f)K_\max$. Then

$$
\frac{da}{dN}
= C\Delta K_\mathrm{eff}^{n}
\frac{(1-\Delta K_\mathrm{th}/\Delta K)^p}
     {(1-K_\max/K_c)^q}.
$$

- `coefficient` and `exponent` set the rate scale and slope.
- `p` shapes the low-rate region. With $p>0$, the rate is zero at or
  below threshold. With $p=0$, the threshold term is unity.
- `toughness` sets $K_c$. The exponent `q` controls the high-rate region.
  An ordered run still checks toughness at $q=0$.
- `threshold_zero` sets the long-crack threshold at $R=0$.
  `threshold_fanning` controls the dependence on load ratio. The
  finite-length term lowers the threshold for short cracks.
- `constraint` and `peak_to_flow` control the opening fraction.
  The constraint factor ranges from one to three. The fitted peak-to-flow
  stress ratio is supplied once for the material law and held fixed.

Newman's opening model represents the part of the loading cycle for
which the crack is open. For supported ratios, the implementation uses
$f=\max(R,A_0+A_1R+A_2R^2+A_3R^3)$. The clamp keeps the effective
range within the applied range. For constraint $\alpha$ and fitted
peak-to-flow ratio $s$,

$$
\begin{aligned}
A_0 &= (0.825-0.34\alpha+0.05\alpha^2)
       \cos(\pi s/2)^{1/\alpha}, &
A_1 &= (0.415-0.071\alpha)s,\\
A_3 &= 2A_0+A_1-1, &
A_2 &= 1-A_0-A_1-A_3.
\end{aligned}
$$

The finite-length threshold is $\Delta K_0\sqrt{a/(a+a_0)}$ times
$[(1-A_0)(1-R)/(1-f)]^{1+C_\mathrm{th} R}$, with
$a_0=0.0381\,\mathrm{mm}$. The long-crack limit replaces the square-root
factor by one. Use `get_growth_rate(a, k_min, k_max)` with a crack
dimension in mm. To invert it, use `get_sif(rate, length=a, stress_ratio=R)`,
which returns $\Delta K$. Omit the inversion length for the long-crack
limit. A zero rate maps to zero intensity range in the inverse, since
the zero-growth region has no unique inverse. A positive rate outside
the attainable range below toughness raises an error.
The default rate plot uses log–log axes and shows $K_\max$ on the
horizontal axis. Paris and Walker instead plot against $\Delta K$.
Choose `scale="semilogx"` to include zero-growth points.
[NASGRO 3.0 overview](https://ntrs.nasa.gov/citations/19990028759)
· [Newman's crack-opening equation](https://ntrs.nasa.gov/citations/19840050000)
· [Ordered growth theory](../additional/03-understand-ordered-crack-growth.md#nasgro-growth-law).

[Open lesson 32](../../32-nasgro_growth_rate.html) for executable
threshold, toughness and ratio plots.

## Crack geometries

An opening stress produces $K=\sigma\sqrt{\pi a}\,Y$, where $a$
is the relevant crack dimension and $Y$ is dimensionless. Some solutions
tabulate $Y$ with an additional shape normalization. For proportional
loading, use the same geometry at the two stress extrema.
The constructors and admissible parameter definitions are in the
[ordered geometry reference](../../api/damage/ordered_crack_growth.md#what-each-new-name-does).
The table summarizes the implemented loading branches and evidence.
Here $b$ is plate half-width, $W$ full width, $t$ thickness, $c$ the
appropriate half-length and $r$ the cylinder radius as defined by each
case.

| Case and constructor | Formulation, load, validity and evidence |
| --- | --- |
| TC01 `CenterThroughCrack` | Centered plate through crack, using half-length $a$ and half-width $b$. Remote tension with $Y=\sqrt{\sec(\pi a/(2b))}$ and $0<a/b\le0.8$. Published life comparison. |
| TC02 `EdgeThroughCrack` | Edge-to-tip length $a$, full width $W$. Tada's finite-width uniform-tension factor through $a/W=0.8$, checked against NASA elastic strip factors. |
| TC06 `SphereThroughCrack` | Mid-wall meridional arc half-length $a$, mid-wall radius $r$, wall $t<2r$. Opening membrane stress and $Y=(1+3\lambda^{1.9})^{0.4}$, $\lambda=a/\sqrt{rt}\le3$, $a/r<\pi$. Verified against the printed FLAGRO equation. |
| TC07 `AxialCylinderThroughCrack` | Axial half-length $a$, mid-wall radius $r$ and wall $t<2r$. Hoop membrane stress and $Y=\sqrt{1+0.52\lambda+(1.29-0.074\lambda)\lambda^2}$ for $\lambda\le10$. Verified against the printed FLAGRO equation. |
| TC08 `CircumferentialCylinderThroughCrack` | Mid-wall arc, radius, wall, axial length and Poisson ratio. Forman–Sanders axial membrane-tension correction with $2c/r<270^\circ$, $r/t\ge10$ and length $\ge2r\sqrt{r/t}$, with $-1<\nu<0.5$. Compared with shell finite-element factors. |
| SC01 `SemiEllipticalSurfaceCrack` | Plate depth $a$, surface half-length $c$, half-width $b$ and thickness $t$. Newman–Raju tension, with $a/c\le1.2$, $a/t\le0.8$, $c/b<0.5$ and two front points. Published pre-breakthrough shape and depth comparisons. |
| SC05 `CircumferentialCylinderSurfaceCrack` | External pipe crack with radial depth $a$, outer arc half-length $c$, inner radius $r$ and wall $t$. Axial tension and trilinear interpolation of the Raju–Newman factors at deepest and surface tips. $1\le r/t\le10$, $0.2\le a/t\le0.8$, $0.6\le a/c\le1$. Verified at table points and at an interpolated midpoint. |
| SC07 `RoundBarSurfaceCrack` | Circular front meeting the surface orthogonally in a bar of diameter $D$. Forman–Shivakumar remote tension, deepest tip, $0<a<D/2$. Published K comparison and three historical FNK life comparisons. |
| SC08 `RolledBoltThreadSurfaceCrack` | Rolled thread with major and minor diameters. A thumbnail with $a/c=1$, $0<a/d\le0.5$. Interpolate the tension factor and use nominal stress on the minor diameter $d$. Verified against the published table. |
| SC11 `HoleBoreSurfaceCrack` | Centered plate hole with full width and thickness, hole diameter $d$, radial depth $a$, bore half-length $c$, and one or two symmetric cracks. Newman–Raju bore factors for gross-section remote tension. $0.2\le c/a\le2$, $c<t/2$, $0.5\le d/t\le2$, $(d+2a)/W<0.5$. Published factor comparisons. |

The [geometry reference](../../api/damage/ordered_crack_growth.md)
links the exact source equations, benchmark scopes and NASFLA manual
schematics. SC01's growth calculation applies a separate free-surface
range correction. Version-specific NASGRO parity remains open. Bending,
bearing, unsupported pressure branches and automatic crack
breakthrough require separate solutions. Use pressure-to-membrane
conversion only as specified for TC06 and TC07.

### Reading the geometry factors

For TC02, set $x=a/W$ and $\theta=\pi x/2$. The implemented factor is
$Y=\sqrt{\tan\theta/\theta}\,(0.752+2.02x+0.37(1-\sin\theta)^3)/\cos\theta$.
SC07 uses $\theta=\pi a/(2D)$ and
$Y=(1.84/\pi)\sqrt{\tan\theta/\theta}\,
(0.752+1.286\theta+0.37(1-\sin\theta)^3)/\cos\theta$.

The Newman–Raju forms use $K=\sigma\sqrt{\pi a/Q}\,F$.
$Q$ normalizes the front shape. In SC01, $F$ includes the
finite-width and depth-dependent factors and differs at the deepest
and surface points. SC05 interpolates $F$ at both tips. SC11 applies
the bore and finite-width correction and accounts for whether one
or two cracks are present. Its source uses the bore half-length
inside the square-root normalization. SC08 instead uses $K=\sigma\sqrt{\pi a}\,F_0$
with $F_0$ interpolated in depth over the minor diameter. TC08 uses the
Forman–Sanders axial shell factor, which depends on angle, wall ratio
and Poisson ratio. Follow the case-specific derivations and benchmark
links in the [geometry reference](../../api/damage/ordered_crack_growth.md).

### Simplified geometry classes

| Class | Geometry, factor and scope |
| --- | --- |
| `InfiniteSurface` | Initial depth on an ideal infinite surface. $Y=1$ in the simplified range-based solver. |
| `HollowCylinder` | Initial depth, outer diameter, wall, height, crack aspect ratio and side. The legacy growth solver uses `f_hol_cyl_01` for the external flaw under a supplied bending stress range. It uses $Y=-I_0x/(r_o I_\mathrm{net})$ with intact inertia $I_0$, net inertia $I_\mathrm{net}$ and the legacy ligament sampling location $x$. Growth stops at the wall thickness. The internal plot represents a configuration outside the legacy propagation kernel. |
| `TabulatedGeometryFactor` | Initial depth plus positive, increasing depths and positive dimensionless factors. Linear interpolation of $Y(a)$ inside the user table. The source of that table defines the applicable load case. Growth stops at the last depth. |
| `Cylinder` | Solid-cylinder schematic with initial depth, diameter and height. Use the dedicated SC07 class for a supported solid-bar propagation model. |

[Legacy geometry API](../../api/damage/crack_growth.md)
· [Cylinder API](../../api/geometry/cylinder.md).

### Geometry SVGs and worked constructors

The visual gallery in lesson 31 calls `.plot()` for each concrete
geometry and outputs its SVG. The notebook lists example dimensions
and demonstrates K evaluation at one stress for every ordered geometry.
The [manual-matched schematics](../../api/damage/ordered_crack_growth.md#nasfla-geometry-schematics)
show the corresponding NASFLA dimension conventions.
The underlying reference is the August 2022 catalog, Figures 2.2.4,
2.2.6 and 2.2.49–2.2.56. [SwRI NASFLA geometry catalog](https://www.swri.org/sites/default/files/industries/k-solutions-nasgro-manual.pdf).

```python
from io import BytesIO
from py_fatigue.geometry.cylinder import RoundBarSurfaceCrack

crack = RoundBarSurfaceCrack(diameter=20.0, depth=2.0)
print(crack.stress_intensity(45.0))
fig, ax = crack.plot()
svg = BytesIO()
fig.savefig(svg, format="svg", bbox_inches="tight")
```

<iframe class="docs-notebook" src="../../31-plate_stress_intensity.html" title="Stress intensity and SVG schematics by geometry" loading="lazy"></iframe>

## Crack propagation analysis

### Simplified growth from a cycle spectrum

Use a Paris or Walker law with a supported legacy geometry. The cycle
spectrum supplies stress ranges and counts. Treat any life estimate as
conditional on the applied spectrum and solver assumptions.

```python
from py_fatigue import CycleCount
from py_fatigue.damage import get_crack_growth
from py_fatigue.geometry import InfiniteSurface
from py_fatigue.material.crack_growth_curve import ParisCurve

spectrum = CycleCount.from_timeseries([0, 75, -15, 50, 0])
crack = InfiniteSurface(initial_depth=1.0)
result = get_crack_growth(spectrum, ParisCurve(3, 1e-10), crack)
print(result.final_cycles, result.failure)
fig, ax = result.plot()
```

This short history processes two cycles and reports spectrum exhaustion.
[Open lesson 30](../../30-legacy_paris_growth.html) for an infinite
surface and an external cylinder. The [pipe tutorial](../../tutorials/20-pipe_paris_growth.html)
demonstrates a repeated spectrum and life to a configured stop.

### Ordered tensile growth

Supply the loading history as ordered blocks with minimum and maximum
tensile stress and a cycle count. At accepted states the solver records
the crack dimensions and each tip's intensity. `spectrum_exhausted`
means the supplied history ended. At a toughness or geometry stop,
the history gives the last accepted point. To estimate additional life,
extend the schedule with a justified future load sequence.

```python
from py_fatigue.crack_growth import LoadBlock, simulate_crack_growth
from py_fatigue.geometry.plate import CenterThroughCrack
from py_fatigue.material.crack_growth_curve import NasgroCurve

crack = CenterThroughCrack(half_width=50, half_length=5)
curve = NasgroCurve(
    coefficient=1e-10, exponent=2, p=0.5, q=1, threshold_zero=25,
    threshold_fanning=0, toughness=500, constraint=2, peak_to_flow=0.3,
)
loads = [LoadBlock(0, 40, 8.5), LoadBlock(10, 50, 10)]
controls = dict(
    max_cycle_step=1.0, length_tolerance=1e-6,
    cycle_tolerance=1e-4, max_trials=4000,
)
result = simulate_crack_growth(crack, curve, loads, **controls)
print(result.termination, result.final_cycles, result.history[-1].sizes)

forecast = simulate_crack_growth(
    crack, curve, [*loads, LoadBlock(10, 120, 2000)], **controls
)
print(forecast.termination, forecast.final_cycles - result.final_cycles)
fig, ax = crack.plot(result=forecast)
```

The two observed blocks complete 18.5 cycles at a half-length of about
5.000037 mm. The illustrative continuation cycles between 10 and 120 MPa.
The calculation ends at the toughness limit with about 944.73 cycles
remaining after subtracting the 18.5 cycles already applied. The
estimate is conditional on that continuation.

[Ordered plate example](../../33-ordered_crack_growth.html) ·
[History to failure](../../34-synthetic_signal_to_failure.html) ·
[Through-crack cases](../../35-through_crack_growth.html) ·
[Surface-crack cases](../../36-surface_crack_growth.html).
