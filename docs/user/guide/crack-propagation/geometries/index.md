# Crack geometries

Choose a [crack geometry and front](../../../additional/glossary.md#crack-geometry-and-front).

An opening stress produces $K=\sigma\sqrt{\pi a}\,Y$, where $a$
is the relevant crack dimension and $Y$ is dimensionless. Some solutions
tabulate $Y$ with an additional shape normalization. For proportional
loading, use the same geometry at the two stress extrema.
The constructors and admissible parameter definitions are in the
[ordered geometry reference](../../../../api/damage/ordered_crack_growth.md#what-each-new-name-does).
The table summarizes the implemented loading branches and evidence.
Here $b$ is plate half-width, $W$ full width, $t$ thickness, $c$ the
appropriate half-length and $r$ the cylinder radius as defined by each
case.

| Case and constructor | Formulation, load, validity and evidence |
| --- | --- |
| <span id="tc01"></span>TC01 `CenterThroughCrack` | Centered plate through crack, using half-length $a$ and half-width $b$. Remote tension with $Y=\sqrt{\sec(\pi a/(2b))}$ and $0<a/b\le0.8$. Published life comparison. |
| <span id="tc02"></span>TC02 `EdgeThroughCrack` | Edge-to-tip length $a$, full width $W$. Tada's finite-width uniform-tension factor through $a/W=0.8$, checked against NASA elastic strip factors. |
| <span id="tc06"></span>TC06 `SphereThroughCrack` | Mid-wall meridional arc half-length $a$, mid-wall radius $r$, wall $t<2r$. Opening membrane stress and $Y=(1+3\lambda^{1.9})^{0.4}$, $\lambda=a/\sqrt{rt}\le3$, $a/r<\pi$. Verified against the printed FLAGRO equation. |
| <span id="tc07"></span>TC07 `AxialCylinderThroughCrack` | Axial half-length $a$, mid-wall radius $r$ and wall $t<2r$. Hoop membrane stress and $Y=\sqrt{1+0.52\lambda+(1.29-0.074\lambda)\lambda^2}$ for $\lambda\le10$. Verified against the printed FLAGRO equation. |
| <span id="tc08"></span>TC08 `CircumferentialCylinderThroughCrack` | Mid-wall arc, radius, wall, axial length and Poisson ratio. Forman–Sanders axial membrane-tension correction with $2c/r<270^\circ$, $r/t\ge10$ and length $\ge2r\sqrt{r/t}$, with $-1<\nu<0.5$. Compared with shell finite-element factors. |
| <span id="sc01"></span>SC01 `SemiEllipticalSurfaceCrack` | Plate depth $a$, surface half-length $c$, half-width $b$ and thickness $t$. Newman–Raju tension, with $a/c\le1.2$, $a/t\le0.8$, $c/b<0.5$ and two front points. Published pre-breakthrough shape and depth comparisons. |
| <span id="sc05"></span>SC05 `CircumferentialCylinderSurfaceCrack` | External pipe crack with radial depth $a$, outer arc half-length $c$, inner radius $r$ and wall $t$. Axial tension and trilinear interpolation of the Raju–Newman factors at deepest and surface tips. $1\le r/t\le10$, $0.2\le a/t\le0.8$, $0.6\le a/c\le1$. Verified at table points and at an interpolated midpoint. |
| <span id="sc07"></span>SC07 `RoundBarSurfaceCrack` | Circular front meeting the surface orthogonally in a bar of diameter $D$. Forman–Shivakumar remote tension, deepest tip, $0<a<D/2$. Published K comparison and three historical FNK life comparisons. |
| <span id="sc08"></span>SC08 `RolledBoltThreadSurfaceCrack` | Rolled thread with major and minor diameters. A thumbnail with $a/c=1$, $0<a/d\le0.5$. Interpolate the tension factor and use nominal stress on the minor diameter $d$. Verified against the published table. |
| <span id="sc11"></span>SC11 `HoleBoreSurfaceCrack` | Centered plate hole with full width and thickness, hole diameter $d$, radial depth $a$, bore half-length $c$, and one or two symmetric cracks. Newman–Raju bore factors for gross-section remote tension. $0.2\le c/a\le2$, $c<t/2$, $0.5\le d/t\le2$, $(d+2a)/W<0.5$. Published factor comparisons. |

The [geometry reference](../../../../api/damage/ordered_crack_growth.md)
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
links in the [geometry reference](../../../../api/damage/ordered_crack_growth.md).

## NASFLA geometry schematics

These axis-free SVGs redraw the specimen views, crack outlines,
dimension arrows and loading diagrams from the August 2022 NASFLA
catalog. The figures use closed, filled arrowheads and IBM Plex Mono labels.
Use the load and geometry limits
above when running an analysis.
[SwRI NASFLA geometry catalog](https://www.swri.org/sites/default/files/industries/k-solutions-nasgro-manual.pdf)

<div class="grid cards handbook-schematics" markdown>

- **TC01 · Center through crack**

    ![Center-cracked plate with width and full crack length](../../../../_static/_img/geometry/tc01-plate-center.svg)

- **TC02 · Edge through crack**

    ![Edge-cracked plate with width and crack length](../../../../_static/_img/geometry/tc02-plate-edge.svg)

- **TC06 · Sphere**

    ![Hollow sphere and shell section with a meridional crack arc](../../../../_static/_img/geometry/tc06-sphere.svg)

- **TC07 · Axial cylinder**

    ![Axial through crack and cross-section of a pressurized cylinder](../../../../_static/_img/geometry/tc07-cylinder-axial.svg)

- **TC08 · Circumferential cylinder**

    ![Cylinder and cross-section with the circumferential crack angle](../../../../_static/_img/geometry/tc08-cylinder-circumferential.svg)

- **SC01 · Plate surface crack**

    ![Plate with a semi-elliptical crack and depth, width, and thickness dimensions](../../../../_static/_img/geometry/sc01-plate.svg)

- **SC05 · External pipe surface crack**

    ![Pipe and annular section with an external circumferential surface crack](../../../../_static/_img/geometry/sc05-cylinder-external.svg)

- **SC07 · Round bar**

    ![Round bar and transverse section with an orthogonal circular crack front](../../../../_static/_img/geometry/sc07-round-bar.svg)

- **SC08 · Rolled thread**

    ![Rolled-thread joint and cracked bolt section with major and minor diameters](../../../../_static/_img/geometry/sc08-rolled-thread.svg)

- **SC11 · Plate hole**

    ![Plate-hole sections with one and two surface cracks](../../../../_static/_img/geometry/sc11-plate-hole.svg)

</div>

## Worked example

## Geometry SVGs and worked constructors

The visual gallery in lesson 31 calls `.plot()` for each concrete
geometry and outputs its SVG. The notebook lists example dimensions
and demonstrates K evaluation at one stress for every ordered geometry.
The [manual-matched schematics](#nasfla-geometry-schematics)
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

Match each schematic tab with its load definition and validity range
before using it in a calculation.

- Through cracks · [TC01](index.md#tc01), [TC02](index.md#tc02),
  [TC06](index.md#tc06), [TC07](index.md#tc07), [TC08](index.md#tc08).
- Surface cracks · [SC01](index.md#sc01), [SC05](index.md#sc05),
  [SC07](index.md#sc07), [SC08](index.md#sc08), [SC11](index.md#sc11).

<iframe class="docs-notebook" src="../../../../31-plate_stress_intensity.html" title="Stress intensity and SVG schematics by geometry" loading="lazy"></iframe>
