# Crack geometries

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

### Simplified geometry classes

| Class | Geometry, factor and scope |
| --- | --- |
| `InfiniteSurface` | Initial depth on an ideal infinite surface. $Y=1$ in the simplified range-based solver. |
| `HollowCylinder` | Initial depth, outer diameter, wall, height, crack aspect ratio and side. The legacy growth solver uses `f_hol_cyl_01` for the external flaw under a supplied bending stress range. It uses $Y=-I_0x/(r_o I_\mathrm{net})$ with intact inertia $I_0$, net inertia $I_\mathrm{net}$ and the legacy ligament sampling location $x$. Growth stops at the wall thickness. The internal plot represents a configuration outside the legacy propagation kernel. |
| `TabulatedGeometryFactor` | Initial depth plus positive, increasing depths and positive dimensionless factors. Linear interpolation of $Y(a)$ inside the user table. The source of that table defines the applicable load case. Growth stops at the last depth. |
| `Cylinder` | Solid-cylinder schematic with initial depth, diameter and height. Use the dedicated SC07 class for a supported solid-bar propagation model. |

[Legacy geometry API](../../../../api/damage/crack_growth.md)
· [Cylinder API](../../../../api/geometry/cylinder.md).

[Worked examples](examples.md) · [Area overview](../../crack-propagation.md)
