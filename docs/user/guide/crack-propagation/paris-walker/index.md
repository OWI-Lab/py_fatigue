# Paris law and its extensions

Use the [stress-intensity range](../../../additional/glossary.md#sif-range)
$\Delta K$ in the units of the material fit and interpret
$g=da/dN$ as [advance per cycle](../../../additional/glossary.md#crack-growth-rate).
The current Paris and Walker public classes evaluate material curves.
For ordered propagation on this release, use the NASGRO solver with
the [applicable material and loading data](../ordered-growth/index.md).
Support for other rate laws in that solver is planned for rc2.

## Classical Paris

Classical Paris growth follows $da/dN=C(\Delta K)^m$, with
$\Delta K=K_\max-K_\min$. The coefficient $C$ depends on the units and on
the exponent $m$. Use the fit over its calibrated Paris regime. Py-Fatigue
also accepts threshold and critical ranges. Its rate is zero below the
threshold and infinite above the critical range.

## Walker

`WalkerCurve` multiplies each Paris coefficient by
$(1-R)^{-m(1-\gamma)}$, where $R$ is the reference load ratio supplied to
the curve and $\gamma$ is the fitted Walker exponent. Its range limits
are also scaled by $(1-R)^{1-\gamma}$. At $R=0$ the correction is unity. Since $R=K_{\min}/K_{\max}$, the Walker range can also
be written $\Delta K/(1-R)^{1-\gamma}=
K_{\max}^{1-\gamma}(\Delta K)^\gamma$. For fixed $\Delta K$ and fitted
$0<\gamma<1$, positive $R$ raises the effective range.

## Piecewise Paris

A piecewise Paris curve interpolates consecutive rates in log–log space.
For adjoining knee points $(K_i,g_i)$ and $(K_{i+1},g_{i+1})$, a segment
has $m_i=\log(g_{i+1}/g_i)/\log(K_{i+1}/K_i)$ and
$C_i=g_i/K_i^{m_i}$. Its first and last knees set the threshold and
critical ranges for the piecewise curve.

[Crack growth curve API](../../../../api/material/crack_growth_curve.md)
· [Paris and Erdogan](https://doi.org/10.1115/1.3656900)
· [Walker, ASTM STP 462](https://doi.org/10.1520/STP32032S).

## Worked example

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

### Classical Paris

The first curve uses one positive slope and a finite threshold and
critical intensity. [Paris equation](index.md#classical-paris).

### Walker

The second curve evaluates a fixed load ratio of 0.2 and a Walker
exponent of 0.5. Compare its slope and rate to the classical curve
where both curves propagate. [Walker correction](index.md#walker).

### Piecewise Paris

The third curve passes through the three supplied intensity–rate pairs.
The printed rates lie on either side of the middle knee at 50 MPa √mm.
[Piecewise interpolation](index.md#piecewise-paris).

[More Paris curve examples](../../../examples/02-crack-growth-curves.md).
