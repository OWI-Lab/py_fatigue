# Paris law and its extensions

Use the [stress-intensity range](../../../additional/glossary.md#sif-range)
$\Delta K$ in the units of the material fit and interpret
$g=da/dN$ as [advance per cycle](../../../additional/glossary.md#crack-growth-rate).
Use the same [crack growth solver](../analysis/index.md) to propagate a
Paris, Walker, piecewise Paris or NASGRO curve through a load history.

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
critical ranges for standalone rate evaluation.

[Crack growth curve API](../../../../api/material/crack_growth_curve.md)
· [Paris and Erdogan](https://doi.org/10.1115/1.3656900)
· [Walker, ASTM STP 462](https://doi.org/10.1520/STP32032S)
· [NASA Walker equation and fracture criterion](https://ntrs.nasa.gov/api/citations/20250011200/downloads/NASGRO%20FFS%20Final%20Report%20July%202025%20formatted.pdf).

![Paris and Walker growth rates at three reference load ratios](../../../../_static/_img/handbook/paris-walker.svg)

All three curves use the same $C$ and $m$. At a fixed $\Delta K$ the
Walker law gives about 1.40 times the Paris reference rate at $R=0.2$
and 2.83 times at $R=0.5$. Here $\gamma=0.5$. Changing $R$ shifts
the curve vertically while its slope stays constant.

## Worked example

```python
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from py_fatigue.material.crack_growth_curve import ParisCurve, WalkerCurve

delta_k = np.geomspace(20.0, 400.0, 100)
paris = ParisCurve(3.0, 1e-10)
fig, ax = plt.subplots()
ax.loglog(delta_k, paris.get_growth_rate(delta_k), "--", label="Paris · R = 0")
for ratio in (0.2, 0.5):
    walker = WalkerCurve(3.0, 1e-10, load_ratio=ratio, walker_exponent=0.5)
    ax.loglog(delta_k, walker.get_growth_rate(delta_k), label=f"Walker · R = {ratio:g}")
ax.set(xlabel="Stress-intensity range ΔK (MPa √mm)", ylabel="Growth rate (mm/cycle)")
ticks = [20, 50, 100, 200, 400]
ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.legend()

piecewise = ParisCurve.from_knee_points([20, 50, 100], [1e-8, 1e-6, 3e-5])
piecewise.plot()
print(piecewise.get_growth_rate([30.0, 75.0]))
```

### Classical Paris

The reference curve uses a single slope of three. [Paris equation](index.md#classical-paris).

### Walker

The Walker curves use two ratios and a fixed exponent of 0.5. Compare
the rates at the same stress-intensity range. [Walker correction](index.md#walker).

### Piecewise Paris

The separate piecewise curve passes through the three supplied intensity–rate pairs.
The printed rates lie on either side of the middle knee at 50 MPa √mm.
[Piecewise interpolation](index.md#piecewise-paris).

[More Paris curve examples](../../../examples/crack-growth-curves.md).

## Use a curve with a load history

For `simulate_crack_growth`, Paris and piecewise Paris use the range
$\Delta K$. Walker uses $R$ from each load block in the equivalent
range and applies the zero-ratio fit to that range. Set the Walker
exponent between zero and one. The `load_ratio` stored on `WalkerCurve`
applies to standalone rate evaluations and plots. Growth stops below
the threshold for the driving range. For SC01, the solver scales
the free-surface growth range and records the applied intensities.

The solver compares the applied $K_\max$ at each tip with `critical`.
`ParisCurve.from_knee_points()` takes that limit from the upper knee.
If you have a separate fracture toughness, pass it as `critical` when
constructing a curve from the fitted slopes and intercepts.

```python
from py_fatigue.crack_growth import LoadBlock, simulate_crack_growth
from py_fatigue.geometry.plate import CenterThroughCrack
from py_fatigue.material.crack_growth_curve import WalkerCurve

crack = CenterThroughCrack(half_width=50.0, half_length=2.0)
curve = WalkerCurve(2.0, 1e-8, threshold=20.0, critical=500.0, walker_exponent=0.5)
loads = [LoadBlock(0.0, 60.0, 120.0), LoadBlock(35.0, 95.0, 180.0)]
result = simulate_crack_growth(
    crack, curve, loads, max_cycle_step=1.0, length_tolerance=1e-7,
    cycle_tolerance=1e-4, max_trials=2000,
)
print(result.termination, result.final_cycles, result.history[-1].sizes)
```
