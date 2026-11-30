# Worked examples · Paris law and its extensions

[Read the explanation](index.md).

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

## Classical Paris

The first curve uses one positive slope and a finite threshold and
critical intensity. [Paris equation](index.md#classical-paris).

## Walker

The second curve evaluates a fixed load ratio of 0.2 and a Walker
exponent of 0.5. Compare its slope and rate to the classical curve
where both curves propagate. [Walker correction](index.md#walker).

## Piecewise Paris

The third curve passes through the three supplied intensity–rate pairs.
The printed rates lie on either side of the middle knee at 50 MPa √mm.
[Piecewise interpolation](index.md#piecewise-paris).

[Open lesson 30](../../../../30-legacy_paris_growth.html) for the rate plots and
geometry comparisons.

[More Paris curve examples](../../../examples/02-crack-growth-curves.md).
