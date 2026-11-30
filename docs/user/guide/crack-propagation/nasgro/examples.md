# Worked examples · NASGRO law

[Read the explanation](index.md).

```python
from py_fatigue.material.crack_growth_curve import NasgroCurve

curve = NasgroCurve(
    coefficient=1e-10, exponent=2.0, p=0.5, q=1.0, threshold_zero=25.0,
    threshold_fanning=0.0, toughness=500.0, constraint=2.0, peak_to_flow=0.3,
)
rate = curve.get_growth_rate(4.0, 20.0, 100.0)
delta_k = curve.get_sif(rate, length=4.0, stress_ratio=0.2)
print(rate, delta_k)  # mm/cycle and MPa √mm
fig, ax = curve.plot(scale="semilogx")
```

[Open the notebook](../../../../32-nasgro_growth_rate.html).

<iframe class="docs-notebook" src="../../../../32-nasgro_growth_rate.html" title="NASGRO growth rate" loading="lazy"></iframe>
