# Worked examples · Simplified growth from a cycle spectrum

[Read the explanation](index.md).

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
[Open lesson 30](../../../../30-legacy_paris_growth.html) for an infinite
surface and an external cylinder. The [pipe tutorial](../../../../tutorials/20-pipe_paris_growth.html)
demonstrates a repeated spectrum and life to a configured stop.
