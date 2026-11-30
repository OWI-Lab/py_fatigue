# Worked examples · Linear fatigue damage accumulation

[Read the explanation](index.md).

```python
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

spectrum = CycleCount.from_timeseries([0, 75, -15, 50, 0])
contributions = get_pm(spectrum, SNCurve(3, 12))
print(contributions.sum())
```

[Open lesson 20](../../../../20-sn_curves_and_miner_damage.html) to see the
fatigue-limit curve, the applied ranges, calculated lives and individual
damage contributions.

[Additional Miner calculations](../../../examples/06-stress-life-damage.md#1-palmgren-miner).
