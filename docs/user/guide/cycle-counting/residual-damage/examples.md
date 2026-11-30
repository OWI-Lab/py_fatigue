# Worked examples · Residuals and low-frequency fatigue damage

[Read the explanation](index.md).

```python
from datetime import datetime, timedelta, timezone
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

first = [4, 7, 2, 10, 5, 9, 3, 4, 2, 12, 5, 11]
second = [1, 4, 3, 10, 6, 12, 4, 8, 1, 9, 4, 6]
start = datetime(2024, 1, 1, tzinfo=timezone.utc)
left = CycleCount.from_timeseries(first, timestamp=start)
right = CycleCount.from_timeseries(second, timestamp=start + timedelta(seconds=12))
whole = CycleCount.from_timeseries(first + second, timestamp=start)
added = left + right
curve = SNCurve(3, 12)
for label, count in [("Separate windows", added), ("Whole record", whole)]:
    print(label, f"{get_pm(count, curve).sum():.6e}")
```

The separate windows give 3.215 × 10⁻⁹. The whole record gives
3.817 × 10⁻⁹. Compare the **Added windows** and **Whole signal** rows
in [lesson 11](../../../../11-cycle_count_aggregation.html). Then
[recover the missing cross-window cycles](../residual-concatenation/examples.md).
