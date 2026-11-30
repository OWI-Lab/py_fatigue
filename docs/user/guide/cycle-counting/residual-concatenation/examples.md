# Worked examples · Residual concatenation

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
recovered = added.solve_lffd()
curve = SNCurve(3, 12)
for name, count in [("Windows", added), ("Recovered", recovered), ("Whole", whole)]:
    print(name, f"{get_pm(count, curve).sum():.6e}")
```

In this example the window sum gives **3.215 × 10⁻⁹**, about **15.77%
below** the whole-record result. Residual recovery and whole-record
counting both give **3.817 × 10⁻⁹**.

The interactive result shows each original window, its residuals over the
full time series, common-bin histograms, and numerical damage differences
relative to the whole signal. For real data, inspect gaps and discarded or
binned cycles when interpreting the difference. [Open lesson 11](../../../../11-cycle_count_aggregation.html).

<iframe class="docs-notebook" src="../../../../11-cycle_count_aggregation.html" title="Residual concatenation and fatigue damage" loading="lazy"></iframe>

[Combine serialized cycle counts](../../../examples/04-combine-cycle-counts.md).
