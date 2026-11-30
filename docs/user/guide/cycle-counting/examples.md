# Cycle counting examples

[Cycle counting explanation](../cycle-counting.md).

## Rainflow cycle counting
```python
from py_fatigue import CycleCount
from py_fatigue.cycle_count.rainflow import rainflow

stress = [4, 7, 2, 10, 5, 9, 3, 4, 2, 12, 5, 11] * 100
rows, residue, indices = rainflow(stress)
print(rows[:12, :3])  # Amplitude, mean, count
spectrum = CycleCount.from_timeseries(stress)
fig, ax = spectrum.plot_histogram(
    plot_type="mean-range", bins=5, weights=spectrum.count_cycle
)
```

Compare the range and mean bins in the plot. The colours include fractional cycle counts.

[Serialize a cycle count](../../examples/03-count-stress-cycles.md).

[Open the notebook](../../../10-rainflow_counting.html).

<iframe class="docs-notebook" src="../../../10-rainflow_counting.html" title="Rainflow counts and residuals" loading="lazy"></iframe>
## Residuals and low-frequency fatigue damage
```python
from datetime import datetime, timedelta, timezone
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

first = [4, 7, 2, 10, 5, 9, 3, 4, 2, 12, 5, 11] * 100
second = [1, 4, 3, 10, 6, 12, 4, 8, 1, 9, 4, 6] * 100
start = datetime(2024, 1, 1, tzinfo=timezone.utc)
left = CycleCount.from_timeseries(first, timestamp=start)
right = CycleCount.from_timeseries(second, timestamp=start + timedelta(seconds=len(first)))
whole = CycleCount.from_timeseries(first + second, timestamp=start)
added = left + right
curve = SNCurve(3, 12)
for label, count in [("Separate windows", added), ("Whole record", whole)]:
    print(label, f"{get_pm(count, curve).sum():.6e}")
```

The separate windows give 3.79415 × 10⁻⁷. The whole record gives
3.80017 × 10⁻⁷. Compare the **Added windows** and **Whole signal** rows
in [lesson 11](../../../11-cycle_count_aggregation.html). Then
[recover the missing cross-window cycles](#residual-concatenation).
## Residual concatenation
```python
from datetime import datetime, timedelta, timezone
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

first = [4, 7, 2, 10, 5, 9, 3, 4, 2, 12, 5, 11] * 100
second = [1, 4, 3, 10, 6, 12, 4, 8, 1, 9, 4, 6] * 100
start = datetime(2024, 1, 1, tzinfo=timezone.utc)
left = CycleCount.from_timeseries(first, timestamp=start)
right = CycleCount.from_timeseries(second, timestamp=start + timedelta(seconds=len(first)))
whole = CycleCount.from_timeseries(first + second, timestamp=start)
added = left + right
recovered = added.solve_lffd()
curve = SNCurve(3, 12)
for name, count in [("Windows", added), ("Recovered", recovered), ("Whole", whole)]:
    print(name, f"{get_pm(count, curve).sum():.6e}")
```

In this example the window sum gives **3.79415 × 10⁻⁷**, about **0.16%
below** the whole-record result. Residual recovery and whole-record
counting both give **3.80017 × 10⁻⁷**.

The interactive result shows each original window, its residuals over the
full time series, common-bin histograms, and numerical damage differences
relative to the whole signal. For real data, inspect gaps and discarded or
binned cycles when interpreting the difference. [Open lesson 11](../../../11-cycle_count_aggregation.html).

<iframe class="docs-notebook" src="../../../11-cycle_count_aggregation.html" title="Residual concatenation and fatigue damage" loading="lazy"></iframe>

[Combine serialized cycle counts](../../examples/04-combine-cycle-counts.md).
