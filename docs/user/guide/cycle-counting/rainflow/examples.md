# Worked examples · Rainflow cycle counting

[Read the explanation](index.md).

```python
from py_fatigue import CycleCount
from py_fatigue.cycle_count.rainflow import rainflow

stress = [4, 7, 2, 10, 5, 9, 3, 4, 2, 12, 5, 11]
rows, residue, indices = rainflow(stress)
print(rows[:, :3])  # Amplitude, mean, count
spectrum = CycleCount.from_timeseries(stress)
fig, ax = spectrum.plot_histogram(
    plot_type="mean-range", bins=5, weights=spectrum.count_cycle
)
```

Compare the range and mean bins in the plot. The colours include fractional cycle counts.

[Serialize a cycle count](../../../examples/03-count-stress-cycles.md).

[Open the notebook](../../../../10-rainflow_counting.html).

<iframe class="docs-notebook" src="../../../../10-rainflow_counting.html" title="Rainflow counts and residuals" loading="lazy"></iframe>
