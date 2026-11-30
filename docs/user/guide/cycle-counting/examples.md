# Cycle counting examples

[Cycle counting explanation](../cycle-counting.md).

## Rainflow cycle counting
```python
import numpy as np
from py_fatigue import CycleCount
from py_fatigue.cycle_count.rainflow import rainflow

stress = np.random.default_rng(0).integers(1, 13, size=120)
rows, residue, indices = rainflow(stress)
print(rows[:12, :3])  # Amplitude, mean, count
spectrum = CycleCount.from_timeseries(stress)
fig, ax = spectrum.plot_histogram(
    plot_type="mean-range", bins=5, weights=spectrum.count_cycle
)
```

Compare the range and mean bins in the plot. The colours include fractional cycle counts.

[Serialize a cycle count](../../examples/03-count-stress-cycles.md).

<iframe class="docs-notebook" src="../../../10-rainflow_counting.html" title="Rainflow counts and residuals" loading="lazy"></iframe>

## Residuals and low-frequency fatigue damage

Draw two consecutive 120-sample windows. The first draws integer
stresses from 1 to 12 MPa and the second from 21 to 32 MPa. The
different stress levels expose the effect of the cross-window excursion.
The fixed seed reproduces the record in both examples.

```python
from datetime import datetime, timedelta, timezone

import numpy as np
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

rng = np.random.default_rng(0)
first = rng.integers(1, 13, size=120)
second = rng.integers(21, 33, size=120)
start = datetime(2024, 1, 1, tzinfo=timezone.utc)
left = CycleCount.from_timeseries(first, timestamp=start)
right = CycleCount.from_timeseries(second, timestamp=start + timedelta(seconds=len(first)))
whole = CycleCount.from_timeseries(np.concatenate((first, second)), timestamp=start)
added = left + right
curve = SNCurve(3, 12)
for label, count in [("Separate windows", added), ("Whole record", whole)]:
    print(label, f"{get_pm(count, curve).sum():.6e}")
```

The separate windows give 3.61950 × 10⁻⁸. The whole record gives
5.09230 × 10⁻⁸ and includes a 31 MPa stress range that spans the
boundary. The next example processes the residuals from the same windows.

## Residual concatenation

```python
from datetime import datetime, timedelta, timezone

import numpy as np
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

rng = np.random.default_rng(0)
first = rng.integers(1, 13, size=120)
second = rng.integers(21, 33, size=120)
start = datetime(2024, 1, 1, tzinfo=timezone.utc)
left = CycleCount.from_timeseries(first, timestamp=start)
right = CycleCount.from_timeseries(second, timestamp=start + timedelta(seconds=len(first)))
whole = CycleCount.from_timeseries(np.concatenate((first, second)), timestamp=start)
added = left + right
recovered = added.solve_lffd()
curve = SNCurve(3, 12)
for name, count in [("Windows", added), ("Recovered", recovered), ("Whole", whole)]:
    print(name, f"{get_pm(count, curve).sum():.6e}")
```

In this example the window sum is **28.92% below** the whole-record
result. Residual recovery brings the Miner damage to **5.09230 × 10⁻⁸**,
matching the whole-record count.

The interactive result shows each original window, its residuals over the
full time series, common-bin histograms, and numerical damage differences
relative to the whole signal. For real data, inspect gaps and discarded or
binned cycles when interpreting the difference.

<iframe class="docs-notebook" src="../../../11-cycle_count_aggregation.html" title="Residual concatenation and fatigue damage" loading="lazy"></iframe>

[Combine serialized cycle counts](../../examples/04-combine-cycle-counts.md).
