# Cycle counting

## Rainflow cycle counting

Start with a stress history in time order. Rainflow reduces the history to
reversals and pairs excursions according to the counting method. For each
pair, the stress range is $\Delta\sigma=\sigma_\max-\sigma_\min$ and the
mean is $\sigma_m=(\sigma_\max+\sigma_\min)/2$. A closed cycle contributes
one count. An open excursion at a record boundary can contribute a half
cycle. Keep the fractional counts in downstream calculations.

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

The low-level rows report amplitude $\Delta\sigma/2$ in the first column.
`CycleCount.stress_range` stores the full range. The low-level function
also supports `method="fourpoint"`. Use consistent
methods and bin edges when comparing records. The two-dimensional rainflow
matrix groups counts by range and mean. The plot colours each point
by its bin's weighted count. The weights let a half cycle contribute 0.5.
A range histogram sums over the mean bins. The matrix retains information
needed for mean stress correction,
while the range histogram shows the frequency of each stress excursion.
Both aggregate cycles and discard their sequence. See the [rainflow API](../../api/cycle_count/rainflow.md),
[histogram API](../../api/cycle_count/histogram.md), and
[ASTM E1049](https://store.astm.org/standards/e1049).

[Open lesson 10](../../10-rainflow_counting.html) to compare the sample
history, cycle distributions and residuals. Use
[the cycle-counting example](../examples/03-count-stress-cycles.md) to
serialize spectra for later use.

## Residuals and low-frequency fatigue damage

A residual is an ordered sequence of turning points left when the
counting window ends. At a boundary, a peak in one window can pair with
a valley in the next. Counting each window alone changes the excursion
ranges used in Miner damage. Even though Miner adds contributions
linearly, the damage of an excursion depends nonlinearly on its range
through the S–N relation. Therefore the sum of independently counted
windows can differ from the damage of the concatenated time series.
[Marsh et al., rainflow residue processing](https://strathprints.strath.ac.uk/54828/1/Marsh_etal_IJF2016_Rainflow_residue_processing_techniques_for_accurate_fatigue_damage.pdf).

## Residual concatenation

Keep consecutive windows in chronological order with compatible units,
counting conventions and bins. Add their `CycleCount` objects to combine
their spectra and retain the residual sequence. Call `solve_lffd()` on
the sum to replace the original residual counts with counts from the
combined residual signal. For four-point rainflow, pass
`rainflow_method="fourpoint"` both when creating each `CycleCount` and
when resolving the sum.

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
binned cycles when interpreting the difference. [Open lesson 11](../../11-cycle_count_aggregation.html).

<iframe class="docs-notebook" src="../../11-cycle_count_aggregation.html" title="Residual concatenation and fatigue damage" loading="lazy"></iframe>
