# Rainflow cycle counting

Start with a stress history in time order. Rainflow reduces the history to
reversals and pairs excursions according to the counting method. For each
pair, the stress range is $\Delta\sigma=\sigma_\max-\sigma_\min$ and the
mean is $\sigma_m=(\sigma_\max+\sigma_\min)/2$. A closed cycle contributes
one count. An open excursion at a record boundary can contribute a half
cycle. Keep the fractional counts in downstream calculations.

The low-level rows report amplitude $\Delta\sigma/2$ in the first column.
`CycleCount.stress_range` stores the full range. The low-level function
also supports `method="fourpoint"`. Use consistent
methods and bin edges when comparing records. The two-dimensional rainflow
matrix groups counts by range and mean. The plot colours each point
by its bin's weighted count. The weights let a half cycle contribute 0.5.
A range histogram sums over the mean bins. The matrix retains information
needed for mean stress correction,
while the range histogram shows the frequency of each stress excursion.
Both aggregate cycles and discard their sequence. See the [rainflow API](../../../../api/cycle_count/rainflow.md),
[histogram API](../../../../api/cycle_count/histogram.md), and
[ASTM E1049](https://store.astm.org/standards/e1049).

[Worked examples](examples.md) · [Area overview](../../cycle-counting.md)
