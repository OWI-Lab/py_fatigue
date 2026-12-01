# Linear fatigue damage accumulation

Palmgren–Miner sums the ratio of applied cycles $n_j$ to constant-amplitude
life $N_j$ over the spectrum, $D=\sum_j n_j/N_j$. In the simple model,
$D=1$ is the failure criterion. Choose the allowable design damage
according to your assessment basis. [FAA fatigue guidance](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_23-13A.pdf).

For an [S–N curve](../../../additional/glossary.md#sn-curve) with slope
$m$ and log intercept $b$, substituting
$N_j=10^b(\Delta\sigma_j)^{-m}$ gives
$D=10^{-b}\sum_j n_j(\Delta\sigma_j)^m$. Use the curve branch for each
range, including zero contribution where an endurance limit gives
$N_j=\infty$. If a representative block repeats unchanged, the number of
blocks to the threshold $D_{\mathrm{lim}}$ is
$D_{\mathrm{lim}}/D_{\mathrm{block}}$ when $D_{\mathrm{block}}>0$.

For a single slope, the [damage-equivalent range](../../../additional/glossary.md#damage-equivalent-stress-range)
at $n_\mathrm{eq}$ reference cycles is

$$
\Delta\sigma_\mathrm{eq}
=\left(\frac{\sum_j n_j(\Delta\sigma_j)^m}{n_\mathrm{eq}}\right)^{1/m}.
$$

For a hollow circular section with radii in metres and stress in MPa,
the equivalent moment in N m is
$10^6\Delta\sigma_\mathrm{eq}\pi(r_o^4-r_i^4)/(4r_o)$.
This equivalence uses a chosen slope and reference cycle count. Use
the full material curve and `calc_pm` to calculate damage when cycles
cross multiple slopes.

## Worked example

```python
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

import numpy as np

time = np.arange(5000) / 20
amplitude = 50 + 15 * np.sin(2 * np.pi * 0.08 * time)
stress = 15 + amplitude * np.sin(2 * np.pi * time)
spectrum = CycleCount.from_timeseries(stress)
curve = SNCurve(3, 12)
contributions = get_pm(spectrum, curve)
print(f"Miner damage: {contributions.sum():.6g}")
fig, ax = spectrum.plot_histogram(
    plot_type="mean-range", weights=spectrum.count_cycle
)
```

The 5,000 samples describe a 1 Hz oscillation with a slowly varying
amplitude. Rainflow pairs its reversals and retains fractional counts.
The total sums all rows on the same illustrative S–N curve.

The notebook compares the fatigue-limit curve, applied ranges, lives,
and individual damage contributions.

<iframe class="docs-notebook" src="../../../../notebooks/sn-curves-and-miner-damage.html" title="Rainflow and Miner damage" loading="lazy"></iframe>

[Additional Miner calculations](../../../examples/stress-life-damage.md#1-palmgren-miner).
