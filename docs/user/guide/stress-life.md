# Stress-life fatigue

## S–N curve models

An S–N curve maps stress range to cycles to failure. In each Basquin
segment, $N=10^b(\Delta\sigma)^{-m}$, where $b$ is the base-ten intercept
and $m$ is the positive inverse slope. The curve's stress units must
match the material coefficients and counted spectrum.

- **DNV-RP-C203.** Choose the tabulated detail class, environment and
  applicable edition. Enter the slopes and log intercepts explicitly.
  The metadata fields label an analysis. Apply any required thickness
  and environment adjustments specified for the detail.
- **Multi-slope.** Pass paired arrays of slopes and intercepts. The
  adjacent lines intersect at the transition between branches.
- **Knee points.** Pass corresponding stress ranges and lives to
  `SNCurve.from_knee_points`. It interpolates each consecutive pair
  in log–log space.
- **Fatigue limit.** Set `endurance` to a finite cycle count only where
  the model calls for a fatigue limit. Use `get_stress(endurance)` to
  find the corresponding range. The finite-slope branch applies at the
  boundary, subject to numerical rounding. `get_cycles` returns infinity
  when the Basquin life exceeds `endurance`.

```python
from py_fatigue import SNCurve

# B1 free-corrosion coefficients from the repository's DNV example.
dnv = SNCurve(3, 12.436, norm="DNV-RP-C203", curve="B1", environment="Free corrosion")
multi = SNCurve([3, 5], [11.764, 15.606])
knees = SNCurve.from_knee_points(
    knee_stress=[150.0, 86.0, 56.0],
    knee_cycles=[207_880, 963_397, 7_525_202],
    endurance=7_525_202,
)
fig, ax = dnv.plot()
multi.plot(ax=ax)
knees.plot(ax=ax)
print(knees.get_stress(knees.endurance))
print(knees.get_cycles([50.0, 80.0, 120.0]))
```

Check the [S–N API](../../api/material/sn_curve.md) for inversion,
knee coordinates and plotting options. Check the source data before
using example coefficients. [DNV-RP-C203](https://www.dnv.com/energy/standards-guidelines/dnv-rp-c203-fatigue-design-of-offshore-steel-structures/).

## Linear fatigue damage accumulation

Palmgren–Miner sums the ratio of applied cycles $n_j$ to constant-amplitude
life $N_j$ over the spectrum, $D=\sum_j n_j/N_j$. In the simple model,
$D=1$ is the failure criterion. Choose the allowable design damage
according to your assessment basis. [FAA fatigue guidance](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_23-13A.pdf).

```python
from py_fatigue import CycleCount, SNCurve
from py_fatigue.damage import get_pm

spectrum = CycleCount.from_timeseries([0, 75, -15, 50, 0])
contributions = get_pm(spectrum, SNCurve(3, 12))
print(contributions.sum())
```

[Open lesson 20](../../20-sn_curves_and_miner_damage.html) to see the
fatigue-limit curve, the applied ranges, calculated lives and individual
damage contributions.

## Non-linear fatigue damage accumulation

Supply ordered stress-range blocks and cycle counts. A spectrum binned
by rainflow range and mean has already lost the order. For the four
exponent-based options on piecewise constant blocks, Py-Fatigue evaluates
$D_j=(D_{j-1}+n_j/N_j)^{e_j}$ from $D_0=0$.

| Model | Implemented exponent and interpretation |
| --- | --- |
| Manson–Halford | $e_j=(N_j/N_{j+1})^b$. The transition depends on the ratio of constant-amplitude lives. The example uses $b=0.4$. |
| Pavlou | $q_j=(\Delta\sigma_j/(2S_u))^b$ and $e_j=q_{j+1}/q_j$. Stress amplitude relative to ultimate strength controls the transition. |
| Leve | $e_j=b$ for every block. A fixed exponent still acts on the damage already carried into each block. |
| Si–Jian | $e_j=\Delta\sigma_{j+1}/\Delta\sigma_j$. The transition depends directly on the stress step. Use positive ranges. |

The three ratio-based rules use $e_j=1$ for the final block. The
exponent maps accumulated damage to the next loading level. For
$0<D_{j-1}+n_j/N_j<1$, an exponent greater than one reduces the mapped
value, and an exponent below one increases it. Use a calibrated exponent
where applicable and keep the original block boundaries.
[Manson and Halford](https://ntrs.nasa.gov/citations/19800015193)
· [Pavlou damage envelope](https://www.sciencedirect.com/science/article/pii/S014211231830029X)
· [Lin et al., damage equivalence](https://journals.sagepub.com/doi/10.1177/1056789517701531).

### Damage curve approach and Theil

The Pavlou damage-band variant approximates the local slope of the
damage curve within each band $[D_l,D_u]$. After the first Miner increment,
the multiplier on the Miner increment is
$(D_u-D_l)/(D_u^{1/q_j}-D_l^{1/q_j})$. Choose ascending band endpoints
that cover your damage interval.

Theil uses $w_j=\Delta\sigma_j/N_j$. The implemented weighted damage
option sums $(1+w_j)n_j/N_j$ with the numeric stress convention of the
implementation. Its final sum, like Miner's, is invariant to reordering
the same blocks. The separate effective-stress workflow advances
$S_\mathrm{eff}=S_\mathrm{eff,prev}+w_j\Delta n$ within each block.
Use `calc_theil_sn_damage(..., to_failure=True)` to find the intersection
with the S–N curve by extending the final block. Its result contains
cycle coordinates and effective stress, so read the cycle coordinate at
the intersection for the estimated life under that continuation.
[Theil](https://doi.org/10.1016/j.ijfatigue.2016.04.006)
· [Stress-life API](../../api/damage/stress_life.md).

```python
import numpy as np
from py_fatigue import SNCurve
from py_fatigue.damage.stress_life import calc_nonlinear_damage

stress = np.array([50.0, 100.0, 150.0])
counts = np.array([1000.0, 2000.0, 3000.0])
curve = SNCurve([3, 5], [11.764, 15.606])
for ranges, cycles in [(stress, counts), (stress[::-1], counts[::-1])]:
    damage = calc_nonlinear_damage("manson", ranges, cycles, curve, base_exponent=0.4)
    print(f"{damage[-1]:.5f}")
```

The same three blocks give Miner damage of 0.02096 in either order.
Manson–Halford gives 0.01753 for low-to-high loading and 0.49268 for
high-to-low loading. The Pavlou exponent-based result has the opposite
ordering for these inputs. Compare each model against Miner in
[lesson 22](../../22-nonlinear_damage.html). Theil's effective stress is
shown against the S–N curve on its own axis.

<iframe class="docs-notebook" src="../../22-nonlinear_damage.html" title="Damage evolution by model and block order" loading="lazy"></iframe>
