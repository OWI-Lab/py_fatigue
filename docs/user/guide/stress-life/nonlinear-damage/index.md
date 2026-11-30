# Non-linear fatigue damage accumulation

Supply ordered stress-range blocks and cycle counts. A spectrum binned
by rainflow range and mean has already lost the order. For the four
exponent-based options on piecewise constant blocks, Py-Fatigue evaluates
$D_j=(D_{j-1}+n_j/N_j)^{e_j}$ from $D_0=0$.

Here $n_j$ counts applied cycles in block $j$ and $N_j$ is the
constant-amplitude life from the same S–N curve at range
$\Delta\sigma_j$. Compare $D_j$ with the
[linear Miner total](../../../additional/glossary.md#palmgren-miner-rule)
$D_{\rm PM,j}=\sum_{i\le j}n_i/N_i$. When $e_j=1$ for every block,
the recursion reduces to Miner. If a rule uses a ratio of lives,
use finite positive lives so that ratios such as $\infty/\infty$
are avoided. Keep the same block boundaries for a fair comparison.

## Manson–Halford { #manson-halford }

$e_j=(N_j/N_{j+1})^b$. The transition depends on the ratio of constant-amplitude lives. The example uses $b=0.4$.

## Pavlou { #pavlou }

$q_j=(\Delta\sigma_j/(2S_u))^b$ and $e_j=q_{j+1}/q_j$. Stress amplitude relative to ultimate strength controls the transition.

## Leve { #leve }

$e_j=b$ for every block. A fixed exponent still acts on the damage already carried into each block.

## Si–Jian { #si-jian }

$e_j=\Delta\sigma_{j+1}/\Delta\sigma_j$. The transition depends directly on the stress step. Use positive ranges.

The three ratio-based rules use $e_j=1$ for the final block. At each
transition, they express the accumulated damage on the next stress
level's damage curve. Leve applies the same power at every block end.
If $x=D_{j-1}+n_j/N_j$ is between zero and one, $x^{e_j}<x$ for
$e_j>1$ and $x^{e_j}>x$ for $0<e_j<1$. The power can even bring the
reported value below the previous block's endpoint. That drop is a
change in the model's equivalent damage state. The fatigue already
sustained by the material is irreversible. Miner and the weighted
approaches below add nonnegative increments for the example inputs,
so their curves never fall. Use a calibrated exponent where applicable
and keep the original block boundaries.
[Manson and Halford](https://ntrs.nasa.gov/citations/19800015193)
· [Pavlou damage envelope](https://www.sciencedirect.com/science/article/pii/S014211231830029X)
· [Lin et al., damage equivalence](https://journals.sagepub.com/doi/10.1177/1056789517701531).

## Pavlou damage bands { #pavlou-damage-bands }

The Pavlou damage-band variant approximates the local slope of the
damage curve within each band $[D_l,D_u]$. After the first Miner increment,
the multiplier on the Miner increment is
$(D_u-D_l)/(D_u^{1/q_j}-D_l^{1/q_j})$. Choose ascending band endpoints
that cover your damage interval. The band is selected using
the damage before the block. With $W_j$ the multiplier for that band,
the implementation adds $W_j n_j/N_j$ and can stop at the requested
damage limit. This changes the increment rather than raising the
entire running sum to a new power.

## Theil weighted damage { #theil-weighted-damage }

Theil uses $w_j=\Delta\sigma_j/N_j$. The implemented weighted damage
option sums $(1+w_j)n_j/N_j$ with the numeric stress convention of the
implementation. Its final sum, like Miner's, is invariant to reordering
the same blocks.

## Theil effective stress { #theil-effective-stress }

The effective-stress workflow advances
$S_\mathrm{eff}=S_\mathrm{eff,prev}+w_j\Delta n$ within each block.
Use `calc_theil_sn_damage(..., to_failure=True)` to find the intersection
with the S–N curve by extending the final block. Its result contains
cycle coordinates and effective stress, so read the cycle coordinate at
the intersection for the estimated life under that continuation.
[Theil](https://doi.org/10.1016/j.ijfatigue.2016.04.006)
· [Stress-life API](../../../../api/damage/stress_life.md).

## Worked example

Apply 30 stress ranges evenly spaced from 50 to 150 MPa for 2,000 cycles
each. Compare low-to-high and high-to-low order with the same 60,000
cycles in both histories. In the exponent-based panels, sloped segments
add $n_j/N_j$ and vertical steps apply $e_j$ at the block boundary.

```python
import numpy as np
from py_fatigue import SNCurve
from py_fatigue.damage.stress_life import (
    calc_nonlinear_damage,
    calc_nonlinear_damage_with_dca,
    calc_pm,
    calc_theil_sn_damage,
)

stress = np.linspace(50.0, 150.0, 30)
counts = np.full(stress.size, 2_000)
curve = SNCurve([3, 5], [11.764, 15.606])
rules = {
    "manson": {"base_exponent": 0.4},
    "pavlou": {"ultimate_stress": 900.0, "base_exponent": -0.75},
    "leve": {"base_exponent": 2.0},
    "si jian": {},
}
for order, ranges, cycles in [
    ("Low to high", stress, counts),
    ("High to low", stress[::-1], counts[::-1]),
]:
    print(order, "Miner", calc_pm(ranges, cycles, curve).sum())
    for rule, parameters in rules.items():
        history = calc_nonlinear_damage(rule, ranges, cycles, curve, **parameters)
        print(rule, history[-1])
    for rule in ("pavlou", "theil"):
        _, history, _, _ = calc_nonlinear_damage_with_dca(
            rule, ranges, cycles, curve,
            ultimate_stress=900.0, base_exponent=-0.75,
        )
        print(rule, "weighted damage", history[-1])
    history = calc_theil_sn_damage(ranges, cycles, curve, to_failure=True)
    _, cycles_to_failure, effective_stress = history[-1]
    print("Theil life under continuation", cycles_to_failure[-1])
```

### Manson–Halford

Miner gives 0.12795 in both orders. Manson–Halford gives 0.06930 for
low-to-high loading and 0.66095 for high-to-low loading. Compare the
direction of the vertical steps in the two histories.
[Model equation](index.md#manson-halford).

### Pavlou

For these inputs, the exponent-based model gives more damage in
low-to-high order, reversing the Manson–Halford ranking.
[Model equation](index.md#pavlou).

### Leve

The power of two acts on the running total after every block. In the
high-to-low sequence, the block-end state falls as the applied ranges
decrease, even though every block adds a positive Miner increment.
[Model equation](index.md#leve).

### Si–Jian

The high-to-low sequence has transition exponents below one, increasing
sub-unity accumulated damage. [Model equation](index.md#si-jian).

### Pavlou damage bands

The first increment equals Miner damage. Compare the curves as the
running damage enters another band. [Model equation](index.md#pavlou-damage-bands).

### Theil weighted damage

The final weighted sum is the same in both orders. The intermediate
histories differ because the same block increments arrive in a
different order. [Model equation](index.md#theil-weighted-damage).

### Theil effective stress

The effective stress histories reach about 15.81 MPa after 60,000 cycles
in both orders. The life estimates differ because the final block has a
different range in each order. The code above extends that block to the
S–N intersection.
[Model equation](index.md#theil-effective-stress).

The embedded notebook shows the damage histories and compares the
effective stress from the applied blocks with the S–N curve. Its
effective-stress axis runs from 0 to 150 MPa.

<iframe class="docs-notebook" src="../../../../notebooks/nonlinear-damage.html" title="Damage evolution by model and block order" loading="lazy"></iframe>
