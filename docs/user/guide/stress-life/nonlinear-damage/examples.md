# Worked examples · Non-linear fatigue damage accumulation

[Read the explanation](index.md).

Use the same three stress blocks for all seven formulations. Compare
low-to-high and high-to-low order, keeping each range paired with its
cycle count.

```python
import numpy as np
from py_fatigue import SNCurve
from py_fatigue.damage.stress_life import (
    calc_nonlinear_damage,
    calc_nonlinear_damage_with_dca,
    calc_pm,
    calc_theil_sn_damage,
)

stress = np.array([50.0, 100.0, 150.0])
counts = np.array([1000.0, 2000.0, 3000.0])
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

## Manson–Halford { #manson-halford }

Miner gives 0.02096 in both orders. Manson–Halford gives 0.01753 for
low-to-high loading and 0.49268 for high-to-low loading. Compare the
jump in the panel at each block transition.
[Model equation](index.md#manson-halford).

## Pavlou

For these inputs, the exponent-based model gives more damage in
low-to-high order, reversing the Manson–Halford ranking.
[Model equation](index.md#pavlou).

## Leve

The power of two acts on the running total after every block. Inspect
the final damage when the largest increment appears first.
[Model equation](index.md#leve).

## Si–Jian { #si-jian }

The high-to-low sequence has transition exponents below one, increasing
sub-unity accumulated damage. [Model equation](index.md#si-jian).

## Pavlou damage bands

The first increment equals Miner damage. Compare the curves as the
running damage enters another band. [Model equation](index.md#pavlou-damage-bands).

## Theil weighted damage

The final weighted sum is the same in both orders. The intermediate
histories differ because the same block increments arrive in a
different order. [Model equation](index.md#theil-weighted-damage).

## Theil effective stress

The effective stress histories share the same endpoint over the
applied blocks. The life estimates use different continuations because
the final block has a different range in each order.
[Model equation](index.md#theil-effective-stress).

[Open lesson 22](../../../../22-nonlinear_damage.html) for separate model
plots and the S–N intersection view.

<iframe class="docs-notebook" src="../../../../22-nonlinear_damage.html" title="Damage evolution by model and block order" loading="lazy"></iframe>
