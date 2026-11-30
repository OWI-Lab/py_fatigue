# Non-linear fatigue damage accumulation

Supply ordered stress-range blocks and cycle counts. A spectrum binned
by rainflow range and mean has already lost the order. For the four
exponent-based options on piecewise constant blocks, Py-Fatigue evaluates
$D_j=(D_{j-1}+n_j/N_j)^{e_j}$ from $D_0=0$.

## Manson–Halford { #manson-halford }

$e_j=(N_j/N_{j+1})^b$. The transition depends on the ratio of constant-amplitude lives. The example uses $b=0.4$.

## Pavlou { #pavlou }

$q_j=(\Delta\sigma_j/(2S_u))^b$ and $e_j=q_{j+1}/q_j$. Stress amplitude relative to ultimate strength controls the transition.

## Leve { #leve }

$e_j=b$ for every block. A fixed exponent still acts on the damage already carried into each block.

## Si–Jian { #si-jian }

$e_j=\Delta\sigma_{j+1}/\Delta\sigma_j$. The transition depends directly on the stress step. Use positive ranges.

The three ratio-based rules use $e_j=1$ for the final block. The
exponent maps accumulated damage to the next loading level. For
$0<D_{j-1}+n_j/N_j<1$, an exponent greater than one reduces the mapped
value, and an exponent below one increases it. Use a calibrated exponent
where applicable and keep the original block boundaries.
[Manson and Halford](https://ntrs.nasa.gov/citations/19800015193)
· [Pavlou damage envelope](https://www.sciencedirect.com/science/article/pii/S014211231830029X)
· [Lin et al., damage equivalence](https://journals.sagepub.com/doi/10.1177/1056789517701531).

## Pavlou damage bands { #pavlou-damage-bands }

The Pavlou damage-band variant approximates the local slope of the
damage curve within each band $[D_l,D_u]$. After the first Miner increment,
the multiplier on the Miner increment is
$(D_u-D_l)/(D_u^{1/q_j}-D_l^{1/q_j})$. Choose ascending band endpoints
that cover your damage interval.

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

[Worked examples](examples.md) · [Area overview](../../stress-life.md)
