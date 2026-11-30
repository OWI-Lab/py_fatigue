# Walker

Walker combines the maximum stress with the amplitude using a fitted
mean-stress sensitivity $\gamma$. For tensile maxima, the implemented
equivalent ordinate is

$$
S_\mathrm{W}=\sigma_\max^{1-\gamma}\sigma_a^\gamma .
$$

Use data at multiple stress ratios to establish $\gamma$. The package's
`"Walker"` selector stores this ordinate in `stress_range`. Compare the
reference convention and units of the material fit before using the
result with an S–N curve. Fractional powers of negative maxima fall
outside the real-valued expression. The implementation replaces NaN
results with zero. [Walker, ASTM STP 462](https://doi.org/10.1520/STP32032S).



[Mean stress API](../../../../api/stress/mean_stress.md).

[Worked examples](examples.md) · [Area overview](../../mean-stress.md)
