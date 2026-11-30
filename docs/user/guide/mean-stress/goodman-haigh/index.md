# Goodman–Haigh

For an ultimate tensile strength $S_u$ and exponent $h$, translate a cycle
to the fully reversed condition ($R=-1$) by calculating

$$
A_{-1}=\frac{\sigma_a}{1-(\sigma_m/S_u)^h}.
$$

The linear Goodman line uses $h=1$, and the Gerber parabola uses $h=2$.
The `CycleCount` selectors `"soderberg"` and `"morrow"` use the linear
form with yield strength and true fracture strength, respectively, passed
as `ult_s`. Use `"haigh"` with `correction_exponent=h` for a fitted
exponent.
Use a calibrated exponent and a mean-stress domain where the denominator
is positive and the power is real. The low-level routine returns
amplitudes and means. The `CycleCount` interface stores twice the
amplitude as the corrected range.



[Mean stress API](../../../../api/stress/mean_stress.md).

[Worked examples](examples.md) · [Area overview](../../mean-stress.md)
