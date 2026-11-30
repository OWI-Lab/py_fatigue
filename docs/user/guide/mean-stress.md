# Mean stress correction

A cycle with the same range can cause different damage at a different
mean stress. Use the correction and reference load ratio associated
with your S–N data. Resolve residuals before correcting a combined spectrum.
Define $\sigma_a=\Delta\sigma/2$, $\sigma_m$ as the mean,
$\sigma_\max=\sigma_m+\sigma_a$, and $R=\sigma_\min/\sigma_\max$.
Use the same stress units for inputs and material strength.

## DNV-RP-C203

For a cycle crossing zero stress, the compression-relief factor and
corrected range are

$$
f_m=\frac{\sigma_\max+f|\sigma_\min|}{\sigma_\max+|\sigma_\min|},
\qquad \Delta\sigma_\mathrm{corr}=f_m\Delta\sigma.
$$

The implementation caps $f_m$ at one and uses one for fully tensile cycles.
For detail factor $f=0.8$, it floors the result at 0.8. For $f=0.6$,
values below 0.6 are set to zero. For a wholly compressive cycle these
branches give 0.8 and zero, respectively. Select the factor for the detail
and residual-stress conditions specified by your applicable edition.
The API selector is `"DNVGL-RP-C203"`.
[DNV-RP-C203](https://www.dnv.com/energy/standards-guidelines/dnv-rp-c203-fatigue-design-of-offshore-steel-structures/).

## Walker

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

## Smith–Watson–Topper

The original SWT parameter combines maximum stress with strain amplitude.
The implemented stress-only form corresponds to Walker at $\gamma=1/2$,
giving $S_\mathrm{SWT}=\sqrt{\sigma_\max\sigma_a}$. Use `"SWT"`
for this elastic stress-based convention and the matching material data.
[Smith, Watson and Topper, 1970](https://www.researchgate.net/publication/309476268_A_stress-strain_function_for_the_fatigue_of_metals_stress-strain_function_for_metal_fatigue_including_mean_stress_effect).

## Goodman–Haigh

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

## Inverse Goodman–Haigh

For a target ratio $R_*$, preserve $A_{-1}$ on the same constant-life
Haigh curve. Solve for $A_*$ and then recover the target mean $M_*$.

$$
A_*=A_{-1}\left[1-\left(M_*/S_u\right)^h\right],\qquad
M_*=\frac{1+R_*}{1-R_*}A_*.
$$

For the tensile maxima in this example, take $-1\le R_*<1$. The fully
reversed and linear paths are analytical. The general path solves the
implicit equation in Rust. At other input extrema, the nonlinear path
bypasses the root solve for $\sigma_\max\le0$. The low-level function
returns rows in the order of the supplied ratios and columns in the
order of the input cycles. Give `CycleCount.mean_stress_correction` one
target ratio when you want one corrected spectrum.

```python
from py_fatigue.mean_stress.corrections import goodman_haigh_mean_stress_correction

amplitude, mean = goodman_haigh_mean_stress_correction(
    [40.0, 80.0], [50.0, 90.0], [-1.0, 0.2], 400.0, 2.0
)
print(2 * amplitude, mean)
```

Lesson 21 applies all five workflows to the same recovered spectrum and
compares ranges, Miner damage and equivalent loads with a common example
curve. Comparing actual life requires coefficients fitted to each
correction's reference convention. [Open lesson 21](../../21-mean_stress_and_equivalent_loads.html)
· [Mean stress API](../../api/stress/mean_stress.md).

<iframe class="docs-notebook" src="../../21-mean_stress_and_equivalent_loads.html" title="Mean stress model comparison" loading="lazy"></iframe>
