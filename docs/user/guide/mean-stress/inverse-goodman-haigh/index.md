# Inverse Goodman–Haigh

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

[Mean stress API](../../../../api/stress/mean_stress.md).

[Worked examples](examples.md) · [Area overview](../../mean-stress.md)
