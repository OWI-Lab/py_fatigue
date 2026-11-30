# Paris law and its extensions

## Classical Paris

Classical Paris growth follows $da/dN=C(\Delta K)^m$, with
$\Delta K=K_\max-K_\min$. The coefficient $C$ depends on the units and on
the exponent $m$. Use the fit over its calibrated Paris regime. Py-Fatigue
also accepts threshold and critical ranges. Its rate is zero below the
threshold and infinite above the critical range.

## Walker

`WalkerCurve` multiplies each Paris coefficient by
$(1-R)^{-m(1-\gamma)}$, where $R$ is the reference load ratio supplied to
the curve and $\gamma$ is the fitted Walker exponent. Its range limits
are also scaled by $(1-R)^{1-\gamma}$. At $R=0$ the correction is unity.

## Piecewise Paris

A piecewise Paris curve interpolates consecutive rates in log–log space.
For adjoining knee points $(K_i,g_i)$ and $(K_{i+1},g_{i+1})$, a segment
has $m_i=\log(g_{i+1}/g_i)/\log(K_{i+1}/K_i)$ and
$C_i=g_i/K_i^{m_i}$. Its first and last knees set the threshold and
critical ranges for the piecewise curve.

[Crack growth curve API](../../../../api/material/crack_growth_curve.md)
· [Paris and Erdogan](https://doi.org/10.1115/1.3656900)
· [Walker, ASTM STP 462](https://doi.org/10.1520/STP32032S).

[Worked examples](examples.md) · [Area overview](../../crack-propagation.md)
