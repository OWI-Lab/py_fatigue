# NASGRO law

See the glossary for [NASGRO terminology](../../../additional/glossary.md#nasgro-growth-law).

`NasgroCurve` combines crack closure, the growth threshold and acceleration
near toughness. For $0\le K_\min<K_\max<K_c$, let
$R=K_\min/K_\max$, $f=K_\mathrm{op}/K_\max$ and
$\Delta K_\mathrm{eff}=(1-f)K_\max$. Then

$$
\frac{da}{dN}
= C\Delta K_\mathrm{eff}^{n}
\frac{(1-\Delta K_\mathrm{th}/\Delta K)^p}
     {(1-K_\max/K_c)^q}.
$$

- `coefficient` and `exponent` set the rate scale and slope.
- `p` shapes the low-rate region. With $p>0$, the rate is zero at or
  below threshold. With $p=0$, the threshold term is unity.
- `toughness` sets $K_c$. The exponent `q` controls the high-rate region.
  An ordered run still checks toughness at $q=0$.
- `threshold_zero` sets the long-crack threshold at $R=0$.
  `threshold_fanning` controls the dependence on load ratio. The
  finite-length term lowers the threshold for short cracks.
- `constraint` and `peak_to_flow` control the opening fraction.
  The constraint factor ranges from one to three. The fitted peak-to-flow
  stress ratio is supplied once for the material law and held fixed.

Newman's opening model represents the part of the loading cycle for
which the crack is open. For supported ratios, the implementation uses
$f=\max(R,A_0+A_1R+A_2R^2+A_3R^3)$. The clamp keeps the effective
range within the applied range. For constraint $\alpha$ and fitted
peak-to-flow ratio $s$,

$$
\begin{aligned}
A_0 &= (0.825-0.34\alpha+0.05\alpha^2)
       \cos(\pi s/2)^{1/\alpha}, &
A_1 &= (0.415-0.071\alpha)s,\\
A_3 &= 2A_0+A_1-1, &
A_2 &= 1-A_0-A_1-A_3.
\end{aligned}
$$

The finite-length threshold is $\Delta K_0\sqrt{a/(a+a_0)}$ times
$[(1-A_0)(1-R)/(1-f)]^{1+C_\mathrm{th} R}$, with
$a_0=0.0381\,\mathrm{mm}$. The long-crack limit replaces the square-root
factor by one. Use `get_growth_rate(a, k_min, k_max)` with a crack
dimension in mm. To invert it, use `get_sif(rate, length=a, stress_ratio=R)`,
which returns $\Delta K$. Omit the inversion length for the long-crack
limit. A zero rate maps to zero intensity range in the inverse, since
the zero-growth region has no unique inverse. A positive rate outside
the attainable range below toughness raises an error.
The default rate plot uses log–log axes and shows $K_\max$ on the
horizontal axis. Paris and Walker instead plot against $\Delta K$.
Choose `scale="semilogx"` to include zero-growth points.
[NASGRO 3.0 overview](https://ntrs.nasa.gov/citations/19990028759)
· [Newman's crack-opening equation](https://ntrs.nasa.gov/citations/19840050000)
· [Ordered growth theory](../../../additional/03-understand-ordered-crack-growth.md#nasgro-growth-law).

![NASGRO rate at R = 0 between threshold and toughness](../../../../_static/_img/handbook/nasgro.svg)

The long-crack reference rises from the 25 MPa √mm threshold at
zero stress ratio. The steep upper branch approaches the supplied
toughness of 500 MPa √mm. The logarithmic rate axis displays positive
rates.


## Worked example

```python
from py_fatigue.material.crack_growth_curve import NasgroCurve

curve = NasgroCurve(
    coefficient=1e-10, exponent=2.0, p=0.5, q=1.0, threshold_zero=25.0,
    threshold_fanning=0.0, toughness=500.0, constraint=2.0, peak_to_flow=0.3,
)
rate = curve.get_growth_rate(4.0, 20.0, 100.0)
delta_k = curve.get_sif(rate, length=4.0, stress_ratio=0.2)
print(rate, delta_k)  # mm/cycle and MPa √mm
fig, ax = curve.plot(scale="semilogx")
```

[Open the notebook](../../../../32-nasgro_growth_rate.html).

<iframe class="docs-notebook" src="../../../../32-nasgro_growth_rate.html" title="NASGRO growth rate" loading="lazy"></iframe>
