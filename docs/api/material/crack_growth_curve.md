# crack_growth_curve

!!! abstract "Overview"

    Evaluate Paris, piecewise Paris, Walker and NASGRO crack growth laws.

Construct piecewise Paris curves with `ParisCurve.from_knee_points`.
Each segment is linear in log stress-intensity range and log growth rate.
The first and last knees set the threshold and critical intensity.

Paris and Walker take a stress-intensity range, ΔK, and expose an
inverse through `get_sif`. NASGRO also needs the crack dimension and
both stress extrema expressed as stress intensities. Its native rate
law includes Newman's crack closure, the threshold and toughness terms.
See the [ordered crack growth material inputs](../damage/ordered_crack_growth.md#material-inputs).

Use `NasgroCurve.get_sif(rate, length=a, stress_ratio=R)` to recover
ΔK at a specified crack dimension and load ratio. Omit `length`
for the long-crack limit. The returned range is in MPa √mm. For a
positive rate, recover the endpoints as `K_max = ΔK / (1 - R)`
and `K_min = R * K_max`.

The curve plots default to logarithmic scales on both axes. For NASGRO,
use `scale="semilogx"` to display zero rates below the threshold.

::: py_fatigue.material.crack_growth_curve.ParisCurve

::: py_fatigue.material.crack_growth_curve.WalkerCurve

::: py_fatigue.material.crack_growth_curve.NasgroCurve
