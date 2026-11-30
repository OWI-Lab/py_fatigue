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

::: py_fatigue.material.crack_growth_curve.ParisCurve

::: py_fatigue.material.crack_growth_curve.WalkerCurve

::: py_fatigue.material.crack_growth_curve.NasgroCurve
