# S–N curve models

An S–N curve maps stress range to cycles to failure. In each Basquin
segment, $N=10^b(\Delta\sigma)^{-m}$, where $b$ is the base-ten intercept
and $m$ is the positive inverse slope. The curve's stress units must
match the material coefficients and counted spectrum.

## DNV-RP-C203

Choose the tabulated detail class, environment and
applicable edition. Enter the slopes and log intercepts explicitly.
The metadata fields label an analysis. Apply any required thickness
and environment adjustments specified for the detail.
## Multi-slope

Pass paired arrays of slopes and intercepts. The
adjacent lines intersect at the transition between branches.
## Knee points

Pass corresponding stress ranges and lives to
`SNCurve.from_knee_points`. It interpolates each consecutive pair
in log–log space.
## Fatigue limit

Set `endurance` to a finite cycle count only where
the model calls for a fatigue limit. Use `get_stress(endurance)` to
find the corresponding range. The finite-slope branch applies at the
boundary, subject to numerical rounding. `get_cycles` returns infinity
when the Basquin life exceeds `endurance`.

[Worked examples](examples.md) · [Area overview](../../stress-life.md)
