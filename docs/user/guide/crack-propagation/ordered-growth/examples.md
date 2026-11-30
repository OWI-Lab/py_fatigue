# Worked examples · Ordered tensile growth

[Read the explanation](index.md).

```python
from py_fatigue.crack_growth import LoadBlock, simulate_crack_growth
from py_fatigue.geometry.plate import CenterThroughCrack
from py_fatigue.material.crack_growth_curve import NasgroCurve

crack = CenterThroughCrack(half_width=50, half_length=5)
curve = NasgroCurve(
    coefficient=1e-10, exponent=2, p=0.5, q=1, threshold_zero=25,
    threshold_fanning=0, toughness=500, constraint=2, peak_to_flow=0.3,
)
loads = [LoadBlock(0, 40, 8.5), LoadBlock(10, 50, 10)]
controls = dict(
    max_cycle_step=1.0, length_tolerance=1e-6,
    cycle_tolerance=1e-4, max_trials=4000,
)
result = simulate_crack_growth(crack, curve, loads, **controls)
print(result.termination, result.final_cycles, result.history[-1].sizes)

forecast = simulate_crack_growth(
    crack, curve, [*loads, LoadBlock(10, 120, 2000)], **controls
)
print(forecast.termination, forecast.final_cycles - result.final_cycles)
fig, ax = crack.plot(result=forecast)
```

The two observed blocks complete 18.5 cycles at a half-length of about
5.000037 mm. The illustrative continuation cycles between 10 and 120 MPa.
The calculation ends at the toughness limit with about 944.73 cycles
remaining after subtracting the 18.5 cycles already applied. The
estimate is conditional on that continuation.

[Ordered plate example](../../../../33-ordered_crack_growth.html) ·
[History to failure](../../../../34-synthetic_signal_to_failure.html) ·
[Through-crack cases](../../../../35-through_crack_growth.html) ·
[Surface-crack cases](../../../../36-surface_crack_growth.html).

[Full ordered growth walkthrough](../../../examples/07-ordered-crack-growth.md).
