# Worked examples · S–N curve models

[Read the explanation](index.md).

```python
from py_fatigue import SNCurve

# B1 free-corrosion coefficients from the repository's DNV example.
dnv = SNCurve(3, 12.436, norm="DNV-RP-C203", curve="B1", environment="Free corrosion")
multi = SNCurve([3, 5], [11.764, 15.606])
knees = SNCurve.from_knee_points(
    knee_stress=[150.0, 86.0, 56.0],
    knee_cycles=[207_880, 963_397, 7_525_202],
    endurance=7_525_202,
)
fig, ax = dnv.plot()
multi.plot(ax=ax)
knees.plot(ax=ax)
print(knees.get_stress(knees.endurance))
print(knees.get_cycles([50.0, 80.0, 120.0]))
```

## DNV-RP-C203

The B1 free-corrosion example enters one slope and intercept.
Use the tabulated values for the design detail and environment.
[Detail-class parameters](index.md#dnv-rp-c203).

## Multi-slope

The second curve overlays two Basquin segments. Read the knee where
the two lines meet. [Multi-slope construction](index.md#multi-slope).

## Knee points

The third curve passes through the three supplied stress–life pairs.
Between knees it follows a power law. [Knee-point construction](index.md#knee-points).

## Fatigue limit

The final knee specifies an endurance range of 56 MPa. A range of
50 MPa gives infinite life under this curve. [Fatigue-limit behavior](index.md#fatigue-limit).

Check the [S–N API](../../../../api/material/sn_curve.md) for inversion,
knee coordinates and plotting options. Check the source data before
using example coefficients. [DNV-RP-C203](https://www.dnv.com/energy/standards-guidelines/dnv-rp-c203-fatigue-design-of-offshore-steel-structures/).

[More S–N configurations](../../../examples/01-sn-curves.md) · [Lesson 20](../../../../20-sn_curves_and_miner_damage.html).
