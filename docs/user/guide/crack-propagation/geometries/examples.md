# Worked examples · Crack geometries

[Read the explanation](index.md).

## Geometry SVGs and worked constructors

The visual gallery in lesson 31 calls `.plot()` for each concrete
geometry and outputs its SVG. The notebook lists example dimensions
and demonstrates K evaluation at one stress for every ordered geometry.
The [manual-matched schematics](../../../../api/damage/ordered_crack_growth.md#nasfla-geometry-schematics)
show the corresponding NASFLA dimension conventions.
The underlying reference is the August 2022 catalog, Figures 2.2.4,
2.2.6 and 2.2.49–2.2.56. [SwRI NASFLA geometry catalog](https://www.swri.org/sites/default/files/industries/k-solutions-nasgro-manual.pdf).

```python
from io import BytesIO
from py_fatigue.geometry.cylinder import RoundBarSurfaceCrack

crack = RoundBarSurfaceCrack(diameter=20.0, depth=2.0)
print(crack.stress_intensity(45.0))
fig, ax = crack.plot()
svg = BytesIO()
fig.savefig(svg, format="svg", bbox_inches="tight")
```

Match each schematic tab with its load definition and validity range
before using it in a calculation.

- Through cracks · [TC01](index.md#tc01), [TC02](index.md#tc02),
  [TC06](index.md#tc06), [TC07](index.md#tc07), [TC08](index.md#tc08).
- Surface cracks · [SC01](index.md#sc01), [SC05](index.md#sc05),
  [SC07](index.md#sc07), [SC08](index.md#sc08), [SC11](index.md#sc11).
- Legacy and schematic classes · [simplified geometries](index.md#simplified-geometry-classes).

<iframe class="docs-notebook" src="../../../../31-plate_stress_intensity.html" title="Stress intensity and SVG schematics by geometry" loading="lazy"></iframe>
