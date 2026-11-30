# Crack propagation

Use MPa for stress, mm for crack dimensions, MPa √mm for stress intensity
and mm/cycle for growth rates in the examples. Fit material coefficients
in the same units. Choose a geometry and reference stress before applying
the growth law at each crack-front point.

## Paris law and its extensions

Fit or evaluate classical, Walker and piecewise Paris growth curves.

[Explanation](crack-propagation/paris-walker/index.md) · [Worked examples](crack-propagation/paris-walker/examples.md)

## NASGRO law

Evaluate closure, threshold and toughness effects and invert a growth rate for intensity.

[Explanation](crack-propagation/nasgro/index.md) · [Worked examples](crack-propagation/nasgro/examples.md)

## Crack geometries

Choose a supported load and geometry, check its validity range, and plot its crack front.

[Explanation](crack-propagation/geometries/index.md) · [Worked examples](crack-propagation/geometries/examples.md)

<span id="reading-the-geometry-factors"></span>
[Geometry factors and loading](crack-propagation/geometries/index.md#reading-the-geometry-factors).

<span id="simplified-geometry-classes"></span>
[Simplified geometry classes](crack-propagation/geometries/index.md#simplified-geometry-classes).

<span id="geometry-svgs-and-worked-constructors"></span>
[Geometry SVGs and worked constructors](crack-propagation/geometries/examples.md#geometry-svgs-and-worked-constructors).

## Crack propagation analysis

Choose a cycle spectrum or an ordered load history.

### Simplified growth from a cycle spectrum

Estimate growth from stress ranges and counts using a legacy geometry and Paris or Walker law.

[Explanation](crack-propagation/simplified-growth/index.md) · [Worked examples](crack-propagation/simplified-growth/examples.md)

### Ordered tensile growth

Advance a crack under tensile load blocks and estimate remaining life for a specified continuation.

[Explanation](crack-propagation/ordered-growth/index.md) · [Worked examples](crack-propagation/ordered-growth/examples.md)
