# Mean stress correction

A cycle with the same range can cause different damage at a different
mean stress. Use the correction and reference load ratio associated
with your S–N data. Resolve residuals before correcting a combined spectrum.
Define $\sigma_a=\Delta\sigma/2$, $\sigma_m$ as the mean,
$\sigma_\max=\sigma_m+\sigma_a$, and $R=\sigma_\min/\sigma_\max$.
Use the same stress units for inputs and material strength.

## DNV-RP-C203

Apply the compression relief allowed for the selected fatigue detail.

[Explanation](mean-stress/dnv/index.md) · [Worked examples](mean-stress/dnv/examples.md)

## Walker

Use a fitted exponent to combine maximum stress and stress amplitude.

[Explanation](mean-stress/walker/index.md) · [Worked examples](mean-stress/walker/examples.md)

## Smith–Watson–Topper

Calculate the stress-only equivalent of the Smith–Watson–Topper parameter.

[Explanation](mean-stress/swt/index.md) · [Worked examples](mean-stress/swt/examples.md)

## Goodman–Haigh

Translate cycles to the fully reversed reference ratio.

[Explanation](mean-stress/goodman-haigh/index.md) · [Worked examples](mean-stress/goodman-haigh/examples.md)

## Inverse Goodman–Haigh

Translate cycles to a specified ratio on the same constant-life curve.

[Explanation](mean-stress/inverse-goodman-haigh/index.md) · [Worked examples](mean-stress/inverse-goodman-haigh/examples.md)

## Compare corrections

[Open the notebook](../../21-mean_stress_and_equivalent_loads.html).

<iframe class="docs-notebook" src="../../21-mean_stress_and_equivalent_loads.html" title="Mean stress model comparison" loading="lazy"></iframe>

[Earlier mean stress examples](../examples/05-correct-for-mean-stress.md).
