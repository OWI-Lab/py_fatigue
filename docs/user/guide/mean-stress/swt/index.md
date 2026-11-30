# Smith–Watson–Topper

For each cycle use the [mean stress](../../../additional/glossary.md#mean-stress)
$M$ and [stress amplitude](../../../additional/glossary.md#stress-amplitudes)
$A=\Delta\sigma/2$. The extrema are $\sigma_{\max}=M+A$ and
$\sigma_{\min}=M-A$. The [load ratio](../../../additional/glossary.md#load-ratio)
is $R=(M-A)/(M+A)$ when $M+A\ne0$. For $R\ne1$,
$M=A(1+R)/(1-R)$. Use the same stress units for all inputs.

The original SWT parameter combines maximum stress with strain amplitude.
The implemented stress-only form corresponds to Walker at $\gamma=1/2$,
giving $S_\mathrm{SWT}=\sqrt{\sigma_\max\sigma_a}$. Use `"SWT"`
for this elastic stress-based convention and the matching material data.
[Smith, Watson and Topper, 1970](https://www.researchgate.net/publication/309476268_A_stress-strain_function_for_the_fatigue_of_metals_stress-strain_function_for_metal_fatigue_including_mean_stress_effect).



[Mean stress API](../../../../api/stress/mean_stress.md).

For elastic uniaxial loading, strain amplitude is $\varepsilon_a=A/E$,
where $E$ is Young's modulus. SWT uses
$P_{\rm SWT}=\sigma_{\max}\varepsilon_a$, so the stress-equivalent
ordinate is $\sqrt{E P_{\rm SWT}}=\sqrt{(M+A)A}$. Equivalently, for
positive maximum stress it is $A\sqrt{2/(1-R)}$.
Use a strain–life formulation for material behavior where the elastic
relation is inadequate. The package correction uses the stress-only
ordinate directly.

![Smith–Watson–Topper at fixed input amplitude](../../../../_static/_img/handbook/swt.svg)

The curve rises with the maximum stress at fixed amplitude. At zero mean stress, the stress-equivalent ordinate equals 60 MPa.

## Worked example

These four rows represent 50 cycles in an already resolved spectrum. The example
uses MPa for ranges, means, and strength.

```python
import matplotlib.pyplot as plt
import numpy as np
from py_fatigue import CycleCount

spectrum = CycleCount(
    count_cycle=np.array([10.0, 20.0, 10.0, 10.0]),
    stress_range=np.array([30.0, 60.0, 50.0, 60.0]),
    mean_stress=np.array([-10.0, -10.0, 30.0, 65.0]),
    lffd_solved=True,
)
corrected = spectrum.mean_stress_correction("SWT")
fig, ax = plt.subplots()
ax.scatter(spectrum.mean_stress, spectrum.stress_range, label="Original")
ax.scatter(corrected.mean_stress, corrected.stress_range, label="Corrected")
ax.set(xlabel="Mean stress (MPa)", ylabel="Stress ordinate (MPa)")
ax.legend()
```

The plotted ordinate is the stress-only SWT equivalent stress.

[Open lesson 21](../../../../21-mean_stress_and_equivalent_loads.html). The notebook applies the corrections to a combined spectrum and compares the resulting Miner damage and equivalent loads.

<iframe class="docs-notebook" src="../../../../21-mean_stress_and_equivalent_loads.html" title="Worked mean stress corrections" loading="lazy"></iframe>
