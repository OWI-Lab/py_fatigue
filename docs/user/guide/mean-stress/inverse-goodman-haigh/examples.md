# Worked examples · Inverse Goodman–Haigh

[Read the explanation](index.md).

These four cycles represent an already resolved spectrum. The example
uses MPa for ranges, means, and strength.

```python
import matplotlib.pyplot as plt
import numpy as np
from py_fatigue import CycleCount

spectrum = CycleCount(
    count_cycle=np.array([1.0, 2.0, 1.0, 1.0]),
    stress_range=np.array([30.0, 60.0, 50.0, 60.0]),
    mean_stress=np.array([-10.0, -10.0, 30.0, 65.0]),
    lffd_solved=True,
)
corrected = spectrum.mean_stress_correction("gerber", ult_s=400.0, r_out=0.2)
fig, ax = plt.subplots()
ax.scatter(spectrum.mean_stress, spectrum.stress_range, label="Original")
ax.scatter(corrected.mean_stress, corrected.stress_range, label="Corrected")
ax.set(xlabel="Mean stress (MPa)", ylabel="Stress ordinate (MPa)")
ax.legend()
```

The corrected cycles have the target ratio $R=0.2$.

## Compare two target ratios

```python
from py_fatigue.mean_stress.corrections import goodman_haigh_mean_stress_correction

amplitude, mean = goodman_haigh_mean_stress_correction(
    [40.0, 80.0], [50.0, 90.0], [-1.0, 0.2], 400.0, 2.0
)
print(2 * amplitude, mean)
```



[Compare all five workflows in lesson 21](../../../../21-mean_stress_and_equivalent_loads.html).
