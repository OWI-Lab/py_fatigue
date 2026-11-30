# Worked examples · Goodman–Haigh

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
corrected = spectrum.mean_stress_correction("goodman", ult_s=400.0, r_out=-1.0)
fig, ax = plt.subplots()
ax.scatter(spectrum.mean_stress, spectrum.stress_range, label="Original")
ax.scatter(corrected.mean_stress, corrected.stress_range, label="Corrected")
ax.set(xlabel="Mean stress (MPa)", ylabel="Stress ordinate (MPa)")
ax.legend()
```

All corrected means are zero at the fully reversed reference ratio.

[Compare all five workflows in lesson 21](../../../../21-mean_stress_and_equivalent_loads.html).
