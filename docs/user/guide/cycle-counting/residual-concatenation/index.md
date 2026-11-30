# Residual concatenation

Keep consecutive windows in chronological order with compatible units,
counting conventions and bins. Add their `CycleCount` objects to combine
their spectra and retain the residual sequence. Call `solve_lffd()` on
the sum to replace the original residual counts with counts from the
combined residual signal. For four-point rainflow, pass
`rainflow_method="fourpoint"` both when creating each `CycleCount` and
when resolving the sum.

[Worked examples](examples.md) · [Area overview](../../cycle-counting.md)
