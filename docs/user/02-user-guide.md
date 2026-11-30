# Python guide { #user-guide }

Use this guide with the v3.1 API. If you are new to Py-Fatigue,
[calculate your first Miner damage total](01-absolute-noob.md). For changes
to material and geometry imports, see the [migration guide](migrate-v3.md).

## Cycle counting

[Count stress cycles and recover residuals](guide/cycle-counting.md).
Interpret rainflow matrices and histograms, then compare consecutive
counting windows with a count of the complete history.

## Mean stress correction

[Choose a mean stress correction](guide/mean-stress.md). Compare
DNV-RP-C203, Walker, SWT, and the forward and inverse Goodman–Haigh
calculations.

## Stress-life fatigue

[Build an S–N curve and accumulate damage](guide/stress-life.md).
Compare Miner damage and the implemented nonlinear models under
different load sequences.

## Crack propagation

[Choose a curve, geometry and solver](guide/crack-propagation.md).
Evaluate Paris, Walker and NASGRO rates and reproduce simplified
and ordered crack growth analyses.

## Examples

- [Cycle counting topics and examples](guide/cycle-counting.md)
- [Mean stress correction topics and examples](guide/mean-stress.md)
- [Stress-life fatigue topics and examples](guide/stress-life.md)
- [Crack propagation topics and examples](guide/crack-propagation.md)
- [Run the example notebooks](examples/08-example-notebooks.md)

[API reference](../api/01-index.md) · [Background and glossary](additional/01-index.md)
· [MCP guide](../mcp/01-overview.md)
