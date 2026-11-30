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

- [1. S–N curves](examples/01-sn-curves.md)
- [2. Crack growth curves](examples/02-crack-growth-curves.md)
- [3. Count stress cycles](examples/03-count-stress-cycles.md)
- [4. Combine cycle counts](examples/04-combine-cycle-counts.md)
- [5. Correct for mean stress](examples/05-correct-for-mean-stress.md)
- [6. Calculate stress–life damage](examples/06-stress-life-damage.md)
- [7. Simulate ordered crack growth](examples/07-ordered-crack-growth.md)
- [8. Run the example notebooks](examples/08-example-notebooks.md)

[API reference](../api/01-index.md) · [Background and glossary](additional/01-index.md)
· [MCP guide](../mcp/01-overview.md)
