---
title: "Py-Fatigue: A Python–Rust library for computational fatigue analysis and crack growth prediction"
tags:
  - Python
  - Rust
  - fatigue
  - rainflow counting
  - stress–life analysis
  - crack growth
authors:
  - name: Pietro D'Antuono
    orcid: 0000-0002-3198-3789
    affiliation: 1
    corresponding: true
  - name: Wout Weijtjens
    orcid: 0000-0003-4068-8818
    affiliation: 1
  - name: Christof Devriendt
    orcid: 0000-0001-7041-9948
    affiliation: 1
affiliations:
  - name: OWI-Lab, Vrije Universiteit Brussel, Brussels, Belgium
    index: 1
    ror: "006e5kg04"
date: 1 December 2026
bibliography: paper.bib
---

# Summary

Repeated loading can damage components even when each load is too small
to cause immediate failure. Py-Fatigue is an open-source library for
studying this process with measured or simulated stresses. It identifies
and counts cycles in a changing stress history and estimates the damage
those cycles accumulate. When the initial size of a crack is known, it
can also estimate how the crack grows under a specified load sequence.
Researchers can compare material models and loading scenarios for
components such as tubes, plates and round bars.

# Statement of need

Fatigue studies often start from variable-amplitude loads measured in
service or generated in simulations. Cycle counting reduces a sampled
stress history to the stress ranges, mean stresses and counts used in
stress–life analysis. That analysis uses an S–N curve, which relates
stress range to cycles to failure. A crack-growth study also needs an
initial flaw, a geometry and the order of loading. For example, changing
the order while keeping the same cycle counts can change the outcome of
a sequence-dependent model. Py-Fatigue exposes these inputs and results
so researchers can vary them and trace their effect on the predictions.

Long histories are often stored or processed in windows. An excursion
can span several windows, so counting windows independently can change
the estimated damage. This matters when rare, large excursions contribute
disproportionately to damage [@marsh2016]. Offshore wind monitoring,
where ten-minute records are common, is a documented example [@sadeghi2023].

# State of the field

The Python package `rainflow` extracts and counts cycles according to ASTM
E1049-85 [@janiszewski2023; @astm2017]. Bosch Research's pyLife offers
incremental rainflow counting and a broader set of component fatigue
methods, including S–N analysis and methods based on the FKM guideline
[@bosch2026]. Py-Fatigue combines cycle counting, stress–life damage and
crack propagation in one scriptable library. Its cycle summaries can be
stored independently and combined over periods chosen later. Supporting
that workflow required defining both the stored boundary information and
how to use it when combining summaries for damage estimation.

For fracture mechanics, the licensed NASGRO suite provides extensive
geometry and material libraries as well as load-interaction models
[@swriNasgro]. Py-Fatigue implements a smaller set of documented
linear-elastic solutions and growth laws in an open Python workflow,
with material parameters supplied by the researcher.

# Software design

Py-Fatigue stores rainflow counts by stress range and mean stress, along
with the turning points left after counting each window. Sparse histograms
keep large outlying cycles separately. Recounting the joined turning points
replaces the windows' original half cycles without rereading raw samples.
The recorded means support mean-stress corrections before Palmgren–Miner
damage estimation [@miner1945]. Ordered blocks also allow comparisons of
linear and nonlinear damage models.

Crack propagation requires the load order that a histogram discards. Each
block gives minimum and maximum stress and a cycle count. An adaptive
solver advances the crack using stress intensities from the geometry and
a material law. Available laws include Paris, piecewise Paris, Walker
and NASGRO [@paris1963; @walker1970; @mettu1999]. Separating geometry
and material lets researchers compare models under identical loads and
integration settings. The solver logs the crack history and reports
whether it stopped at the end of loading, at a toughness limit or at the
boundary of a geometry solution's domain.

Version 3.1.0 ships Rust kernels for rainflow counting and crack growth in
Python wheels. Python provides the public interface, array and table
operations, serialization and plotting. Tests exercise the Rust kernels
independently and check rainflow results against the previous implementation.

# Research impact statement

The worked examples use self-contained inputs. In a synthetic stress
history, counting two windows independently gives 31.92% less Miner
damage than counting the whole record. Recounting the retained turning
points recovers the whole-record result.
A stress–life example compares linear and nonlinear damage when the same
blocks are applied in ascending and descending stress order.
[Cycle-counting example](https://py-fatigue.dev/3.1.0/user/guide/cycle-counting/examples.html#residual-concatenation) ·
[Stress–life example](https://py-fatigue.dev/3.1.0/user/guide/stress-life/nonlinear-damage/index.html#worked-example)

A center-crack regression matches a published constant-amplitude life
prediction for 7075-T6 aluminium within 0.3% [@zivojinovic2011]. A
surface-crack regression using the reported fixed-ratio Walker law
matches four pre-breakthrough depth estimates for NASA/FLAGRO specimen
5576 within 0.01 in [@stallworth1989].
[Crack-growth benchmark conditions](https://py-fatigue.dev/3.1.0/api/damage/crack-growth.html#scope-of-validation)

Earlier versions were described at Open-source Scientific Computing in
Structural Dynamics [@dantuono2023; @mujtaba2025]. @sadeghi2023 used
Py-Fatigue to quantify low-frequency fatigue in offshore turbine
foundations. For the site studied and an S–N slope of five, low-frequency
cycles contributed up to 65% of estimated damage. Independently,
@mccauley2026 used the package to compare fatigue damage from measured
and predicted tower bending moments on the TetraSpar floating wind turbine.

# AI usage disclosure

OpenAI Codex (GPT-6) assisted with the Numba-to-Rust migration, code
documentation, unit tests, feature-parity tests against Numba, and the
documentation website redesign. Codex also drafted and checked the
manuscript and compiled the PDF. Pietro D'Antuono made the architectural
decisions, reviewed the work, prepared the integration tests and usage
examples, revised the manuscript, assembled the bibliography and configured
the PDF workflow.

<!-- Before submission, confirm the authors' review, editing and validation
of the AI-assisted software and documentation. -->

# Acknowledgements

Belgium's Federal Public Service Economy funded the original development of
Py-Fatigue through the Energy Transition Fund and the [MAXWind project](https://www.owi-lab.be/projects/maxwind).

# References
