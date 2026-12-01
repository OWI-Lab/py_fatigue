---
title: Py-Fatigue for fatigue damage assessment and crack growth prediction
tags:
  - Python
  - fatigue
  - rainflow counting
  - crack growth
  - structural health monitoring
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

Repeated loading can damage a structure and extend small cracks even when
individual loads are well below what would cause immediate failure. Py-Fatigue
is an open-source Python package that turns measured or simulated stress
histories into estimates of accumulated fatigue damage. Given an initial
crack, it can also estimate how the crack grows under a sequence of loads.
The software was developed for offshore wind turbine monitoring, where
sensors can record years of data.

# Statement of need

Offshore wind monitoring systems commonly store measurements in ten-minute
windows. A stress excursion can begin in one window and end several windows
later. For example, a change in wind direction can shift the average bending
stress over much longer periods. Counting the windows separately can therefore
change the range and frequency of the counted cycles. Rare large excursions
matter because their estimated damage increases nonlinearly with stress
range [@marsh2016; @sadeghi2023].

A curve relating stress range to cycles to failure (an S–N curve) supports
estimates of accumulated damage. An initial defect and ordered loads
support estimates of crack growth. Py-Fatigue exposes cycle counts,
material inputs and crack histories so researchers can inspect how changes
in the model or the loads affect the results.

# State of the field

The Python package `rainflow` extracts and counts cycles according to ASTM
E1049-85 [@janiszewski2023; @astm2017]. Bosch Research's pyLife offers
incremental rainflow counting and a broader set of component fatigue
methods, including S–N analysis and methods based on the FKM guideline
[@bosch2026]. Py-Fatigue was designed for independently processed monitoring
windows whose summaries can be stored, reloaded and combined over a period
selected later. Combining those summaries requires a data representation
that carries boundary information from counting to damage estimation.
Py-Fatigue implements these pieces together so each monitoring study can
reuse the representation and its aggregation rules.

For fracture mechanics, the licensed NASGRO suite provides extensive
geometry and material libraries as well as load-interaction models
[@swriNasgro]. Py-Fatigue implements a smaller set of documented
linear-elastic solutions and growth laws in an open Python workflow,
with material parameters supplied by the researcher.

# Software design

Py-Fatigue stores rainflow cycle counts by stress range and mean stress
together with the ordered turning points left at the ends of each window.
The counts can be serialized as sparse histograms with large outlying
cycles retained separately. Joining consecutive windows replaces their
original half cycles with cycles counted from the combined turning
points. Storing those points allows repeated aggregations without rereading
the raw samples. The recorded cycle means let researchers compare mean-stress
corrections before estimating damage with the Palmgren–Miner rule
[@miner1945] or a nonlinear accumulation model.

Crack propagation uses ordered load blocks because a histogram cannot
recover the chronology of loading. Each block gives minimum and maximum
stress and a cycle count. A single adaptive solver advances the crack using
the chosen geometry's stress intensity and the chosen material law. The
available laws include Paris, piecewise Paris, Walker and NASGRO
[@paris1963; @walker1970; @mettu1999]. Keeping the geometry and material
law separate lets researchers compare models with the same loads and
integration settings. The solver records the crack's evolution and
distinguishes between exhausting the supplied loads, reaching a toughness
limit and leaving the documented domain of a geometry solution.

Version 3.1.0 ships Rust kernels for rainflow counting and crack growth in
Python wheels. The kernels can be tested independently of their Python
bindings. Regression tests compare the native rainflow results with the
previous implementation. Python handles array and table interfaces,
serialization and plotting.

# Research impact statement

Earlier versions were described in the Open-source Scientific Computing in
Structural Dynamics proceedings [@dantuono2023; @mujtaba2025]. @sadeghi2023
used Py-Fatigue to quantify low-frequency fatigue in offshore turbine
foundations. For the site studied and an S–N slope of five, low-frequency
cycles contributed up to 65% of the estimated fatigue damage. Independently,
@mccauley2026 used Py-Fatigue to compare fatigue damage computed from
measured and predicted tower bending moments on the TetraSpar floating wind
turbine demonstrator.

The [cycle-counting examples](https://py-fatigue.dev/3.1.0/user/guide/cycle-counting/examples.html#residual-concatenation)
reproduce the effect of a window boundary without requiring access to
monitoring data. In one synthetic history, counting two windows independently
gives 31.92% less Miner damage than counting the entire record. Recounting the
retained turning points recovers the whole-record damage for that example.
A center-crack regression matches a published constant-amplitude life
prediction for 7075-T6 aluminium within 0.3% [@zivojinovic2011]. A
surface-crack regression using the reported fixed-ratio Walker law
matches four pre-breakthrough depth estimates for NASA/FLAGRO specimen
5576 within 0.01 in [@stallworth1989]. See the
[crack-growth reference](https://py-fatigue.dev/3.1.0/api/damage/crack-growth.html#scope-of-validation)
for the benchmark conditions and the scope of each comparison.

# AI usage disclosure

OpenAI Codex (GPT-6) drafted the manuscript, compiled the bibliography
and configured the PDF workflow. Codex checked the technical claims
against the cited sources, release documentation and regression tests,
and compiled the PDF with the Open Journals renderer.

<!-- Before submission, record any earlier AI use in software or documentation
and add the authors' verification of the AI-assisted work after review. -->

# Acknowledgements

Py-Fatigue was originally developed within the MAXWind project, funded
through Belgium's Energy Transition Fund by the Federal Public Service
Economy, SMEs, Self-Employed and Energy. [MAXWind project](https://www.owi-lab.be/projects/maxwind)

# References
