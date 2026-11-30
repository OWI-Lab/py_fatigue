# Ordered tensile growth

Supply the loading history as ordered blocks with minimum and maximum
tensile stress and a cycle count. At accepted states the solver records
the crack dimensions and each tip's intensity. `spectrum_exhausted`
means the supplied history ended. At a toughness or geometry stop,
the history gives the last accepted point. To estimate additional life,
extend the schedule with a justified future load sequence.

[Worked examples](examples.md) · [Area overview](../../crack-propagation.md)
