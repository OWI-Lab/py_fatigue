# DNV-RP-C203

For a cycle crossing zero stress, the compression-relief factor and
corrected range are

$$
f_m=\frac{\sigma_\max+f|\sigma_\min|}{\sigma_\max+|\sigma_\min|},
\qquad \Delta\sigma_\mathrm{corr}=f_m\Delta\sigma.
$$

The implementation caps $f_m$ at one and uses one for fully tensile cycles.
For detail factor $f=0.8$, it floors the result at 0.8. For $f=0.6$,
values below 0.6 are set to zero. For a wholly compressive cycle these
branches give 0.8 and zero, respectively. Select the factor for the detail
and residual-stress conditions specified by your applicable edition.
The API selector is `"DNVGL-RP-C203"`.
[DNV-RP-C203](https://www.dnv.com/energy/standards-guidelines/dnv-rp-c203-fatigue-design-of-offshore-steel-structures/).



[Mean stress API](../../../../api/stress/mean_stress.md).

[Worked examples](examples.md) · [Area overview](../../mean-stress.md)
