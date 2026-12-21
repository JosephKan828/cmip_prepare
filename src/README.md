# CMIP7 Group 6 diagnostics

These functions implement the pilot settings in `CMIP7_protocol.pdf`, pages 1–6.
Import them from the repository root with `from src import M0, M1, M2, M3, M4, M5`.
Each module's opening docstring lists its required preprocessing. All calculations
run on supplied arrays or tables. Only `M5.archive` writes files.

Use NumPy, SciPy, pandas and xarray, plus cftime for nonstandard calendars,
a NetCDF backend (h5netcdf in these examples) for archiving and Matplotlib for plotting. The local
`atmos-env` environment provides these packages. Run the synthetic checks from
the project root with `python -m pytest -q tests/test_protocol.py`.

| Module | Main inputs | Main results |
| --- | --- | --- |
| [M0](M0.py) | One prepared run or reference | Field inventory, climatologies and weighted regional means |
| [M1](M1.py) | Gap-free anomalies with global longitude | Spectra, cross-spectra, band masks, filtered fields, speeds, maps and skill |
| [M2](M2.py) | Filtered indices and matched responses | Lag regressions, propagation, event intervals, EOFs and phase composites |
| [M3](M3.py) | Moisture, rainfall, profiles, surface pressure and ocean mask | RHCP, CRH, adjustment time, NGMS, GEF and amplitude ratios |
| [M4](M4.py) | Coincident pressure-level fields and fluxes, then regressed terms | Moisture and MSE budgets, residuals, projections and regime metrics |
| [M5](M5.py) | Matched run metrics and whole year or season blocks | Equal-model statistics, associations, uncertainty, warming responses and archives |

## Preparing arrays

Use decoded `time`, `lat`, `lon` and `plev` dimension coordinates. Choose an
observationally matched historical interval, preferably at least 20 years.
Keep calendars and gaps explicit. FFTs require complete records. Supply
increasing longitudes without a cyclic duplicate. The common starting grid
is 2.5° with at least 25°S–25°N retained for maps. Pass `area=areacella`
where supported, especially on irregular grids. Model and reference grids
must match for comparisons and EOF projection.

Maintain three versions of the fields where needed.

1. Use physical values for climatology and conditional rain statistics.
2. For wave work remove the seasonal cycle and apply any chosen detrending
   upstream. Record these choices. Keep complete all-season records through
   filtering and create winter subsets by reference date during regression.
3. For budgets retain simultaneous physical fields at the finest available
   cadence. Use SI units, including kg m⁻² s⁻¹ for rain, Pa for pressure,
   Pa s⁻¹ for omega and metres for geopotential height. Apply anomalies
   and temporal processing to the resulting terms.

## Daily rain example

The example takes prepared xarray Datasets `raw` and `anom` and a matching
observed rain regression `observed_hov`. Run the same calculation on the
reference first. `edge_days=100` is a configurable exclusion window.
Inspect sensitivity to the edge choice and to longer spectral segments.

```python
from src import M0, M1, M2, M3, M4, M5

inventory = M0.availability(raw)
means = M0.climatology(raw)
rain = anom.pr
spectra = M1.spectra(rain)
masks = M1.wave_masks(spectra)
mjo = M1.metrics(spectra, "MJO")
kelvin = M1.wave_filter(rain, "Kelvin", edge_days=100)
maps = M1.activity(kelvin, by="season")
kelvin_hov = M2.longitude_lag(
    rain.sel(time=kelvin.time), M2.local_index(kelvin), range(-10, 11)
)

def winter_hov(pr):
    band = M1.time_filter(pr, (20, 100), edge_days=100)
    return M2.longitude_lag(
        pr.sel(time=band.time), M2.local_index(band), months=M0.WINTER
    )

hov = winter_hov(rain)
score = M2.mc_score(hov, observed_hov)
ridge = M2.ridge_speed(hov)
(hov * M0.DAY).plot.contourf(x="lon", y="lag", center=0)
```

Use `M1.spectra(-anom.rlut, anom.ua.sel(plev=85000, drop=True))` for
convection–wind coherence. The available modes are `MJO`, `Kelvin`, `ER`,
`MRG`, `EIG`, `WIG1` and `WIG2`. Masks can overlap. Spectral metrics use
the prescribed parity. Full-record filtering retains both parities for maps.
The default spectral ridge is connected power above half the band peak.
Inspect the result or pass a Boolean `ridge`. The longitude–lag speed uses
the longest continuous run of rain peaks and can differ from the spectral
speed. Check `in_ridge`, `n` and `r` before interpreting it.

Pass profile anomalies to `M2.longitude_lag` for pressure sections or
`M2.lag_regression` for full maps. For a within-mode response pass matching
band-filtered fields and `response="within-mode"`. For event intervals,
supply `spacing_days` appropriate for the wave. Process large arrays by
variable or level, preserving full time and longitude axes for the FFT.
The filters, EOF decomposition and pooled percentile calculation use memory
proportional to the input data.

## Moisture, budgets and B5

For a native pressure-level Dataset `d` and fully covering `bounds(plev, bnds)`,
compute the products before temporal aggregation. Profile endpoints for
point-level quadrature must span the integration range. Check `column_mass`
for missing coverage. With layer bounds, supply valid means over each
exposed portion of a partial layer.

```python
energy = M3.static_energy(d.ta, d.zg, d.hus)
moisture = M3.moisture(d.hus, d.ta, d.ps, bounds=bounds)
q_budget = M4.moisture_budget(d.hus, d.ua, d.va, d.wap)
mse = M4.mse_budget(
    energy.h, d.ua, d.va, d.wap, d.ps, M4.fluxes(d),
    bounds=bounds, full_column=True,
)
q1 = M4.apparent_heating(d.ta, d.ua, d.va, d.wap)
columns = M4.regime_columns(d.hus, energy.s, d.wap, q1, d.ps, bounds=bounds)
columns["pr"] = d.pr
```

For a truncated column omit `full_column=True`. The resulting mismatch
includes full-column fluxes. In either case `storage` equals
`local_tendency + moving_boundary`. Do not double count `R` with `RLW + RSW`.
Budget residuals include unresolved processes. Compare subdaily products
averaged to daily values with products computed from daily means using
`M4.sampling_effect`.

Prepare daily anomalies `column_anom` of the computed columns upstream.
Fit the following observed basis once. Supply a measured propagation speed
in m/s and characteristic period in days for each run.

```python
basis = M2.fit_olr_eof(M1.time_filter(observed_anom.rlut, (20, 96)))
pc = M2.project_olr(M1.time_filter(anom.rlut, (20, 96)), basis)
composite = M2.lag_regression(column_anom.sel(time=pc.time), pc, months=M0.WINTER)
tests = M4.regime_tests(composite, speed=measured_speed, period_days=period_days)
adjustment = M3.wave_adjustment(composite.pr, composite.W)
phase = M2.lag_relationship(composite.pr, composite.W, range(-10, 11))
```

## Synthesis and output

Use one row per run. Match settings and historical windows across models and
omit unavailable measurements. A single-run archive can be created as follows.

```python
row = dict(model=model_id, experiment=experiment_id, member=member_id,
           mjo_power=float(mjo.variance), mjo_std=float(mjo["std"]),
           east_west=float(mjo.east_west), mc_score=float(score))
products = dict(climatology=means, spectra=spectra, masks=masks, kelvin=kelvin,
                seasonal_variance=maps, mjo_hov=hov, kelvin_hov=kelvin_hov)
settings = dict(window_days=192, overlap_days=96, taper_days=15, edge_days=100,
                mjo_periods=[20, 100], preprocessing=preprocessing_notes)
M5.archive(run_directory, products, [row], settings, engine="h5netcdf")
```

Collect the rows with `M5.metric_table` and select a single experiment for
`spread`, `association` or `scatter`. Use `block_bootstrap` on complete
year or season summaries. For warming experiments pass both experiments
to `paired_warming`. The optional `mjo_scaling` takes the B3 reference
quantities supplied by the caller. The pilot choices do not reproduce every
study-specific parameter in the PDF's reference guide.
