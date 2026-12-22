# Vertical humidity composites and event selection

The report uses model-native daily records from 1995-01-01 through 2014-12-31. It reuses the
saved rainfall indices in each run directory and reads the corresponding daily specific
humidity (hus) files listed in the run metadata.

| Selection | MJO-scale rainfall | Kelvin rainfall |
| --- | --- | --- |
| Rainfall reference box | 85–95°E, 5°S–5°N | 85–95°E, 5°S–5°N |
| Filter | 20–100 day time-only bandpass | Kelvin wavenumber–frequency mask with zonal wavenumbers 2–14, periods 3–20 days and equivalent depths 8–90 m |
| Reference dates | November through April | All months |
| Minimum peak spacing | 30 days | 7 days |
| Composite window | ±30 days | ±10 days |
| Lags shown as profiles | −10, 0 and +10 days | −3, 0 and +3 days |

## Event selection

1. Standardize each model's saved index using the mean and population standard
   deviation of the eligible reference months on its edge-trimmed record. The
   1995–2014 historical batch dropped the first and last 100 days when filtering.
2. Find local maxima on the continuous standardized index at or above **+1.0
   standard deviation**. When maxima are closer than the minimum spacing, the
   peak finder gives priority to the taller peak.
3. Keep peaks whose dates fall in the eligible months and whose full lag windows
   fit inside the available index record. The month check applies to the peak
   date only. Peaks just outside the eligible months can affect spacing near a
   seasonal boundary. Day 0 is the peak date and positive lags follow it.

The MJO-scale index identifies local intraseasonal rainfall events. It uses the
local 20–100 day rainfall method in §2.2 of the workshop protocol. The observed
OLR EOF index described separately in §2.3 requires observational inputs.

## Humidity composite and uncertainty

- Use native pressure levels and average humidity over **85–95°E, 10°S–10°N** with
  model cell areas when supplied or cosine-latitude weights otherwise.
- At each pressure, keep a fixed set of cells with finite humidity on every
  day. Apply the surface-pressure mask when surface pressure is supplied.
  The historical batch supplies rainfall and specific humidity, so its near-surface
  mask depends on the humidity archive's missing values. A level with no valid
  cells appears blank. The coverage table gives the retained fraction of the box.
- Remove a fitted mean and three annual harmonics from the area-mean series.
  Keep the trend and use the resulting unfiltered anomalies in g/kg. Average
  those anomalies at each lag with one equal weight per event. The figures
  display native levels between 100 and 1000 hPa. The profile table includes all levels.
- Use 1,000 resamples of events with replacement, seed 0,
  and the central 95% percentile interval at each lag and pressure. Adjacent
  lag windows can overlap. The intervals describe event sampling and are
  pointwise. They exclude adjustments for dependence between events or for multiple
  comparisons. The day-zero medians in the overview give the same weight to each run.
- The two wave samples have different seasons, event spacing and lag windows.
  Peak amplitudes are in physical humidity units and event thresholds scale
  with each model's own rainfall index variability.

## Selected events by run

| Model | Experiment | Member | MJO-scale | Kelvin |
| --- | --- | --- | ---: | ---: |
| ACCESS-CM2 | historical | r1i1p1f1 | 51 | 457 |
| BCC-CSM2-MR | historical | r1i1p1f1 | 37 | 482 |
| CESM2-WACCM | historical | r1i1p1f1 | 52 | 475 |
| CMCC-CM2-SR5 | historical | r1i1p1f1 | 44 | 501 |
| CMCC-ESM2 | historical | r1i1p1f1 | 50 | 507 |
| CanESM5 | historical | r1i1p1f1 | 45 | 507 |
| IITM-ESM | historical | r1i1p1f1 | 39 | 432 |
| MIROC6 | historical | r1i1p1f1 | 40 | 463 |
| MPI-ESM1-2-HR | historical | r1i1p1f1 | 47 | 475 |
| MPI-ESM1-2-LR | historical | r1i1p1f1 | 47 | 491 |
| MRI-ESM2-0 | historical | r1i1p1f1 | 38 | 451 |
| NESM3 | historical | r1i1p1f1 | 47 | 456 |
| NorESM2-MM | historical | r1i1p1f1 | 52 | 474 |
| TaiESM1 | historical | r1i1p1f1 | 45 | 483 |

The [event catalog](events.csv) records native-calendar peak dates, standardized
heights and filtered rainfall amplitudes. The [profile table](profiles.csv) contains
composite means and intervals by pressure and lag. The [coverage table](coverage.csv)
records the fixed spatial support for each model and pressure.
