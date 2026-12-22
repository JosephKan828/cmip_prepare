# cmip_prepare

Evaluate the Madden–Julian oscillation (MJO) and convectively coupled equatorial waves (CCEWs) in CMIP simulations and observations. The six analysis modules follow the [CMIP7 Group 6 protocol](CMIP7_protocol.pdf). They take prepared arrays or tables, so you can run individual diagnostics without loading every variable.

[Run multiple models](#run-multiple-models) · [Plot saved diagnostics](#plot-saved-diagnostics) · [Run on local files](#run-on-local-files) · [Quick start](#quick-start) · [Preparing inputs](#preparing-inputs) · [Function reference](#function-reference) · [Tests](#tests)

## Repository guide

| File | Purpose | Reference |
| --- | --- | --- |
| [CMIP7_protocol.pdf](CMIP7_protocol.pdf) | Scientific definitions, pilot settings, priorities and the study IDs A1–A6 and B1–B5. | Pages 1–7 |
| [src/README.md](src/README.md) | Worked examples connecting daily rain, pressure profiles, budgets, EOF regressions and output. | [Examples](src/README.md#daily-rain-example) |
| [Code/models.json](Code/models.json) | Historical CMIP6 test runs, shared daily precipitation and specific humidity paths, and analysis settings. | [Run multiple models](#run-multiple-models) |
| [Code/run_batch.sh](Code/run_batch.sh) | Run diagnostics, generate M5 summary tables and plot all available figures in one command. | [Batch execution](#batch-execution) |
| [Code/run_diagnostics.py](Code/run_diagnostics.py) | Shared single-run driver. Accepts the JSON configuration, command-line paths or local Python settings. | [Run on local files](#run-on-local-files) |
| [Code/summarize.py](Code/summarize.py) | Independent M5 comparison across completed runs and batches. | [Compare models](#compare-models) |
| [Code/plot_diagnostics.py](Code/plot_diagnostics.py) | Per-run PNGs and inter-model comparisons from saved numerical output. | [Plot saved diagnostics](#plot-saved-diagnostics) |
| [Code/composite_profiles.py](Code/composite_profiles.py) | Per-model humidity profiles around MJO-scale and Kelvin rainfall events. | [Composite vertical profiles](#composite-vertical-profiles) |
| [Code/prepare_data.py](Code/prepare_data.py) | NetCDF loading, coordinate and unit conversion, calendar checks and seasonal adjustment. | [Driver functions](#driver-functions) |
| [src/M0.py](src/M0.py) | Inventory, climatology, spatial weighting and shared statistics. | [M0](#m0) |
| [src/M1.py](src/M1.py) | Wave spectra, masks, filtering, variance and observational skill. | [M1](#m1) |
| [src/M2.py](src/M2.py) | Propagation, lag regressions, event composites and empirical orthogonal functions (EOFs). | [M2](#m2) |
| [src/M3.py](src/M3.py) | Column moisture, rain sensitivity, stability and radiation diagnostics. | [M3](#m3) |
| [src/M4.py](src/M4.py) | Moisture and moist static energy (MSE) budgets and thermodynamic regime tests. | [M4](#m4) |
| [src/M5.py](src/M5.py) | Model comparisons, uncertainty, paired warming responses and archiving. | [M5](#m5) |
| [src/wk99.py](src/wk99.py) | Wheeler–Kiladis spectral analysis with its own window and normalization conventions. | [WK99](#wk99) |
| [Code/prec_ps/Precipitation_PowerSpectrum.py](Code/prec_ps/Precipitation_PowerSpectrum.py) | Command-line WK99 analysis of one NetCDF file or the configured CMIP6 archive. | [Precipitation driver](#precipitation-driver) |
| [Code/prec_ps/diag.sh](Code/prec_ps/diag.sh) | Partial shell setup for discovering models. It sets paths and uses Bash array syntax. It stops before computing spectra. | [Precipitation driver](#precipitation-driver) |
| [tests/test_protocol.py](tests/test_protocol.py) | Synthetic data generators, diagnostic checks and a NetCDF round trip. | [Tests](#tests) |
| [tests/test_driver.py](tests/test_driver.py) | Temporary NetCDF inputs for loading, validation and end-to-end diagnosis checks. | [Tests](#tests) |
| [tests/test_plot_diagnostics.py](tests/test_plot_diagnostics.py) | Plot coverage, missing values, member averaging and period checks. | [Tests](#tests) |
| [tests/test_batch.py](tests/test_batch.py) | Model selection, command-line inputs, failure isolation, retries and equal-model summaries. | [Tests](#tests) |

## Run multiple models

From the repository root, run the complete workflow with one command.

```bash
bash Code/run_batch.sh
```

This uses [Code/models.json](Code/models.json) and writes the numerical results, M5 summaries and PNG figures to one new directory under `output/diagnostics/`. The shell prints the directory name at startup. The default is one worker. Use `bash Code/run_batch.sh --jobs 2 --dpi 300` for two concurrent model runs and 300 DPI figures.

Use Bash 4.3 or newer and the [Python dependencies](#run-on-local-files) plus Matplotlib. When running from Conda's base interpreter, the script uses the local `atmos-env` interpreter if present under `$CONDA_PREFIX/envs/`. Otherwise it uses the active Python. Set `PYTHON` to an executable path to override this selection.

### Configure inputs

[Code/models.json](Code/models.json) selects 14 historical runs for 1995–2014, each using member `r1i1p1f1` and grid `gn`. The shared patterns read daily `pr` and pressure-level `hus` directly from the model folders under `/work/DATA/CMIP6/freq_day`. They skip regional `europe/` subfolders. These inputs support precipitation spectra, wave maps and lag regressions with humidity profiles. M3 and M4 require [additional fields](#run-on-local-files).

The test set excludes ACCESS-ESM1-5 because its rain and humidity grids differ and AWI-CM-1-1-MR because the archive lacks its historical daily files. It also excludes FGOALS-g3 and NorESM2-LM as a precaution. Their overlapping filename ranges affect monthly historical `tas` and daily `ssp126`, respectively. Neither dataset is used in this test.

Each entry in `runs` represents one unique model, experiment and member. The driver checks supplied identifiers against available file metadata.

- **Separate files per model.** In each run's `files` object, add a key such as `"pr"` with the path to that model's daily precipitation file. Use a list of paths or a quoted glob pattern for time slices. For a merged file, set that run's `combined` path and disable any shared paths it replaces. Remove unused runs or select runs with command-line filters.
- **Shared archive layout.** Fill in a path or pattern once in the top-level `files` object. Tokens `{model}`, `{experiment}`, `{member}`, `{grid}` and `{model_directory}` expand for each run. For example, a directory containing one folder per model can use the pattern `{model_directory}/{model}/pr_day_{model}_{experiment}_{member}_*.nc` for `pr`. Restrict a pattern to a single grid. Per-run paths override shared entries. A per-run empty string disables that shared variable.
- **Discover model folders.** For a directory with one folder per model, set `model_directory` to their parent and use one entry with `"model": "*"`, the desired experiment and member. Each visible subdirectory name becomes a model ID. Keep the explicit list for this archive because `freq_day` contains variable folders and the test set excludes some models.
- **Comparison settings.** Set `years` to a shared inclusive range, e.g. `[1995, 2014]`. A null endpoint leaves that end open. You can override `years`, `edge_days` and `save_prepared` per run. Leave `grid` and `calendar` empty for automatic detection or provide expected metadata values. Native calendars are preserved.

JSON paths are relative to the configuration file. Command-line paths are relative to the working directory. Quoting patterns prevents the shell from expanding them before Python selects the run.

### Batch execution

These optional commands check inputs or run a smaller case. The dry run checks paths, metadata, unit conversions, time continuity and grid alignment. It skips FFTs, summaries and plotting, and writes no batch directory.

```bash
bash Code/run_batch.sh --dry-run
bash Code/run_batch.sh --model CanESM5 --years 2013 2014  # short test with figures
bash Code/run_batch.sh --diagnostics-only                # skip summaries and figures
```

Increase `--jobs` only when memory allows multiple full-record FFTs. Use `--config` for another JSON file and `--output-dir` to change the parent directory. Each batch contains a folder per successful run, [M5 tables](#compare-models) in `M5/`, [plots](#plot-saved-diagnostics) in `figures/` and logs in `logs/`. The default PNG resolution is 160 DPI.

The script waits for all workers before summarizing and plotting completed runs. If only one model succeeds, its individual plots are still generated. If the summary fails, for example because periods differ, the script tries individual plots only. The shell returns a nonzero status if any run or post-processing step fails. Check the model logs, `logs/summary.log` and `logs/figures.log` for details.

To retry one run after correcting its inputs, select it with any combination of the three exact filters. The command below creates a separate batch containing that member.

```bash
bash Code/run_batch.sh --model TaiESM1 --experiment historical --member r1i1p1f1
```

For a single process, including a scheduler job, call the Python driver directly. A configuration selection must resolve to exactly one entry. You can also bypass the configuration with `--input` for a merged file or repeated `--file VAR=PATH` arguments. In the latter example, set the shell variable `PR_PATH` to the actual file path first.

```bash
python Code/run_diagnostics.py --config Code/models.json --model TaiESM1 --years 1995 2014
python Code/run_diagnostics.py --model TaiESM1 --experiment historical --member r1i1p1f1 --file "pr=$PR_PATH"
```

Use `--edge-days`, `--save-prepared` or `--no-save-prepared` to override these settings for a command. Both entry points accept `--help`.

### Plot saved diagnostics

The shell runs [Code/plot_diagnostics.py](Code/plot_diagnostics.py) automatically. To regenerate PNGs from saved numerical results without rerunning diagnostics, use the command below. Replace `batch_XXXXXXXX` with the directory printed by `run_batch.sh`. Plotting works without a display and leaves numerical files unchanged.

```bash
conda activate atmos-env
BATCH_DIR=output/diagnostics/batch_XXXXXXXX
python Code/plot_diagnostics.py "$BATCH_DIR"
```

This produces **both** the per-run diagnostics and one comparison per eligible experiment. The comparison needs two or more models sharing a metric and a consistent analysis period and preprocessing. The script averages members within each model before calculating the equal-model mean. A missing value leaves a blank in the plot. A single-model batch still produces the per-run figures.

| Output under `$BATCH_DIR/figures/` | Contents |
| --- | --- |
| `M5/historical_comparison.png` | Model values and means for MJO east/west power ratio, MJO amplitude and speed, winter ridge speed, Kelvin amplitude and speed, when available. Amplitude is the band standard deviation. |
| `<run>/M0_*.png` | Mean fields, with pressure profiles averaged over 10°S–10°N. |
| `<run>/M1_*.png` | Symmetric and antisymmetric power, background, normalized spectra, wave masks, rainfall persistence, seasonal variance and the last 180 days of filtered equatorial signals. |
| `<run>/M2_*.png` | Local and Kelvin indices, longitude–lag diagrams, tracked peaks and pressure sections at selected lags. Positive lags follow the reference index. |
| `<run>/M3_*.png`, `<run>/M4_*.png` | Available process and budget diagnostics from runs with [additional inputs](#run-on-local-files). The default `pr` and `hus` inputs do not produce these files. |

For the default daily runs, the 15 numerical products produce 16 figures because raw and normalized spectra are separate. Rainfall and specific humidity use mm/day and g/kg in the plots. Optional prepared inputs and files absent from the current `settings.json` product list are ignored.

The rainfall and humidity diagnostics use fixed color scales so the same color represents the same value across models.

| Panel | Colormap | Limits |
| --- | --- | --- |
| Mean rainfall | `BrBG` | 0 to 15 mm/day |
| Mean specific humidity | `Blues` | 0 to 20 g/kg |
| Rainfall power, all three spectrum panels | `Reds` | −12 to −10, log₁₀ of power in (kg m⁻² s⁻¹)² |
| Rainfall power divided by background | `Purples` | 1.0 to 1.5. Ratios below 1.0 are white, and the color bar extends above 1.5. |
| MJO-filtered rainfall and winter rainfall Hovmöller | `YlGn` | −5 to 5 |
| Kelvin-filtered rainfall and Kelvin rainfall Hovmöller | `YlGnBu` | −5 to 5 |
| MJO and Kelvin seasonal rainfall variance | `Blues` | 0 to 20 (mm/day)² |
| Rainfall persistence | `BrBG` | 0 to 1 |

Filtered rainfall is in mm/day. Rainfall Hovmöller regressions are in mm/day per standard deviation of the reference index. Mean rainfall, MJO and Kelvin seasonal variance, and rainfall persistence maps draw continental shorelines from the bundled [Natural Earth 1:110m coastline](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-coastline/). The mean rainfall and seasonal variance figures use wider layouts.

**Other plotting commands** use the same batch directory.

```bash
# Inter-model comparison only, without opening the NetCDF products
python Code/plot_diagnostics.py "$BATCH_DIR" --comparison-only

# All available per-run figures, without comparing models
python Code/plot_diagnostics.py "$BATCH_DIR" --runs-only

# Additional comparison with specific metrics.csv columns (up to six)
python Code/plot_diagnostics.py "$BATCH_DIR" --comparison-only \
    --metrics pr_MJO_period_days pr_MJO_speed pr_Kelvin_speed
```

Custom comparisons end in `_comparison_custom.png`. Use `--output-dir DIR` for a different destination or `--dpi 300` for higher resolution. To plot a single run, pass the directory containing its `availability.csv` and `settings.json`. For retries stored separately, pass all matching batches together, e.g. `python Code/plot_diagnostics.py "$BATCH_DIR" "$RETRY_DIR"`. Each member may occur only once in a comparison. Output defaults to `figures/` under the first input.

The comparison uses the same run checks and averaging as [summarize.py](Code/summarize.py). The plotter can also read an existing summary with only `model_means.csv` and `runs.csv`. Use `python Code/plot_diagnostics.py "$BATCH_DIR/M5" --output-dir "$BATCH_DIR/figures"`.

The separate [WK99 precipitation driver](#precipitation-driver) uses different spectral windows and reads daily rainfall directly. It is independent of these saved M1 spectra.

### Composite vertical profiles

Run the composite driver after the batch completes. It reuses the saved local and Kelvin rainfall indices and reads the daily specific humidity files recorded in each run's metadata.

```bash
conda activate atmos-env
python Code/composite_profiles.py output/diagnostics/batch_2IyByQkH \
    --output-dir output/presentation/vertical_composites
```

Both indices use the 85–95°E, 5°S–5°N rainfall box. The driver selects local maxima at least one standard deviation above the model's reference-month mean. For the 20–100 day MJO-scale index it uses November–April peak dates, a 30-day minimum spacing and ±30-day lag windows. For the Kelvin index it uses all months, a 7-day minimum spacing and ±10-day lag windows. Each retained peak needs a complete lag window. The humidity response is the event mean of unfiltered anomalies over 85–95°E, 10°S–10°N.

The output includes a PDF with lag–pressure diagrams and vertical profiles for each model, a Markdown description of the selection criteria, and CSV tables of event dates, humidity composites, bootstrap intervals and coverage at each pressure.

### Compare models

The shell runs [Code/summarize.py](Code/summarize.py) once per batch. To combine successful members from the original batch and a retry, set `BATCH_DIR` and `RETRY_DIR` to the two directories and run the following commands. Each completed member must occur only once.

```bash
python Code/summarize.py "$BATCH_DIR" "$RETRY_DIR"
python Code/plot_diagnostics.py "$BATCH_DIR" "$RETRY_DIR"
```

The summary uses completed run folders, checks the analysis window, sampling and preprocessing settings within each experiment, then averages members before calculating model spread. It accepts December 30 as the end of year for 360-day calendars. Check grid comparability and variable coverage before interpreting results. The summary uses the first batch's `M5/` folder by default or a directory supplied with `--output-dir`.

| File | Contents |
| --- | --- |
| `runs.csv` | Run IDs, dates, calendar, grid label and source directory |
| `metrics.csv` | All per-member metrics, with unavailable measurements left blank |
| `model_means.csv` | One member average per model and experiment |
| `spread.csv` | Equal-model mean, sample standard deviation, quantiles and model count per metric and experiment, when scalar metrics are available |

## Run on local files

1. Open [Code/run_diagnostics.py](Code/run_diagnostics.py) and find **Local settings**. All input filenames start blank. For a first run, paste the path to a daily precipitation file between the quotes next to `"pr"` in `INPUT_FILES`. Leave the other entries blank.
2. For several variables in one NetCDF file, set `INPUT_FILE`. For separate files, fill in the corresponding `INPUT_FILES` entries. Each entry also accepts a Python list of paths for successive time slices. Individual entries override the same variables in the combined file. Relative paths resolve from the working directory.
3. Set `YEARS` to an inclusive pair such as `(1995, 2014)`, or keep `(None, None)` for all supplied samples. Check the fallback labels `TaiESM1`, `historical` and `r1i1p1f1`. File attributes `source_id`, `experiment_id` and `variant_label` take precedence.
4. From the repository root, run the following commands in your Python environment. The install step is only needed for missing packages.

```bash
python -m pip install numpy scipy pandas xarray cftime h5py h5netcdf "dask[array]"
python Code/run_diagnostics.py
```

The driver opens only the files you specify. With all filenames blank it prints an instruction and exits before creating output. For NetCDF4 it uses h5netcdf. Older NetCDF formats need a compatible xarray reader.

| Supplied fields | Products enabled |
| --- | --- |
| Any supported time-dependent field | M0 inventory and mean fields |
| `pr` or `rlut` | M1 spectra, masks and band metrics. MJO and Kelvin filtered fields and seasonal maps. M2 winter and Kelvin longitude–lag regressions. Rain takes priority as the local index, with negative OLR as a fallback. |
| `ua` | Spectra at available 850, 200 and 250 hPa levels. With 850 hPa wind and convection data, the spectra include coherence and phase. |
| A convection index and any of `ua`, `va`, `wap`, `ta`, `zg`, `hus`, `hur` | M2 longitude–pressure–lag sections for each supplied profile |
| `pr` with `prc` or `rlut` | M3 mean convective fraction or greenhouse enhancement, respectively |
| `pr`, `hur`, `sftlf` | M3 rainfall percentile profiles and RH contrast using 850 and 700 hPa |
| `ta`, `hus`, `ps` | M3 column water, saturation water and column relative humidity. Add `zg`, `wap` and `sftlf` for warm-pool stability. |
| `hus`, `ua`, `va`, `wap`, `ps` | M4 moisture budget and the Sumatra layer mean when levels cover 700–850 hPa. Add `ta` and `zg` for tropospheric regime columns. |
| [Nine flux fields](#column-budgets-and-regime-diagnostics) | M4 radiative and turbulent fluxes. Supplying the regime-column inputs as well enables the truncated MSE budget. |

**Output** goes to `output/diagnostics/<model>_<experiment>_<member>_<start>_<end>/`. Each run writes NetCDF products, `availability.csv`, one M5 run row in `metrics.csv` and `settings.json` listing the current products. Set `SAVE_PREPARED = True` to save the tropical physical fields and available wave anomalies too. Reusing a destination replaces matching files. Use a new `OUTPUT_DIR` to keep different settings separate.

**Scope and preparation.** Supply one matched grid and time axis per run. The loader selects 25°S–25°N, orders longitude on [0°, 360°), converts recognized units and retains the original calendar. It accepts `latitude`, `longitude`, `level`, `pressure_level` and `precipitation_flux` aliases. Provide explicit units and fixed pressure levels. Regrid mismatched files and convert hybrid levels upstream. Supply `areacella` for cell areas. The ocean mask uses land fraction below 50%.

Wave inputs need global longitude, paired tropical latitudes and finite samples. The driver removes the mean and three annual harmonics without detrending. It skips spectra below 192 days and skips a field's FFT if values are missing. The default filter trims 100 days at each end and needs more than 30 days left for lag regressions. Use several complete years for seasonal fits. Profile regressions average 10°S–10°N before removing annual harmonics.

Budgets use unfiltered inputs at their original sampling rate. Daily budgets are approximate. The driver uses point pressure levels spanning 100–1000 hPa for tropospheric columns. For full-column closure, observed EOF projections or comparisons across models, use the [additional workflows](src/README.md#moisture-budgets-and-b5) and [M5 functions](#m5) with the required reference data.

### Driver functions

- `Code.prepare_data.open_run(files, *, combined="", years=(None, None))` takes a variable-to-path mapping, an optional combined input and inclusive year limits. Use it in a `with` block and compute or save the lazy Dataset before leaving the block.
- `Code.prepare_data.anomalies(field)` takes a continuous, decoded time series or field and returns its seasonal residual. A missing time sample invalidates the fit at that location.
- `Code.run_diagnostics.run(files, *, combined="", years=(None, None), output_dir=OUTPUT_DIR, edge_days=EDGE_DAYS, save_prepared=SAVE_PREPARED, model=None, experiment=None, member=None, grid=None, calendar=None, dry_run=False)` accepts the same inputs plus output, identity and filtering settings. It returns the destination path. With `dry_run=True` it checks the inputs without writing files.
- `configured_runs(config, filters)` selects nonblank entries from a JSON path using a dictionary of model, experiment or member filters. `main(argv=None)` reads command-line arguments and runs the selected entry. Internally, `_expand_models(entries, directory)` expands directory discovery, `_resolve(value, base, labels)` expands input patterns and `_paths(value)` serializes filenames.
- `Code.summarize.summarize(batches, output_dir=None)` accepts a list of batch directory Paths and an optional summary directory Path. Returns the location of the M5 CSV files.
- `wave_diagnostics(ds, products, row, *, edge_days, save_prepared)` and `process_diagnostics(ds, products, row)` take the prepared Dataset and two dictionaries for named xarray products and scalar run metrics. They update the dictionaries in place.
- The loader calls `_prepare(field, name, years)` on each input DataArray with its CMIP variable name and year range. It calls `_convert(field, name)` to convert the declared units to those in [Preparing inputs](#preparing-inputs).

## Quick start

Run Python from the repository root. The analysis modules use NumPy, SciPy, pandas and xarray. Add cftime for nonstandard calendars, h5netcdf for the archive examples and tests, Matplotlib for plots and pytest for the tests.

```bash
python -m pip install numpy scipy pandas xarray cftime h5py h5netcdf "dask[array]" matplotlib pytest
```

This example needs no external files. It generates an eastward wave with zonal wavenumber 2 and a 48-day period, recovers both from the spectrum and builds a longitude–lag regression.

```python
import numpy as np
import pandas as pd
import xarray as xr
from src import M1, M2

time = pd.date_range("2000-01-01", periods=384, freq="D")
lat = np.arange(-15, 16, 5)
lon = np.arange(0, 360, 5)
phase = 2 * np.deg2rad(lon) - 2 * np.pi * np.arange(len(time))[:, None, None] / 48
rain = xr.DataArray(
    1e-5 * np.cos(phase) * np.cos(np.deg2rad(lat))[None, :, None],
    dims=("time", "lat", "lon"), coords={"time": time, "lat": lat, "lon": lon},
    name="pr", attrs={"units": "kg m-2 s-1"},
)
spectrum = M1.spectra(rain)
mjo = M1.metrics(spectrum, "MJO")
assert mjo.wavenumber_peak.item() == 2
assert mjo.period_days.item() == 48

band = M1.time_filter(rain, (20, 100))
index = M2.local_index(band)
section = M2.longitude_lag(rain.sel(time=index.time), index)
print(section.sizes)  # 61 lags and 72 longitudes
```

The filter trims both ends. Selecting `rain.sel(time=index.time)` aligns the unfiltered response with the retained index. The [workflow examples](src/README.md) show how to substitute real data and compare with observations.

## Preparing inputs

Prepare one model, experiment and member, or one observational reference, at a time. Match analysis windows, units, grids and masks across comparisons. Use a common historical interval with observational overlap, preferably at least 20 years.

| Input | Expected representation |
| --- | --- |
| Field | An `xarray.DataArray` with named dimensions. A surface field usually has `(time, lat, lon)`, a profile field `(time, plev, lat, lon)`. A **Dataset** groups named variables. Shared coordinate labels must match. |
| `time` | Decoded datetime64 or CFTime. For filters, spectra, tendencies and time-based lags, provide increasing, gap-free daily or subdaily samples with an integer number per day. Preserve the calendar. |
| `lat`, `lon` | One-dimensional degrees north and east. Use increasing, uniform global longitude without a duplicate endpoint for wave transforms. Pair latitudes about the equator for spectra. Retain a wider domain, e.g. 25°S–25°N, for maps. |
| `area`, `ocean` | Static cell areas in m², typically `areacella(lat, lon)`, and a Boolean mask with `True` over ocean. Derive the mask from `sftlf` upstream. The default weight is cosine latitude on regular grids. |
| `plev`, `ps`, `bounds` | Use **Pa** for levels, surface pressure and bounds. Levels must be strictly monotone in either order. Surface pressure has no `plev` dimension. Optional bounds are a DataArray with dimensions `(plev, bnds)` and two interfaces per layer. Adjacent layers share an interface. |
| `pr`, `prc` | Total and convective rain in kg m⁻² s⁻¹. Multiply by 86,400 for mm/day plots. Keep SI values for diagnostics, including `greenhouse`. |
| `ta`, `zg`, `hus`, `qs`, `rh` | Air temperature in K, geopotential height in m, specific and saturation specific humidity in kg/kg, relative humidity as a fraction. Convert percent RH upstream. |
| `ua`, `va`, `wap` | Eastward and northward winds in m/s and pressure velocity in Pa/s, negative for ascent. Select levels explicitly, e.g. `ds.ua.sel(plev=85000, drop=True)` for `u850`. |
| `rlut` and other fluxes | Outgoing longwave radiation (OLR) and radiative or turbulent fluxes in W/m², with the CMIP sign convention. Use `-rlut` for a local enhanced-convection index and signed OLR for the B5 EOF. |
| `lag`, `frequency`, `wavenumber` | Numerical lags in days, frequency in cycles/day and signed zonal wavenumber. Positive lag means the response follows the index. At positive frequency, positive wavenumber means eastward propagation. |

Choose the input stage before calling a function.

1. **Physical fields** supply climatologies, humidity profiles, convective fractions and rain fits. Decode missing cells to NaN and mask terrain.
2. **Wave anomalies** have the seasonal cycle removed upstream. Record your detrending choice. FFTs need finite values throughout the transformed domain. Filter the continuous record before applying seasonal selections. Use `months=M0.WINTER` for November–April reference dates.
3. **Budget fields** must be simultaneous, ideally 3- or 6-hourly, on a common pressure grid. Form products before daily averaging, anomaly calculation, filtering and regression. Preserve the native resolution where possible.

## Function reference

Import modules with `from src import M0, M1, M2, M3, M4, M5, wk99`. Each signature shows its defaults. Arguments without defaults are required, including those after `*`, which must be passed by name. Use the module prefix when calling a function, e.g. `M3.moisture(hus, ta, ps)`. [Internal helpers](#internal-helpers) are listed separately.

## M0

- `availability(ds)`<br>
  Pass a Dataset for one run. Returns a pandas inventory of expected CMIP variables, availability, units and pressure levels.

- `samples_per_day(field)`<br>
  Pass a field or Dataset with at least two decoded timestamps. Validates the intervals and returns the number of samples per day.

- `region(field, lon=None, lat=None)`<br>
  Pass a field or Dataset and optional inclusive bounds `lon=(west, east)`, `lat=(south, north)`. Returns a spatial subset. Longitude intervals can cross 0°.

- `weights(field, area=None)`<br>
  Pass a field defining the target grid and optional cell areas covering that grid. Returns aligned weights, excluding nonpositive or missing areas.

- `area_mean(field, lon=None, lat=None, *, area=None, dims=('lat', 'lon'))`<br>
  Pass a field or Dataset, optional region and area, and the dimension names to average. Returns the weighted mean over valid cells. Use `dims="lat"` to retain longitude.

- `climatology(ds, variables=('pr', 'rlut', 'hus', 'ua', 'va', 'prw'), *, by=None)`<br>
  Pass a Dataset of physical fields containing at least one requested time-dependent variable. Set `by` to `"month"` or `"season"` for grouped means. The default averages all samples.

- `divide(numerator, denominator, tolerance=0)`<br>
  Pass a numeric or labelled numerator and an aligned xarray denominator. Masks denominators whose absolute value is at or below `tolerance`.

- `with_units(result, **units)`<br>
  Pass a Dataset and keyword pairs mapping existing variable names to unit strings, e.g. `W="kg m-2"`. Replaces those variables' attributes in place and returns the Dataset. An empty string clears the attributes.

- `linear_stats(x, y, dims, weight=None)`<br>
  Pass aligned predictor `x` and response `y`, reduction dimensions and optional broadcastable weights. Returns slope of `y` on `x`, intercept, correlation and paired count.

## M1

### Spectra and wave selection

Use integer day counts for window, overlap and taper lengths. The overlap must be shorter than the window, and the two tapers together must occupy less than the full window. The default window requires at least 192 continuous days.

- `spectra(x, y=None, *, window_days=192, overlap_days=96, taper_days=15, lat_limit=15, area=None, meridional=False, y_meridional=False)`<br>
  Pass a finite anomaly field with exactly `time`, `lat` and `lon`, one level at a time. Supply a second simultaneous field `y` for cross-spectra, squared coherence and phase in radians. Set the corresponding meridional flag for `va`. Use at least one complete window and multiple windows for coherence. The returned Dataset contains symmetric and antisymmetric power, background and normalized power.

The mode names below are case-sensitive. The mask excludes ambiguous Nyquist bins. Inertia–gravity bands extend to the sampling limit, so faster waves require subdaily data.

| `mode` | Zonal wavenumbers | Period in days | Scalar parity |
| --- | --- | --- | --- |
| `MJO` | 1 to 6 | 20–100 | Symmetric |
| `Kelvin` | 2 to 14 | 3–20 | Symmetric |
| `ER` | −10 to −1 | 10–72 | Symmetric |
| `MRG` | −10 to 0 | 3–8 | Antisymmetric |
| `EIG` | 1 to 20 | Resolvable frequencies | Antisymmetric |
| `WIG1` | −20 to −1 | Resolvable frequencies | Symmetric |
| `WIG2` | −20 to −1 | Resolvable frequencies | Antisymmetric |

- `dispersion(mode, k, depth)`<br>
  Pass a table mode other than `MJO`, signed wavenumber(s) `k` and a positive equivalent depth in metres. Returns branch frequencies in cycles/day.

- `wave_mask(grid, mode, *, depths=(8, 90), mjo_periods=(20, 100))`<br>
  Pass the Dataset from `spectra` with its `frequency`, `wavenumber` and `samples_per_day` attribute, plus one mode. Returns a Boolean mask. Supply two increasing equivalent depths in metres for dispersive waves or a short/long MJO period pair in days.

- `wave_masks(grid, **options)`<br>
  Pass the same spectral grid. Options `depths` and `mjo_periods` go to `wave_mask`. Returns all masks and `multiplicity`, the number of bands covering each bin.

### Filtering and evaluation

- `wave_filter(x, mode, *, edge_days=100, **options)`<br>
  Pass a finite anomaly field with continuous `time` and global `lon`, plus a mode. Accepts the mask options above. Returns the full-record wavenumber–frequency reconstruction with both latitude parities retained.

- `time_filter(x, periods, *, edge_days=100)`<br>
  Pass a finite series or field with `time` and a positive `(short, long)` period pair in days. Returns the temporal bandpass at each location. Use `(20, 100)` for B4 rain, `(20, 96)` for B5 OLR and `(30, 90)` for B2 amplitudes.

Both filters remove `edge_days` from **each** end. Choose an integer that leaves a nonempty record and test sensitivity to this choice. Both filters load the transformed data into memory.

- `metrics(spectrum, mode, *, observed=None, ridge=None, **options)`<br>
  Pass an M1 spectrum and mode. Optional `observed` is a matching reference spectrum and `ridge` is a Boolean mask on the same grid. Accepts the wave-mask options. Returns variance, standard deviation, background prominence, peak period and wavenumber, and signed speed in m/s. MJO adds the east/west ratio. A reference adds the model/observed power ratio. Read the standard deviation with `result["std"]`.

- `activity(filtered, *, by=None, area=None)`<br>
  Pass a filtered `(time, lat, lon)` field. Use `by="season"` or `by="month"` for migration. Returns variance maps and the latitude of maximum zonal-mean variance.

- `map_skill(model, observed, *, area=None)`<br>
  Pass matching model and reference maps in the same units, optionally with cell areas. Returns spatial pattern correlation and root mean square error.

- `persistence(pr)`<br>
  Pass continuous precipitation anomalies. Returns the lag-one autocorrelation at each grid point. One lag equals one sample.

## M2

### Indices, regression and propagation

Use a one-dimensional, unstandardized `index(time)` with finite, nonzero variance. Match the response timestamps exactly. Give `lags` or `offsets` as distinct days that fall on sample intervals within the record. For a winter analysis pass `months=M0.WINTER` while keeping the time axis continuous.

- `local_index(filtered, lon=(85, 95), lat=(-5, 5), *, area=None)`<br>
  Pass filtered rain or negative OLR on `(time, lat, lon)`. Returns the area-mean index in its original units. The default reference box is 85°–95°E, 5°S–5°N.

- `lag_regression(field, index, lags=range(-30, 31), *, months=None, response='total')`<br>
  Pass a time-dependent field or Dataset and the reference index. Use unfiltered anomalies for the total response or prefiltered fields with `response="within-mode"`. The label records your choice. Returns slopes of the field at each lag on the standardized index, with `index_std` in the attributes.

- `longitude_lag(field, index, lags=range(-30, 31), *, lat=(-10, 10), area=None, **options)`<br>
  Pass a response containing `time`, `lat`, `lon` and optionally `plev`, plus the index. Accepts `months` and `response` from `lag_regression`. Returns latitude-averaged longitude–lag or longitude–pressure–lag sections.

- `mc_score(model, observed)`<br>
  Pass two aligned rain regression arrays with dimensions `(lag, lon)`, identical normalization, 100°–150°E coverage and every integer lag from 0 through 25 days. Returns the model/reference ratio of positive downstream rain responses.

- `ridge_speed(section, lon=(85, 150), lag=(0, 25), *, max_jump=15, min_amplitude=0)`<br>
  Pass a `(lag, lon)` section that extends beyond the search region, with at least two lag rows in the selected range. Set `max_jump` in degrees/day and `min_amplitude` in section units. Returns the speed in m/s, peak longitudes, fitted segment, correlation and sample count.

- `lag_relationship(reference, response, offsets)`<br>
  Pass two composites with matching, uniformly increasing `lag` coordinates and relative offsets in days. Returns regression statistics by offset and the offset of peak correlation. Positive offset means the response follows the reference.

- `event_composite(field, index, lags, *, spacing_days, threshold=1.0, months=None, draws=500, seed=0)`<br>
  Pass a field, index, lag sequence and required minimum peak spacing in days. The threshold is in standard deviations. At least two peaks must have complete lag windows. Returns the event mean, bootstrapped 95% interval and peak dates.

### EOFs and principal components

- `combined_fields(rlut, u850, u250, *, lat=(-15, 15), area=None)`<br>
  Pass identically filtered OLR and zonal winds selected at 850 and 250 hPa on the same grid. Returns three latitude-averaged channels with dimensions `(channel, time, lon)` for the B1 combined EOF.

- `fit_eof(field, n_modes=2, *, area=None)`<br>
  Pass complete, finite, varying `(time, lat, lon)` data or the output of `combined_fields`. Choose between one and the smaller of the time and feature counts for `n_modes`. Returns a Dataset with `basis`, `center`, `multiplier` and `explained_fraction`. Spatial fields use area weights and combined channels use their individual RMS amplitudes.

- `project_eof(field, fit)`<br>
  Pass a field prepared like the training data and the Dataset from `fit_eof`. Spatial and channel labels must match the fitted basis. Returns principal components (PCs) indexed by `time` and `mode`, starting with mode 1.

- `fit_olr_eof(observed, *, area=None)`<br>
  Pass observed 20–96-day time-filtered OLR covering 15°S–15°N and the 90°E reference box. Returns the leading B5 EOF fit, oriented so a positive PC represents enhanced convection near 90°E.

- `project_olr(filtered, fit)`<br>
  Pass identically filtered model or observed OLR on the fitted grid and the same observed `fit_olr_eof` result for every run. Returns the one-dimensional B5 index.

- `phase_composites(field, pc, *, minimum_radius=1, phases=8)`<br>
  Pass a time-matched response and PCs with modes 1 and 2. Choose a minimum radius in standardized PC space and a positive phase count. Returns means by phase. Align PC signs and orientation across runs first.

- `pc_coupling(pc, lags=range(-30, 31), *, window_days=192)`<br>
  Pass modes 1 and 2 on a regular time axis covering at least 1.5 times `window_days`. Returns lead–lag correlations and Welch coherence by frequency.

## M3

### Pressure columns and thermodynamics

Use at least two positive pressure levels. The default integration interval is 10,000 Pa to the smaller of surface pressure and 100,000 Pa. For functions accepting `**limits`, pass `top`, `bottom` and `bounds` as in `layer_mass`. A column must cover the requested pressure range.

- `layer_mass(field, ps, *, top=10000.0, bottom=100000.0, bounds=None)`<br>
  Pass a profile field or Dataset defining `plev` and a matching surface pressure array or scalar. Returns layer masses in kg/m². Without bounds the calculation uses pressure midpoints and extends the deepest exposed value to the surface. With bounds, supply layer means over the exposed portion. Use `bottom=None` to remove the lower pressure cap.

- `integrate(field, mass)`<br>
  Pass a profile field or Dataset and matching `layer_mass` output. Sums the mass-weighted values over `plev`. A missing value in an exposed layer invalidates that column.

- `column_integral(field, ps, **limits)`<br>
  Pass the profiles, surface pressure and optional column limits. Computes the mass integral directly, for example column water in kg/m² from `hus`.

- `dp_derivative(field)`<br>
  Pass a profile field on fixed pressure levels with terrain masked. Returns its derivative per Pa, using one-sided differences next to missing levels where possible.

- `static_energy(ta, zg, hus)`<br>
  Pass simultaneous air temperature, geopotential height and specific humidity. Returns dry static energy `s` and moist static energy `h` in J/kg.

- `saturation_humidity(ta)`<br>
  Pass air temperature in K on `plev`. Returns liquid-water saturation specific humidity in kg/kg.

- `moisture(hus, ta, ps, *, qs=None, **limits)`<br>
  Pass matching specific humidity, temperature and surface pressure. Supply model-consistent saturation specific humidity as `qs` if available. Otherwise the function calls `saturation_humidity`. Returns column water `W`, saturation column water `Ws` in kg/m² and their dimensionless ratio `CRH`.

### Rain, stability and radiation

- `convective_fraction(pr, prc=None)`<br>
  Pass total and, when available, convective rain rates in the same units. Returns `prc / pr` at wet cells. Missing `prc` yields `None`.

- `rh_percentiles(pr, rh, ocean, *, area=None, percentiles=range(0, 101, 10))`<br>
  Pass physical rain, RH profiles containing exactly selectable 85,000 and 70,000 Pa levels, and an ocean mask. Percentile edges run from 0 to 100. Pools ocean samples over 60°–180°E, 15°S–15°N. Returns binned profiles, counts and the wet-minus-dry RH contrast `delta_rhcp`.

- `wave_adjustment(rain, water, *, dims=('lag',), area=None)`<br>
  Pass coincident M2 lag regressions of rain flux and column water. Choose reduction dimensions and supply areas for spatial fits. Returns the slope of water on rain as `tau_wave` in seconds, plus regression statistics.

- `rain_sensitivity(crh, pr, edges, *, ws, p_star, area=None)`<br>
  Pass paired CRH fractions and physical rain, increasing CRH bin edges, and two **required positive scalars**. Use `ws` for reference saturation column water in kg/m² and `p_star` for reference rain in kg m⁻² s⁻¹. Returns the conditional rain curve, exponential fit coefficients, slope error and `tau_fit` in seconds.

- `ngms(wap, h, s, ps, *, tolerance=1e-06, **limits)`<br>
  Pass regional time-mean profiles of pressure velocity, moist and dry static energy, with representative surface pressure. Returns normalized vertical gross moist stability, separate exports and dry stability. The tolerance in W/m² flags weak dry export.

- `circulation(pr, wap500, u850, *, dim='time')`<br>
  Pass matched wave fields of precipitation, pressure velocity at 500 hPa and zonal wind at 850 hPa. Returns three standard deviations along `dim` and the precipitation-to-pressure-velocity amplitude ratio.

- `b2_stability(waves, mean_s, ocean, *, area=None)`<br>
  Supply `waves` as a Dataset containing `pr`, `wap500` and `u850`, each time-filtered to 30–90 days. Supply `mean_s` as unfiltered time-mean dry static energy at 40,000 and 60,000 Pa, and `ocean` as the wet-cell mask. Returns winter maps and regional means for 90°–180°E, 10°S–0°.

- `greenhouse(pr_anomaly, rlut_anomaly, *, edges=range(0, 21), area=None)`<br>
  Pass matching rain and OLR anomalies. Rain input is in kg m⁻² s⁻¹ and bin edges are in mm/day. Returns the greenhouse enhancement factor by positive rain bin and a pooled 1–5 mm/day estimate.

## M4

### Derivatives and transport

Use fixed pressure surfaces with increasing, unwrapped longitude and monotone latitude away from the poles. Keep neighboring samples for derivatives at regional and temporal boundaries. The default `periodic=True` assumes a uniform global longitude grid. Set `periodic=False` for regional or nonuniform grids.

- `tendency(field)`<br>
  Pass a regularly sampled field with `time`. Returns the time derivative per second.

- `horizontal_gradient(field, *, periodic=True)`<br>
  Pass a field with at least three longitudes and two latitudes. Returns a pair of eastward and northward derivatives per metre.

- `advection(field, ua, va, wap, *, periodic=True)`<br>
  Pass a scalar field with `plev`, `lat` and `lon` and simultaneous zonal wind, meridional wind and pressure velocity. Returns signed zonal, meridional and vertical advection in field units per second.

- `moisture_budget(hus, ua, va, wap, *, periodic=True)`<br>
  Pass continuous specific humidity and velocity fields on the same time and pressure grid. Keep a common valid sample near terrain. Returns local tendency, three advection terms, residual source `Sq` and the horizontal anomaly decomposition.

- `sampling_effect(mean_products, products_of_means)`<br>
  Pass two Datasets with identical daily timestamps and term names. First supply daily averages of subdaily products, then products computed from daily means. Returns the first minus the second.

- `sumatra(budget, ps, *, area=None, bounds=None)`<br>
  Pass the pressure-resolved moisture budget, matching surface pressure and optional areas and bounds. The domain must cover 70,000–85,000 Pa, 95°–120°E and 15°–7.5°S. Returns mass- and area-weighted B4 terms.

### Column budgets and regime diagnostics

- `fluxes(ds)`<br>
  Pass a Dataset with all nine fields `rlus`, `rlds`, `rlut`, `rsdt`, `rsut`, `rsds`, `rsus`, `hfls` and `hfss`. Returns longwave `RLW`, shortwave `RSW`, net radiation `R`, latent heat `LH` and sensible heat `SH`, positive into the atmosphere.

- `mse_budget(h, ua, va, wap, ps, surface_fluxes, *, bounds=None, full_column=False, periodic=True, extra_heating=None)`<br>
  Pass `h` from `M3.static_energy`, three velocity fields, surface pressure and the Dataset from `fluxes`. The optional `extra_heating` is an independent column source in W/m². Returns column energy `H` in J/m², mass in kg/m², and storage, transport, moving-boundary, forcing and residual terms in W/m².

**Full-column closure** requires `full_column=True` and explicit layer bounds spanning 0 Pa through the highest surface pressure in the record. The default tropospheric residual includes the mismatch with full-column fluxes. When summing sources, use either `R` or `RLW + RSW` once.

- `apparent_heating(ta, ua, va, wap, *, periodic=True)`<br>
  Pass simultaneous temperature and velocity profiles on the time and pressure grid. Returns apparent heating `Q1` in W/kg.

- `regime_columns(hus, s, wap, q1, ps, *, bounds=None)`<br>
  Pass unfiltered specific humidity, dry static energy, pressure velocity, complete heating `q1` in W/kg and surface pressure. Returns tropospheric `W`, `H`, `Q1` and `dry_export` before regression. Multiply a complete diabatic temperature tendency in K/s by `M0.CP` before using it as heating.

- `projections(H, terms, *, area=None, dims=('lag', 'lat', 'lon'))`<br>
  Pass regressed column MSE `H` and a Dataset of regressed individual budget tendencies on the same uniformly increasing lag grid in days. Returns maintenance in s⁻¹ and dimensionless propagation for each term.

- `regime_tests(composite, *, speed, period_days, c=50.0, area=None, lon=(75, 100), lat=(-10, 10), max_lag=30)`<br>
  Pass a Dataset containing `pr`, `W`, `Q1`, `dry_export` and `H` regressed on the same B5 PC, with `lag`, `lat` and `lon`. Supply measured `speed` in m/s and positive `period_days` by name. The reference speed `c` is in m/s. Returns moisture-control, weak-temperature-gradient, moisture-dominance and mode-number diagnostics.

## M5

For run-level analyses, supply one row per unique `model`, `experiment` and `member`, with scalar metrics in separate numeric columns. Use NaN for unavailable measurements. Pass `metrics` and `controls` as sequences of column names, e.g. `["mjo_power", "kelvin_power"]`. Select a single experiment for model averages, spread, association and scatterplots.

- `metric_table(rows)`<br>
  Pass a pandas DataFrame or records such as a list of dictionaries containing the three run identifiers. Returns a validated, sorted DataFrame.

- `model_means(table, metrics, *, family=None)`<br>
  Pass the run table and metric names. Returns one mean per model after averaging members. To average models within families, pass a column name as `family` with one nonmissing family label per model.

- `spread(table, metrics, *, family=None)`<br>
  Pass the same table, metrics and optional family column. Returns counts, mean, sample standard deviation, median and 5th and 95th percentiles across models or families.

- `association(table, response, factor, *, controls=(), family=None)`<br>
  Pass a table and column names for the response and predictor. Optional numeric controls adjust both variables before fitting. Use at least three independent models or families plus one per control, with a varying predictor and independent controls. Returns a fit summary and the paired points used.

- `scatter(table, response, factor, *, ax=None, **options)`<br>
  Pass the inputs to `association`, optionally a Matplotlib axis and the `controls` or `family` options. Returns the axis with model or family points and a fitted line.

- `block_bootstrap(data, statistic, *, block='year', draws=1000, seed=0)`<br>
  Pass a DataFrame with at least two complete labelled blocks and a callable `statistic(sample)` returning a scalar. Use one label per year or complete season, keeping paired observations together. The callable receives a `draw_block` column identifying each resampled block. Returns a Series of bootstrap estimates.

- `paired_warming(table, future, metrics, *, historical='historical', tas='tas', skill=None, min_skill=None)`<br>
  Pass a table containing both experiments, the future experiment name and metric names. Match model and member over equal-length windows. Include global area-weighted mean surface temperature in K in the `tas` column or specify another column name. Supplying a historical `skill` column also requires `min_skill`. Returns changes per K for matched runs with positive warming.

- `mjo_scaling(historical, future)`<br>
  Pass two mappings with the same keys and scalar values or aligned pandas Series. Use positive `speed`, `Gq` (meridional moisture gradient magnitude), `Ms` (first-baroclinic gross dry stability) and `tau_c` (adjustment time), plus nonzero `k` (signed zonal wavenumber). Match units across periods. Returns contributions to the MJO log-speed change, predicted and measured changes, and residual.

- `archive(directory, products, rows, settings, *, engine=None)`<br>
  Pass a destination path, a mapping of file stems to xarray fields or Datasets, run records accepted by `metric_table` and JSON-compatible settings. Optionally specify an installed NetCDF backend such as `engine="h5netcdf"`. Writes one `.nc` file per product, `metrics.csv` and versioned `settings.json`. Use a separate directory per analysis to avoid overwriting files.

## WK99

Choose the spectral workflow before preparing the input. The two power conventions yield different absolute values.

| Setting | `M1.spectra` | `wk99.wk99` |
| --- | --- | --- |
| Seasonal cycle | Removed by the caller | Three harmonics fitted by default |
| Segment / overlap | 192 / 96 days | 96 / 60 days |
| Within each segment | 15-day cosine tapers at both ends, power corrected for taper | Linear detrending and a Hann window, taper attenuation retained |
| Latitude | Area-weighted mean | Sum over latitude rows |

- `wk99(field, *, remove_seasonal=True, use_rocket_fft=False)`<br>
  Pass a real, finite daily or subdaily DataArray on a paired tropical grid with uniform global longitude. The default seasonal fit needs at least a year. Set `remove_seasonal=False` for anomalies, with at least one complete 96-day segment. Returns six power, background and ratio fields on `(frequency, wavenumber)`. Accelerated FFTs require Numba and Rocket-FFT.

- `compute_spectra(series, variable, *, remove_seasonal=True, use_rocket_fft=False)`<br>
  Pass an xarray Dataset and the variable name as a string. Uses the same input requirements and options as `wk99`, retaining source and selection metadata.

- `save_spectra(spectra, path)`<br>
  Pass the Dataset from either entry point and a destination path. Writes `symmetric`, `antisymmetric`, `mean_power`, `background`, `symmetric_ratio` and `antisymmetric_ratio` to NetCDF. Returns the saved path.

### WK99 calculation steps

- `check_grid(field)`<br>
  Pass a field with decoded `time`, `lat` and `lon`. It accepts `latitude` and `longitude` aliases and singleton extra dimensions. Returns the sorted 15°S–15°N field and number of samples per day.

- `seasonal_fit(field, block_size)`<br>
  Pass the checked field and a positive integer block size in samples. Returns the design matrix and least-squares coefficients for an intercept and three annual harmonics.

- `segment_power(component)`<br>
  Pass one already tapered symmetric or antisymmetric NumPy block ordered `(time, lat, lon)`. Returns latitude-summed, one-sided time power in FFT wavenumber order.

- `average_power(field, samples, remove_seasonal, *, use_rocket_fft=False)`<br>
  Pass the field and sampling count from `check_grid` and a required Boolean `remove_seasonal`. Returns wavenumbers, frequencies, both parity powers and window count.

- `smooth_121(values, axis, passes)`<br>
  Pass a numerical NumPy array, axis index and integer number of passes. Returns the repeatedly smoothed array. For spectra, axis 0 is frequency and axis 1 is wavenumber.

## Precipitation driver

[Precipitation_PowerSpectrum.py](Code/prec_ps/Precipitation_PowerSpectrum.py) uses WK99. For file input it additionally imports netCDF4, Dask with array support and Matplotlib. Archive mode uses Numba and Rocket-FFT while `USE_ROCKET_FFT=True`. From the repository root, replace the example path with a concatenated daily file.

```bash
PYTHONPATH=. python Code/prec_ps/Precipitation_PowerSpectrum.py path/to/rain.nc --variable pr --output-dir output/WK99
```

Omitting the input path scans `/work/DATA/CMIP6/freq_day/precipitation_flux`, the configured `DATA_DIR`. The driver writes one NetCDF file and three paired PNG figures per run. The `--variable` option applies only to single-file input.

- `precipitation(ds, variable=None)`<br>
  Pass a Dataset and, optionally, an explicit variable name. Otherwise the driver looks for `pr`, `precipitation_flux` or the corresponding standard name. Returns precipitation with horizontal coordinates named `lat` and `lon`.

- `historical_runs(model_dir)`<br>
  Pass a `pathlib.Path` for one model directory containing historical daily `.nc` files directly inside it. Returns groups keyed by member and grid, with interval records containing file path, calendar and units.

- `tropical_subset(ds)`<br>
  Pass a Dataset with identifiable precipitation and latitude rows within ±15°. Returns a tropical Dataset with variable `pr` for concatenation.

- `calculate_daily_spectra(field, *, use_rocket_fft=False)`<br>
  Pass precipitation with continuous daily timestamps and at least one year for seasonal fitting. Returns a WK99 Dataset.

- `calculate_file(path, variable=None)`<br>
  Pass a `pathlib.Path` to a concatenated daily NetCDF file and optional variable name. Returns the spectra with file metadata.

- `calculate_run(files, model, member, grid)`<br>
  Pass one interval mapping from `historical_runs` and the model, member and grid identifiers. Files must share calendar, units and grid and form a continuous daily series. Returns spectra with run metadata.

- `plot_pair(spectra, keys, titles, filename, normalized=False)`<br>
  Pass spectra from the driver, two spectral variable names, two panel titles and a figure path. Use `normalized=True` for power ratios. Saves a paired figure.

- `save_run(spectra, output_dir, stem=None)`<br>
  Pass driver spectra and an output directory as a `pathlib.Path`. Supply a filename stem for single-file results. The default stem uses model, member and grid metadata.

- `process_archive(output_dir)`<br>
  Pass a `pathlib.Path` for output and ensure `DATA_DIR` is available. Processes historical runs in model subdirectories and exits with a failure status if any fail or none finish.

- `main()`<br>
  Takes no Python arguments. Reads the optional input path, variable and output directory from the command line and selects single-file or archive processing.

## Internal helpers

<details>
<summary>Inputs to private module functions</summary>

These functions support the public calculations above. The calling module prepares their inputs.

### M1 helpers

- `_grid(x, n, samples)`<br>
  Pass a field with uniform global longitude, the transform length in samples and samples per day. Returns temporal frequencies and centered wavenumbers.

- `_transform(data)`<br>
  Pass a finite real NumPy array with time first and longitude last. Returns normalized complex Fourier coefficients.

- `_parity_coefficients(field, start, taper, meridional)`<br>
  Pass an ordered `(time, lat, lon)` field, starting sample index, one-dimensional taper and Boolean meridional flag. Returns both latitude parity components in spectral space.

- `_period_mask(freq, periods)`<br>
  Pass frequencies in cycles/day and a short/long period pair in days. Returns the inclusive frequency mask.

- `_trim(field, edge_days, samples)`<br>
  Pass a field with time, integer days to discard at each end and samples per day. Returns the nonempty interior.

### M2 helpers

- `_standardize(index, months=None)`<br>
  Pass a varying one-dimensional time index and optional calendar month numbers. Returns the standardized index and original standard deviation.

- `_lag_steps(lags, samples, size)`<br>
  Pass lag days, sampling rate per day and record length in samples. Returns validated lag days and integer shifts.

### M3 helpers

- `_pressure(field)`<br>
  Pass a field or Dataset with at least two positive, strictly monotone `plev` values in Pa. Returns a numeric pressure array.

- `_sample_weights(field, area)`<br>
  Pass a field and cell areas or explicit `None`. Returns geographic weights for latitude grids and unit weights otherwise.

- `_bins(x, y, edges, area=None)`<br>
  Pass aligned conditioning values `x`, responses `y`, ordered bin edges and optional cell areas. Returns weighted conditional means, counts and bin limits.

### WK99 helper

- `_finite_block(block, start)`<br>
  Pass a real NumPy data block and the first sample index for error reporting. Validates finiteness and returns a contiguous floating-point block.

</details>

## Tests

Run the synthetic suite from the repository root. It uses no CMIP archive files.

```bash
python -m pytest -q tests
```

<details>
<summary>Test data and inputs for individual checks</summary>

- `wave(k=2, period=48, phase=0, n=384, samples=1)`<br>
  Generates a synthetic rain anomaly. Inputs are signed wavenumber, period in days, phase in radians, record length in samples and samples per day. Choose a sampling count that divides 24.

- `profile()`<br>
  Takes no arguments. Returns a descending pressure coordinate in Pa for column tests.

The driver tests use `_rain(days=384)` to generate synthetic daily NetCDF inputs. Pytest supplies a temporary directory to `test_blank_config_creates_no_output(tmp_path)`, `test_split_rain_end_to_end(tmp_path)`, `test_alignment_and_input_errors(tmp_path)` and `test_short_merged_run_with_budget_fields(tmp_path)`.

The batch tests use `_write_rain(path, model, member="r1", start=0, stop=384)` for synthetic time slices and `_batch(config, *flags)` for shell calls. Pytest supplies the working directory for `test_cli_paths_and_metadata(tmp_path)`, `test_config_validation_and_selection(tmp_path)`, `test_batch_discovers_models_isolates_failure_and_retries(tmp_path)` and `test_summary_weights_models_and_checks_periods(tmp_path)`.

Pytest supplies two additional inputs for the protocol tests.

- `test_parseval_with_nonuniform_latitude_weights(n)`<br>
  Pytest supplies segment lengths of 191 and 192 samples to check odd and even power normalization.

- `test_synthesis_bootstrap_pairing_and_archive(tmp_path)`<br>
  Pytest supplies a temporary directory for NetCDF, CSV and JSON output checks.

| Tests with no arguments | Checks |
| --- | --- |
| `test_inventory_calendar_and_valid_weights()` | Inventory, 360-day calendar, area masks and time gaps |
| `test_direction_parity_power_and_coherence()` | Propagation sign, parity, amplitude and cross-spectra |
| `test_full_record_masks_and_geography()` | Wave separation, reconstruction, variance and spatial skill |
| `test_subdaily_ig_filter_and_nyquist()` | Subdaily inertia–gravity filtering and the Nyquist limit |
| `test_m2_lag_sign_season_and_no_edge_wrap()` | Lag direction, winter dates, propagation and events |
| `test_fixed_observational_eof_and_combined_fields()` | Fixed EOF projection, combined fields and PC diagnostics |
| `test_moving_terrain_pressure_integrals_and_ngms()` | Pressure ordering, terrain, missing layers and stability |
| `test_moist_process_diagnostics()` | Moisture sensitivity, rain partition, RH and radiation |
| `test_budget_signs_decomposition_and_q1()` | Moisture terms, decomposition and apparent heating |
| `test_mse_moving_boundaries_and_flux_signs()` | Variable surface pressure, heating signs and residuals |
| `test_regime_and_projections()` | Mode number, regression slopes and MSE projections |
| `test_subdaily_covariance_lost_by_daily_averaging()` | Difference between subdaily and daily transport |
| `test_b2_ocean_amplitudes_and_b5_columns()` | Winter ocean amplitudes and tropospheric integrals |

</details>
