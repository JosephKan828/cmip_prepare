"""
Calculate WK99 spectra from a concatenated NetCDF file or the CMIP6 archive.

Run with a path to a daily precipitation file, or omit the path to scan the
historical archive. Use --help for the available options.
"""


# ====================================================
# Import packages
# ====================================================
import argparse
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import sys
import numpy as np
import xarray as xr

from glob import glob
from matplotlib import pyplot as plt

# ====================================================
# Load dataset
# ====================================================
# load historical precipitation data
import re
from dask import config as dask_config
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.wk99 as wk99

# Requires numpy, scipy, xarray, netCDF4, cftime, dask[array] and matplotlib.
DATA_DIR = Path("/work/DATA/CMIP6/freq_day/precipitation_flux")
OUTPUT_DIR = Path("output/WK99")
USE_ROCKET_FFT = True  # True requires numba and rocket-fft.


def precipitation(ds, variable=None):
    """Select precipitation and standardize its horizontal coordinate names."""
    if variable is None:
        variable = next((name for name in ("pr", "precipitation_flux") if name in ds.data_vars), None)
        if variable is None:
            variable = next((name for name in ds.data_vars
                             if ds[name].attrs.get("standard_name") == "precipitation_flux"), None)
        if variable is None:
            raise ValueError("No precipitation flux variable found. Specify its name with --variable.")

    if variable not in ds.data_vars:
        raise ValueError(f"Variable {variable!r} is unavailable. Data variables: {', '.join(ds.data_vars)}")
    field = ds[variable]
    aliases = {"latitude": "lat", "longitude": "lon"}
    field = field.rename({k: v for k, v in aliases.items() if k in field.dims})
    if any(dim not in field.indexes for dim in ("time", "lat", "lon")):
        raise ValueError("Expected one-dimensional time, latitude and longitude coordinates.")
    return field


def historical_runs(model_dir):
    """Group global historical files by ensemble member and grid.

    Check the model directory first, then europe/. Prefer the direct copy
    when the same global time interval also appears in europe/.
    """
    groups = {}
    for folder in (model_dir, ):
        for filename in sorted(glob(str(folder / "*.nc"))):
            path = Path(filename)
            try:
                with xr.open_dataset(path, engine="netcdf4") as ds:
                    attrs = ds.attrs
                    experiment = attrs.get("experiment_id")
                    if experiment is None and "historical" in path.stem.split("_"):
                        experiment = "historical"
                    if experiment != "historical":
                        continue
                    if attrs.get("frequency", "day") != "day":
                        continue
                    if attrs.get("source_id", model_dir.name) != model_dir.name:
                        raise ValueError("source_id differs from the model directory.")

                    field = precipitation(ds)
                    lon = np.sort(field.lon.values.astype(float))
                    if lon.size < 3 or not np.allclose(np.diff(lon), 360 / lon.size, atol=5e-5):
                        raise ValueError("A uniform, global longitude grid is required.")
                    if not np.any(np.abs(field.lat.values) <= 15):
                        raise ValueError("No data within 15°S–15°N.")

                    # Standard CMIP6 names contain ..._historical_r1i1p1f1_gn_...
                    match = re.search(r"_(r\d+i\d+p\d+f\d+)(?:_(g[\w-]+?))?(?:_|$)", path.stem)
                    member = attrs.get("variant_label") or attrs.get("member_id")
                    member = member or (match[1] if match else "unknown-member")
                    grid = attrs.get("grid_label") or (match[2] if match else None) or "unknown-grid"
                    if not all(re.fullmatch(r"[A-Za-z0-9-]+", key) for key in (member, grid)):
                        raise ValueError("Invalid member or grid identifier.")

                    start, end = map(str, field.time.values[[0, -1]])
                    calendar = field.time.dt.calendar
                    units = field.attrs.get("units", "")
                    files = groups.setdefault((member, grid), {})
                    interval = (start, end)
                    if interval in files and files[interval][0].parent != folder:
                        print(f"  Skipping duplicate interval in {path}")
                        continue
                    if interval in files:
                        raise ValueError(f"Duplicate interval also present in {files[interval][0]}")
                    files[interval] = (path, calendar, units)
            except (OSError, ValueError, KeyError, IndexError) as error:
                print(f"  Skipping {path}: {error}", file=sys.stderr)
    return groups


def tropical_subset(ds):
    """Keep the equatorial belt and drop ancillary variables before concatenation."""
    field = precipitation(ds)
    rows = np.flatnonzero(np.abs(field.lat.values) <= 15)
    return field.isel(lat=slice(rows[0], rows[-1] + 1)).to_dataset(name="pr")


def calculate_daily_spectra(field, *, use_rocket_fft=False):
    """Check the daily time axis before running the shared WK99 analysis."""
    if not hasattr(field.time, "dt"):
        raise ValueError("Expected decoded NetCDF time coordinates with a date and calendar.")
    intervals = np.diff(field.time.values).astype("timedelta64[us]")
    if not np.all(intervals == np.timedelta64(1, "D")):
        raise ValueError("Daily timestamps must be in order with no gaps or overlaps.")
    return wk99.wk99(field, remove_seasonal=True, use_rocket_fft=use_rocket_fft)


def calculate_file(path, variable=None):
    """Compute spectra from a concatenated daily precipitation NetCDF file."""
    with xr.open_dataset(path, engine="netcdf4", chunks={"time": wk99.WINDOW_DAYS}) as ds:
        field = precipitation(ds, variable)
        spectra = calculate_daily_spectra(field)
        source = ds.attrs.get("source_id") or field.attrs.get("source_id") or path.stem
        spectra.attrs.update(
            title="Daily precipitation wavenumber–frequency spectra",
            source=source, source_id=source, input_file=path.name, input_file_count=1,
        )
        for name in ("experiment_id", "variant_label", "grid_label"):
            if name in ds.attrs:
                spectra.attrs[name] = ds.attrs[name]
    return spectra


def calculate_run(files, model, member, grid):
    """Calculate WK99 power on all complete windows across the time slices.

    Retain the native precipitation units. WK99 sums power over latitude,
    so absolute power depends on the number of tropical latitude rows.
    """
    records = [files[key] for key in sorted(files)]
    if len({(calendar, units) for _, calendar, units in records}) != 1:
        raise ValueError("Inconsistent calendars or precipitation units between files.")
    paths = [path for path, _, _ in records]

    # Keep one model in progress and let WK99 consume blocks of the tropical field.
    with xr.open_mfdataset(
        paths, engine="netcdf4", preprocess=tropical_subset,
        combine="nested", concat_dim="time", join="exact",
        data_vars="minimal", coords="minimal", compat="equals",  # type: ignore[arg-type]
        chunks={"time": 96}, parallel=False,
    ) as ds:
        spectra = calculate_daily_spectra(ds["pr"], use_rocket_fft=USE_ROCKET_FFT)

    spectra.attrs.update(
        title="Historical daily precipitation wavenumber–frequency spectra",
        source=model, source_id=model, experiment_id="historical",
        variant_label=member, grid_label=grid, input_file_count=len(paths),
    )
    return spectra


# ====================================================
# Visualize power spectra
# ====================================================
def plot_pair(spectra, keys, titles, filename, normalized=False):
    """Save one pair with a shared color scale and eastward-positive wavenumbers."""
    view = spectra.sel(wavenumber=slice(-15, 15)).isel(frequency=slice(1, None))
    k = view.wavenumber.values
    freq = view.frequency.values
    panels = np.stack([view[key].values for key in keys])

    if normalized:
        colors = dict(cmap="Blues", vmin=0.8, vmax=2.3)
        label = "Power / background"
    else:
        with np.errstate(divide="ignore"):
            panels = np.log10(panels)
        finite = panels[np.isfinite(panels)]
        low, high = np.percentile(finite, [2, 100]) if finite.size else (-1, 1)
        colors = dict(cmap="viridis", vmin=low, vmax=high)
        label = r"$\log_{10}$ power"
        if view[keys[0]].attrs.get("units"):
            label += f"  [{view[keys[0]].attrs['units']}]"

    info = spectra.attrs
    if "input_file" in info:
        heading = f"{info['source_id']}   ·   Daily precipitation"
    else:
        heading = (f"{info['source_id']}   ·   Historical precipitation   ·   "
                   f"{info['variant_label']}   ·   {info['grid_label']}")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), sharey=True, layout="constrained")
    try:
        fig.suptitle(
            f"{heading}\n{info['period']}   ·   15°S–15°N",
            fontsize=12, color="#203b51",
        )
        periods = (30, 6, 3)
        for ax, panel, title in zip(axes, panels, titles):
            image = ax.pcolormesh(k, freq, panel, shading="nearest", **colors)
            ax.axvline(0, color="0.4", lw=0.7)
            for days in periods:
                ax.axhline(1 / days, color="0.55", ls="--", lw=0.7)
            ax.set(
                title=title, xlabel="Zonal wavenumber  (eastward +)",
                xlim=(k[0] - 0.5, k[-1] + 0.5), ylim=(0, freq[-1]),
            )
        axes[0].set_ylabel("Frequency  (cycles/day)")
        right = axes[1].secondary_yaxis("right")
        right.set_yticks([1 / p for p in periods], [f"{p} d" for p in periods])
        right.tick_params(labelsize=9, length=2, colors="#425766")
        fig.colorbar(image, ax=axes, label=label, pad=0.025, extend="both" if normalized else "min")
        fig.savefig(filename, dpi=180, facecolor="white")
    finally:
        plt.close(fig)


def save_run(spectra, output_dir, stem=None):
    """Write the complete NetCDF and three PNG pairs."""
    info = spectra.attrs
    if stem is None:
        stem = (f"pr_day_{info['source_id']}_historical_"
                f"{info['variant_label']}_{info['grid_label']}_WK99")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as folder:
        prefix = Path(folder) / stem
        wk99.save_spectra(spectra, f"{prefix}.nc")
        plot_pair(spectra, ("symmetric", "antisymmetric"),
                  ("Symmetric power", "Antisymmetric power"), f"{prefix}_raw.png")
        plot_pair(spectra, ("mean_power", "background"),
                  ("Mean power", "Smoothed background"), f"{prefix}_background.png")
        plot_pair(spectra, ("symmetric_ratio", "antisymmetric_ratio"),
                  ("Symmetric / background", "Antisymmetric / background"),
                  f"{prefix}_normalized.png", normalized=True)
        for product in Path(folder).iterdir():
            product.replace(output_dir / product.name)
    print(f"  Saved {stem}.nc and three figures in {output_dir}", flush=True)


# ====================================================
# Process historical simulations
# ====================================================
def process_archive(output_dir):
    """Process each model separately and report unsuccessful series."""
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"CMIP6 precipitation directory unavailable: {DATA_DIR}")
    completed = 0
    failed = 0
    with dask_config.set(scheduler="synchronous"):
        for folder in sorted(DATA_DIR.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            model = folder.name
            print(f"Processing {model}", flush=True)
            runs = historical_runs(folder)
            if not runs:
                print("  No matching global daily historical precipitation files.", file=sys.stderr)
                continue
            for (member, grid), files in sorted(runs.items()):
                print(f"  {member} {grid} · {len(files)} file(s)", flush=True)
                try:
                    spectra = calculate_run(files, model, member, grid)
                    save_run(spectra, output_dir / model)
                    completed += 1
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    failed += 1
                    print(f"  Failed {model} {member} {grid}: {error}", file=sys.stderr)
    print(f"Completed {completed} series. Failed {failed} series.")
    if failed or not completed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Compute WK99 spectra from daily precipitation.")
    parser.add_argument("input", nargs="?", type=Path,
                        help="concatenated NetCDF file (omit to scan the CMIP6 archive)")
    parser.add_argument("--variable", help="precipitation variable in the input file (default: auto-detect)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="output directory (default: %(default)s)")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    if args.input is None:
        if args.variable is not None:
            parser.error("--variable requires a NetCDF input file.")
        process_archive(args.output_dir.expanduser())
        return

    path = args.input.expanduser()
    try:
        with dask_config.set(scheduler="synchronous"):
            spectra = calculate_file(path, args.variable)
        save_run(spectra, args.output_dir.expanduser(), f"{path.stem}_WK99")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {path}: {error}\n")


if __name__ == "__main__":
    main()
