"""Composite daily specific humidity around peaks in saved rainfall indices."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import dask
import numpy as np
import pandas as pd
import xarray as xr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.prepare_data import anomalies, open_run
from Code.summarize import collect_runs
from src import M0, M2

REGION = {"lon": (85, 95), "lat": (-10, 10)}
THRESHOLD = 1.0
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 0
RUN_KEYS = ["model", "experiment", "member"]


@dataclass(frozen=True)
class Band:
    index_file: str
    months: tuple[int, ...] | None
    spacing_days: int
    window_days: int
    profile_lag: int


BANDS = {
    "MJO": Band("M2_pr_local_index.nc", M0.WINTER, 30, 30, 10),
    "Kelvin": Band("M2_pr_Kelvin_index.nc", None, 7, 10, 3),
}


def humidity_anomalies(settings):
    """Average over a fixed set of valid cells at each pressure, then deseasonalize."""
    inputs = settings["files"]
    selected = {name: inputs[name] for name in ("hus", "ps", "areacella") if inputs.get(name)}
    years = (int(settings["start"][:4]), int(settings["end"][:4]))
    with dask.config.set(scheduler="synchronous"), open_run(
        selected, combined=settings.get("combined", ""), years=years
    ) as dataset:
        humidity = M0.region(dataset.hus, **REGION).sel(
            time=slice(settings["start"], settings["end"])
        )
        if "ps" in dataset:
            surface = dataset.ps.sel(time=humidity.time, lon=humidity.lon, lat=humidity.lat)
            humidity = humidity.where(humidity.plev <= surface)
        humidity = humidity.load()
        finite = np.isfinite(humidity).all("time")
        weights = M0.weights(humidity, dataset.get("areacella")).broadcast_like(finite)
        total_area = weights.sum(("lat", "lon"))
        valid_fraction = M0.divide(weights.where(finite, 0).sum(("lat", "lon")), total_area)
        coverage = xr.Dataset({
            "valid_cells": (finite & (weights > 0)).sum(("lat", "lon")),
            "valid_area_fraction": valid_fraction,
        })
        mean = humidity.where(finite).weighted(weights).mean(("lat", "lon"))
    supported = coverage.valid_cells > 0
    if not bool(supported.any()):
        raise ValueError("No pressure levels have complete humidity in the response box.")
    # A completely unsupported pressure level remains blank in the exported profiles.
    response = anomalies(mean.where(supported, drop=True)).reindex(plev=mean.plev)
    return response, coverage


def composite_band(folder, response, band):
    """Reuse the documented M2 peak selection on the edge-trimmed rainfall index."""
    with xr.open_dataset(folder / band.index_file, engine="h5netcdf") as source:
        index = source["index"].load()
    aligned = response.sel(time=index.time).dropna("plev", how="all")
    result = M2.event_composite(
        aligned, index, range(-band.window_days, band.window_days + 1),
        spacing_days=band.spacing_days, threshold=THRESHOLD, months=band.months,
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
    )
    peaks = result.peak_time.values
    reference = index if band.months is None else index.where(index.time.dt.month.isin(band.months))
    center = float(reference.mean())
    std = float(reference.std())
    amplitude = index.sel(time=peaks).values
    events = pd.DataFrame({
        "peak_date": [str(date)[:10] for date in peaks],
        "rainfall_index_mm_day": amplitude * M0.DAY,
        "peak_z": (amplitude - center) / std,
        "reference_mean_mm_day": center * M0.DAY,
        "reference_sd_mm_day": std * M0.DAY,
    })
    # Keep NaNs at unsupported levels in the numerical table.
    result = result.reindex(plev=response.plev)
    profile = xr.Dataset({
        "hus_anomaly_g_kg": 1000 * result.composite,
        "lower_95_g_kg": 1000 * result.interval.sel(quantile=.025, drop=True),
        "upper_95_g_kg": 1000 * result.interval.sel(quantile=.975, drop=True),
    }).to_dataframe().reset_index()
    profile = profile.rename(columns={"lag": "lag_days", "plev": "pressure_pa"})
    profile["event_count"] = len(events)
    return profile, events


def calculate(paths):
    """Return profiles, selected peaks and pressure-level coverage for completed runs."""
    _, runs = collect_runs(paths)
    profiles, events, coverage = [], [], []
    for run in runs.sort_values(RUN_KEYS).to_dict("records"):
        folder = Path(run["directory"])
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))["settings"]
        if settings["samples_per_day"] != 1:
            raise ValueError(f"{folder.name} requires saved daily indices and humidity")
        identity = {key: run[key] for key in RUN_KEYS}
        print(f"Reading daily humidity for {folder.name}", flush=True)
        response, cells = humidity_anomalies(settings)
        support = cells.to_dataframe().reset_index().rename(columns={"plev": "pressure_pa"})
        coverage.append(support.assign(**identity))
        for mode, band in BANDS.items():
            profile, peaks = composite_band(folder, response, band)
            profiles.append(profile.assign(**identity, wave=mode))
            events.append(peaks.assign(**identity, wave=mode, calendar=run["calendar"]))
            print(f"  {mode}  {len(peaks)} events", flush=True)
    return (
        runs,
        pd.concat(profiles, ignore_index=True),
        pd.concat(events, ignore_index=True),
        pd.concat(coverage, ignore_index=True),
    )


def export_tables(output, profiles, events, coverage):
    columns = [
        ("profiles.csv", profiles, RUN_KEYS + ["wave", "lag_days", "pressure_pa", "event_count",
                                               "hus_anomaly_g_kg", "lower_95_g_kg", "upper_95_g_kg"]),
        ("events.csv", events, RUN_KEYS + ["wave", "calendar", "peak_date", "peak_z",
                                           "rainfall_index_mm_day", "reference_mean_mm_day", "reference_sd_mm_day"]),
        ("coverage.csv", coverage, RUN_KEYS + ["pressure_pa", "valid_cells", "valid_area_fraction"]),
    ]
    for filename, data, ordered in columns:
        data[ordered].to_csv(output / filename, index=False, float_format="%.9g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="completed batch or run directories")
    parser.add_argument("--output-dir", type=Path, help="default is vertical_composites under the first input")
    args = parser.parse_args()
    output = args.output_dir or args.paths[0] / "vertical_composites"
    try:
        from Code.plot_composite_profiles import write_report

        runs, profiles, events, coverage = calculate(args.paths)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as working_directory:
            stage = Path(working_directory)
            export_tables(stage, profiles, events, coverage)
            write_report(stage, runs, profiles, events, coverage)
            for file in stage.iterdir():
                file.replace(output / file.name)
        print(f"Saved composite profiles, event selection criteria and tables under {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot composite vertical profiles: {error}\n")


if __name__ == "__main__":
    main()
