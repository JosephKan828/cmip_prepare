"""Run one CMIP diagnosis from local settings, command-line paths or models.json.

The historical TaiESM1 labels are fallbacks for files without CMIP metadata.
One file with pr is sufficient. Other fields enable additional diagnostics.
"""
import argparse
from glob import glob
import json
from pathlib import Path
import re
import sys

import dask
import numpy as np
import xarray as xr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.prepare_data import FLUXES, PROFILES, VARIABLES, anomalies, open_run
from src import M0, M1, M2, M3, M4, M5


# ---------- Local settings ----------
# For a single NetCDF containing several CMIP variables, fill in INPUT_FILE.
# Alternatively, fill in the individual entries below. A list of paths works
# for successive time slices. Leave unavailable variables blank.
INPUT_FILE = ""
INPUT_FILES = {
    "pr": "",          # daily precipitation is enough to get started
    "rlut": "",        # outgoing longwave radiation
    "ua": "",          # zonal wind on pressure levels
    "va": "",
    "wap": "",
    "ta": "",
    "hus": "",
    "zg": "",
    "hur": "",
    "ps": "",
    "prc": "",
    "prw": "",
    "sftlf": "",
    "areacella": "",
    "rsdt": "",
    "rsut": "",
    "rsds": "",
    "rsus": "",
    "rlds": "",
    "rlus": "",
    "hfls": "",
    "hfss": "",
}
MODEL = "TaiESM1"
EXPERIMENT = "historical"
MEMBER = "r1i1p1f1"
YEARS = (None, None)  # inclusive first and last year, e.g. (1995, 2014)
OUTPUT_DIR = Path("output") / "diagnostics"
EDGE_DAYS = 100
SAVE_PREPARED = False  # also save the tropical SI fields and wave anomalies
# ------------------------------------


def wave_diagnostics(ds, products, row, *, edge_days, save_prepared):
    """M1 spectra for available fields and M2 rain or enhanced-OLR regressions."""
    area = ds.get("areacella")
    fields = {v: ds[v] for v in ("pr", "rlut") if v in ds}
    if "ua" in ds:
        for level in (850, 200, 250):
            if level * 100 in ds.plev:
                fields[f"u{level}"] = ds.ua.sel(plev=level * 100, drop=True)
    if not fields:
        return

    # All-record fits and FFTs need a continuous series, including summer.
    samples = M0.samples_per_day(ds)
    days = ds.sizes["time"] / samples
    if days < 192:
        print("Skipping M1 and M2: fewer than 192 days for a spectral window.")
        return
    if days < 365:
        print("Short record: annual harmonic removal is for testing only.")
    waves = {}
    for name, field in fields.items():
        anomaly = anomalies(field).compute()
        if not np.isfinite(anomaly.values).all():
            print(f"Skipping {name} FFT: missing values on the tropical grid.")
            continue
        waves[name] = anomaly
        if save_prepared:
            products[f"prepared_{name}_anomaly"] = anomaly

    for name, field in waves.items():
        print(f"M1: {name} spectra")
        wind = waves.get("u850") if name in ("pr", "rlut") else None
        # Enhanced convection is positive for the cross-spectrum.
        invert = name == "rlut" and wind is not None
        source = -field if invert else field
        spec = M1.spectra(source, wind, area=area)
        spec.attrs["signal"] = "-rlut" if invert else name
        products[f"M1_{name}_spectra"] = spec
        if "M1_masks" not in products:
            products["M1_masks"] = M1.wave_masks(spec)
        for mode in M1.MODES:
            if bool(products["M1_masks"][mode].any()):
                metrics = M1.metrics(spec, mode)
                for key, value in metrics.data_vars.items():
                    row[f"{name}_{mode}_{key}"] = float(value)

    if "pr" in waves:
        products["M1_pr_persistence"] = M1.persistence(waves["pr"])
        if "rlut" in waves:
            products["M3_greenhouse"] = M3.greenhouse(waves["pr"], waves["rlut"], area=area)
            row["weak_gef"] = float(products["M3_greenhouse"].weak_gef)
        signal, label = waves["pr"], "pr"
    elif "rlut" in waves:
        signal, label = (-waves["rlut"]).rename("negative_rlut"), "negative_rlut"
    else:
        return

    if days - 2 * edge_days <= 30:
        print("Skipping filtering and M2: need more than 30 days after edge trimming.")
        return

    print(f"M1–M2: {label} wave maps and lag regressions")
    # A time-only filter on a fixed, complete box mean gives the B4 local
    # index. Keep it separate from the directional MJO mask used for maps.
    index = M1.time_filter(M2.local_index(signal, area=area), (20, 100), edge_days=edge_days)
    products[f"M2_{label}_local_index"] = index
    indices = {}
    winter = index.where(index.time.dt.month.isin(M0.WINTER))
    if int(winter.count()) > 1 and float(winter.std()) > 0:
        indices["winter"] = (index, range(-30, 31), M0.WINTER)
        section = M2.longitude_lag(signal.sel(time=index.time), index, months=M0.WINTER, area=area)
        products[f"M2_{label}_winter_hov"] = section
        ridge = M2.ridge_speed(section)
        products[f"M2_{label}_ridge"] = ridge
        row[f"{label}_ridge_speed"] = float(ridge.speed)
    else:
        print("Skipping winter regression: no varying winter index after trimming.")

    for mode in ("MJO", "Kelvin"):
        filtered = M1.wave_filter(signal, mode, edge_days=edge_days)
        products[f"M1_{label}_{mode}_filtered"] = filtered
        products[f"M1_{label}_{mode}_seasonal"] = M1.activity(filtered, by="season", area=area)
        if mode == "Kelvin":
            kelvin = M2.local_index(filtered, area=area)
            if float(kelvin.std()) > 0:
                indices["Kelvin"] = (kelvin, range(-10, 11), None)
                products[f"M2_{label}_Kelvin_index"] = kelvin
                products[f"M2_{label}_Kelvin_hov"] = M2.longitude_lag(
                    signal.sel(time=kelvin.time), kelvin, range(-10, 11), area=area)

    # Reduce latitude before fitting the seasonal cycle to avoid loading an
    # entire four-dimensional profile variable for each longitude section.
    for name in PROFILES:
        if name not in ds or not indices:
            continue
        field = ds[name].where(ds.plev <= ds.ps) if "ps" in ds else ds[name]
        mean = M0.area_mean(field, lat=(-10, 10), dims="lat", area=area)
        response = anomalies(mean).compute()
        for band, (ref, lags, months) in indices.items():
            products[f"M2_{label}_{band}_{name}"] = M2.lag_regression(
                response.sel(time=ref.time), ref, lags, months=months)


def process_diagnostics(ds, products, row):
    """M3 and M4 physical diagnostics using unfiltered, simultaneous inputs."""
    area = ds.get("areacella")
    ocean = ds.sftlf < .5 if "sftlf" in ds else None
    if {"pr", "prc"} <= set(ds):
        products["M3_convective_fraction"] = M3.convective_fraction(ds.pr, ds.prc).mean("time")
    if set(FLUXES) <= set(ds):
        products["M4_fluxes"] = M4.fluxes(ds)
    if "plev" not in ds.dims:
        return
    levels = set(ds.plev.values)
    if ocean is not None and {"pr", "hur"} <= set(ds) and {70000, 85000} <= levels:
        rh = M3.rh_percentiles(ds.pr, ds.hur, ocean, area=area)
        products["M3_rh_percentiles"] = rh
        row["delta_rhcp"] = float(rh.delta_rhcp.compute())

    if "ps" not in ds or len(levels) < 2:
        return
    profiles = {k: ds[k].where(ds.plev <= ds.ps) for k in PROFILES if k in ds}
    if {"hus", "ua", "va", "wap"} <= profiles.keys():
        print("M4: pressure-level moisture budget")
        q = M4.moisture_budget(profiles["hus"], profiles["ua"], profiles["va"], profiles["wap"])
        products["M4_moisture_budget"] = q
        if min(levels) <= 70000 and max(levels) >= 85000:
            products["M4_sumatra"] = M4.sumatra(q, ds.ps, area=area)

    if not {"ta", "hus"} <= profiles.keys():
        return
    if min(levels) > 10000 or max(levels) < 100000:
        print("Skipping tropospheric columns: pressure levels must span 100–1000 hPa.")
        return
    print("M3: tropospheric moisture")
    products["M3_moisture"] = M3.moisture(profiles["hus"], profiles["ta"], ds.ps)
    if "zg" not in profiles:
        return
    energy = M3.static_energy(profiles["ta"], profiles["zg"], profiles["hus"])
    if ocean is not None and "wap" in profiles:
        means = xr.Dataset(dict(h=energy.h, s=energy.s, wap=profiles["wap"], ps=ds.ps))
        pool = M0.area_mean(means.where(ocean).mean("time"), (60, 180), (-15, 15), area=area)
        stability = M3.ngms(pool.wap, pool.h, pool.s, pool.ps)
        products["M3_ngms"] = stability
        row["ngms"] = float(stability.ngms.compute())
    if {"ua", "va", "wap"} <= profiles.keys():
        winds = (profiles["ua"], profiles["va"], profiles["wap"])
        q1 = M4.apparent_heating(profiles["ta"], *winds)
        products["M4_regime_columns"] = M4.regime_columns(
            profiles["hus"], energy.s, profiles["wap"], q1, ds.ps)
        if "M4_fluxes" in products:
            print("M4: truncated MSE budget with full-column fluxes")
            products["M4_mse_budget"] = M4.mse_budget(
                energy.h, *winds, ds.ps, products["M4_fluxes"])


def run(files, *, combined="", years=(None, None), output_dir=OUTPUT_DIR,
        edge_days=EDGE_DAYS, save_prepared=SAVE_PREPARED, model=None, experiment=None,
        member=None, grid=None, calendar=None, dry_run=False):
    """Prepare one run, execute supported diagnostics and return the output folder."""
    if type(edge_days) is not int or edge_days < 0:
        raise ValueError("Use a nonnegative integer for EDGE_DAYS.")
    if (not isinstance(years, (tuple, list)) or len(years) != 2
            or any(v is not None and type(v) is not int for v in years)
            or (None not in years and years[0] > years[1])):
        raise ValueError("Provide an increasing pair of years, optionally open-ended.")
    if not isinstance(save_prepared, bool):
        raise ValueError("save_prepared must be a boolean.")
    with dask.config.set(scheduler="synchronous"), open_run(files, combined=combined, years=years) as ds:
        # Never relabel a model as a different requested run.
        for attr, expected in (("source_id", model), ("experiment_id", experiment),
                               ("variant_label", member), ("grid_label", grid)):
            if expected and attr in ds.attrs and expected != ds.attrs[attr]:
                raise ValueError(f"Expected {attr}={expected}, found {ds.attrs[attr]}.")
        actual_calendar = ds.time.encoding.get("calendar", ds.time.dt.calendar)
        if calendar and calendar != actual_calendar:
            raise ValueError(f"Expected calendar={calendar}, found {actual_calendar}.")
        row = dict(model=ds.attrs.get("source_id", model or MODEL),
                   experiment=ds.attrs.get("experiment_id", experiment or EXPERIMENT),
                   member=ds.attrs.get("variant_label", member or MEMBER))
        start, end = (str(t)[:10] for t in ds.time.values[[0, -1]])
        if any("/" in label or "\\" in label for label in row.values()):
            raise ValueError("Use simple model, experiment and member identifiers.")
        folder = Path(output_dir).expanduser() / ("_".join(row.values()) + f"_{start}_{end}")
        print(f"M0: {folder.name} — {', '.join(ds.data_vars)}")
        if dry_run:
            print(f"Calendar {actual_calendar}, grid {ds.attrs.get('grid_label', grid) or 'unspecified'}")
            print(f"Combined {combined or 'none'}, variable inputs {files}")
            return folder
        names = [name for name in ds if "time" in ds[name].dims]
        products = {"M0_climatology": M0.climatology(ds, names)}
        if save_prepared:
            products["prepared_fields"] = ds
        wave_diagnostics(ds, products, row, edge_days=edge_days, save_prepared=save_prepared)
        process_diagnostics(ds, products, row)

        settings = dict(start=start, end=end, calendar=actual_calendar,
                        grid=ds.attrs.get("grid_label", grid),
                        run={k: row[k] for k in M5.KEYS},
                        samples_per_day=M0.samples_per_day(ds), latitude_limit=25,
                        window_days=192, overlap_days=96, taper_days=15, edge_days=edge_days,
                        annual_harmonics=3, detrend=False, save_prepared=save_prepared,
                        combined=_paths(combined), files={k: _paths(v) for k, v in files.items() if v},
                        products=list(products))
        print(f"M5: writing {len(products)} NetCDF products to {folder}")
        M5.archive(folder, products, [row], settings, engine="h5netcdf")
        M0.availability(ds).to_csv(folder / "availability.csv")
        return folder


def _paths(value):
    """Keep time slices as separate paths in settings.json."""
    return [str(path) for path in value] if isinstance(value, (list, tuple)) else str(value)


def _resolve(value, base, labels):
    """Expand input templates and quoted glob patterns without invoking a shell."""
    if not value:
        return ""
    paths = []
    for entry in value if isinstance(value, list) else [value]:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("Use a filename, a pattern or a list of nonempty strings.")
        for name, label in labels.items():
            entry = entry.replace("{" + name + "}", label)
        path = base / Path(entry).expanduser()
        matches = [str(path)] if path.is_file() else sorted(glob(str(path)))
        if not matches or not all(Path(match).is_file() for match in matches):
            raise ValueError(f"No matching input files for {path}.")
        paths.extend(matches)
    return paths[0] if len(paths) == 1 else paths


def _expand_models(entries, directory):
    """Optionally expand a '*' model into one run per visible model directory."""
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each run must be a JSON object.")
        if entry.get("model") != "*":
            yield entry
            continue
        if directory is None or not directory.is_dir():
            raise ValueError("Set model_directory to a directory of model folders for model='*'.")
        for folder in sorted(directory.iterdir()):
            if folder.is_dir() and not folder.name.startswith("."):
                yield {**entry, "model": folder.name}


def configured_runs(config, filters):
    """Select unique model/experiment/member entries without opening data files."""
    config = Path(config).expanduser().resolve()
    data = json.loads(config.read_text(encoding="utf-8"))
    shared = {"years", "edge_days", "save_prepared", "files"}
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise ValueError("Expected a JSON object with a runs list.")
    unknown = set(data) - shared - {"runs", "model_directory"}
    if unknown:
        raise ValueError(f"Unknown configuration settings: {unknown}")
    directory = data.get("model_directory")
    if directory and not isinstance(directory, str):
        raise ValueError("model_directory must be a path string.")
    directory = config.parent / Path(directory).expanduser() if directory else None
    defaults = {key: data[key] for key in shared if key in data}
    selected = []
    seen = set()
    for item in _expand_models(data["runs"], directory):
        unknown = set(item) - shared - set(M5.KEYS) - {"grid", "calendar", "combined"}
        if unknown:
            raise ValueError(f"Unknown run settings: {unknown}")
        if any(not isinstance(item.get(key, ""), str) for key in ("grid", "calendar")):
            raise ValueError("grid and calendar must be strings.")
        if not all(isinstance(item.get(k), str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]*", item[k])
                   for k in M5.KEYS):
            raise ValueError("Each entry needs a simple model, experiment and member identifier.")
        if any(value and item[k] != value for k, value in filters.items()):
            continue
        if not all(isinstance(x.get("files", {}), dict) for x in (data, item)):
            raise ValueError("files must map CMIP variable names to input paths.")
        files = {**data.get("files", {}), **item.get("files", {})}
        if set(files) - set(VARIABLES):
            raise ValueError(f"Unknown variables: {set(files) - set(VARIABLES)}")
        if not item.get("combined") and not any(files.values()):
            continue
        key = "_".join(item[k] for k in M5.KEYS)
        if key in seen:
            raise ValueError(f"Duplicate run identifier: {key}")
        seen.add(key)
        options = {**defaults, **item, "files": files}
        if directory:
            options["model_directory"] = str(directory)
        selected.append(options)
    if not selected:
        raise ValueError("No configured runs match. Fill in at least one input path and check filters.")
    return selected


def main(argv=None):
    """Run a selected configuration or one explicit set of local input files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON run configuration, e.g. Code/models.json")
    parser.add_argument("--list-runs", action="store_true", help="list configured nonblank runs")
    for key in M5.KEYS:
        parser.add_argument("--" + key, help=f"select or verify the {key} identifier")
    parser.add_argument("--input", action="append", help="combined NetCDF file or pattern, repeat for slices")
    parser.add_argument("--file", action="append", metavar="VAR=PATH",
                        help="one CMIP variable file or pattern, repeat for variables or time slices")
    parser.add_argument("--years", type=int, nargs=2, metavar=("START", "END"), help="inclusive years")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--edge-days", type=int)
    parser.add_argument("--save-prepared", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dry-run", action="store_true", help="check inputs and metadata without writing")
    args = parser.parse_args(argv)
    labels = {k: getattr(args, k) for k in M5.KEYS if getattr(args, k) is not None}
    base = Path.cwd()
    if args.config:
        if args.file or args.input:
            parser.error("Use --config or explicit input paths separately.")
        entries = configured_runs(args.config, labels)
        if args.list_runs:
            for item in entries:
                print("\t".join(item[k] for k in M5.KEYS))
            return
        if len(entries) != 1:
            parser.error("Select one run with --model, --experiment and --member or use run_batch.sh.")
        options = entries[0]
        base = args.config.expanduser().resolve().parent
        labels = {k: options.get(k, "") for k in (*M5.KEYS, "grid")}
        if "model_directory" in options:
            labels["model_directory"] = options.pop("model_directory")
    else:
        if args.list_runs:
            parser.error("--list-runs requires --config.")
        if args.file or args.input:
            files = {}
            for spec in args.file or []:
                name, _, value = spec.partition("=")
                if name not in VARIABLES or not value:
                    parser.error("Use --file VAR=PATH with a supported CMIP variable.")
                files.setdefault(name, []).append(value)
            options = dict(files=files, combined=args.input or "", **labels)
        else:
            options = dict(files=INPUT_FILES, combined=INPUT_FILE, **labels)
    for key in ("years", "edge_days", "save_prepared"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    options["files"] = {k: _resolve(v, base, labels) for k, v in options["files"].items() if v}
    options["combined"] = _resolve(options.get("combined"), base, labels)
    run(**options, output_dir=args.output_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Cannot run diagnostics: {error}") from error
