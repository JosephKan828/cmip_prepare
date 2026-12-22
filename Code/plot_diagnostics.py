"""Plot saved CMIP diagnostics and compare members averaged within each model.

From the repository root, run python Code/plot_diagnostics.py BATCH_DIR.
Only saved products and metrics are read. No access to the CMIP archive is needed.
"""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Code.summarize import collect_runs, run_folders
from src import M0, M5

INK, TEAL, ORANGE = "#19344c", "#007e83", "#ce5933"
STYLE = {"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
         "axes.edgecolor": "#9dafba", "axes.facecolor": "#edf2f5",
         "axes.spines.top": False, "axes.spines.right": False,
         "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
         "axes.titlepad": 9, "axes.titlesize": 11, "axes.formatter.useoffset": False}
SCALES = {"kg m-2 s-1": (M0.DAY, "mm/day"), "kg kg-1": (1000, "g/kg"),
          "kg kg-1 s-1": (1000 * M0.DAY, "g/kg/day"), "W m-2": (1, "W/m²"),
          "J m-2": (1, "J/m²"), "kg m-2": (1, "kg/m²"), "m s-1": (1, "m/s")}
MASK_COLORS = {"MJO": "#b02151", "Kelvin": "#0f8c8d", "ER": "#5147ab",
               "MRG": "#a33874", "EIG": "#008692", "WIG1": "#ce7832", "WIG2": "#496c9a"}
DEFAULT_METRICS = ("pr_MJO_east_west", "pr_MJO_std", "pr_MJO_speed", "pr_ridge_speed",
                   "pr_Kelvin_std", "pr_Kelvin_speed")
LABELS = {"pr": "Rainfall", "hus": "Specific humidity", "rlut": "OLR",
          "-rlut": "Negative OLR", "negative_rlut": "Negative OLR",
          "ta": "Air temperature", "ua": "Zonal wind", "va": "Meridional wind",
          "wap": "Pressure velocity", "zg": "Geopotential height", "hur": "Relative humidity"}
RAINFALL_WAVE_COLORS = {"MJO": "YlGn", "Kelvin": "YlGnBu"}
RAINFALL_ANOMALY_BOUNDS = (-5, 5)
RAINFALL_ANOMALY_TICKS = (-5, -2.5, 0, 2.5, 5)
FIELD_STYLES = {
    ("M0_climatology", "pr"): ("BrBG", (0, 15), "max", (0, 3, 6, 9, 12, 15)),
    ("M0_climatology", "hus"): ("Blues", (0, 20), "max", None),
    ("M1_pr_persistence", "pr"): ("BrBG", (0, 1), "min", None),
}
COASTLINE_FILE = Path(__file__).with_name("data") / "natural_earth_110m_coastline.geojson"


@contextmanager
def figure(path, title, note, count=1, cols=2, size=None, width=None, **kwargs):
    """Save a named panel set and release its artists even if plotting fails."""
    cols = min(cols, count)
    rows = (count + cols - 1) // cols
    default_width = 10 if cols == 1 else 6.3 * cols
    size = size or (width or default_width, 3.4 * rows + 1.2)
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=size,
                             layout="constrained", **kwargs)
    try:
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.supxlabel(note, fontsize=9, color="#466073")
        for ax in axes.flat[count:]:
            ax.remove()
        yield fig, axes.ravel()[:count]
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, facecolor="white")
    finally:
        plt.close(fig)


def limits(values, signed=False):
    """Finite color range, including a usable scale for a constant field."""
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    if not a.size:
        return (-1, 1) if signed else (0, 1)
    lo, hi = a.min(), a.max()
    if signed:
        bound = max(abs(lo), abs(hi)) or 1
        return -bound, bound
    if lo == hi:
        pad = abs(lo) * 0.05 or 1
        return lo - pad, hi + pad
    return lo, hi


def mesh(ax, field, x, y, *, cmap="viridis", bounds=None):
    """Draw a coordinate-aware section. Missing cells retain the grey background."""
    field = field.transpose(y, x)
    ycoord = field[y].values / 100 if y == "plev" else field[y].values
    lo, hi = bounds or limits(field.values)
    image = ax.pcolormesh(field[x].values, ycoord, field.values, cmap=cmap,
                          shading="auto", vmin=lo, vmax=hi)
    if x == "lon":
        ax.set(xlabel="Longitude (°E)", xticks=np.arange(0, 360, 60))
    if y == "plev":
        ax.set_ylabel("Pressure (hPa)")
        if len(ycoord) > 1:
            ax.set_ylim(ycoord.max(), ycoord.min())
        else:
            ax.invert_yaxis()
    elif y == "lat":
        ax.set_ylabel("Latitude (°N)")
    elif y == "lag":
        ax.set_ylabel("Lag (days)")
    if not np.isfinite(field.values).any():
        ax.text(.5, .5, "No finite values", ha="center", transform=ax.transAxes)
    return image


@lru_cache(maxsize=1)
def coastline_segments():
    """Load the bundled coastline in longitude conventions used by the maps."""
    coordinates = json.loads(COASTLINE_FILE.read_text(encoding="utf-8"))["coordinates"]
    lines = [np.asarray(line) for line in coordinates]
    # Repeat the original 180°W–180°E lines to cover the 0–360° CMIP grids.
    return [line + (offset, 0) for offset in (-360, 0, 360) for line in lines]


def add_coastlines(ax):
    lines = LineCollection(coastline_segments(), colors=INK, linewidths=.55, zorder=3)
    ax.add_collection(lines, autolim=False)


def dates(ax, time, axis="x"):
    # Integer positions preserve non-Gregorian dates without a Matplotlib date converter.
    ticks = np.unique(np.linspace(0, len(time) - 1, min(5, len(time)), dtype=int))
    labels = [str(time[i])[:10] for i in ticks]
    getattr(ax, f"set_{axis}ticks")(ticks, labels, fontsize=8)


def spectrum(ds, page):
    view = ds.sel(wavenumber=slice(-20, 20)).isel(frequency=slice(1, None))
    variable = ds.attrs.get("signal", ds.attrs.get("variable", ""))
    signal = LABELS.get(variable, variable)
    units = ds.symmetric.attrs.get("units", "")
    for suffix, caption, scale, cmap in (
        ("", "Power", None, "viridis"), ("_ratio", "Power / background", (.6, 1.4), "RdBu_r"),
        ("_coherence", "Coherence", (0, 1), "viridis"),
        ("_phase", "Phase (rad)", (-np.pi, np.pi), "twilight")):
        if "symmetric" + suffix not in view:
            continue
        names = ["symmetric", "antisymmetric"]
        fields = [view[k + suffix] for k in names]
        extend = "both" if suffix == "_ratio" else "neither"
        ticks = None
        if not suffix:
            names.append("background")
            fields.append(view.background)
            fields = [np.log10(f.where(f > 0)) for f in fields]
            if variable == "pr":
                scale, cmap, extend = (-12, -10), "Reds", "both"
            else:
                finite = np.concatenate([f.values[np.isfinite(f.values)] for f in fields])
                scale = limits(np.percentile(finite, (2, 100))) if finite.size else (0, 1)
                extend = "min"
            caption = f"log₁₀ power  [{units}]"
        elif suffix == "_ratio" and variable == "pr":
            scale = (1, 1.5)
            cmap = matplotlib.colormaps["Purples"].with_extremes(under="white")
            extend = "max"
            ticks = (1, 1.1, 1.2, 1.3, 1.4, 1.5)
        title = f"{signal}  ·  Wavenumber–frequency spectrum"
        if suffix == "_ratio":
            title = f"{signal}  ·  Power relative to the background"
        if suffix in ("_coherence", "_phase"):
            title = f"{signal} and 850 hPa zonal wind  ·  {caption}"
        with page(title, len(fields), cols=len(fields), suffix=suffix) as (fig, axes):
            for ax, f, name in zip(axes, fields, names):
                image = mesh(ax, f, "wavenumber", "frequency", bounds=scale, cmap=cmap)
                ax.set(title=name.capitalize(), xlabel="Zonal wavenumber (eastward +)",
                       ylabel="Frequency (cycles/day)")
                ax.axvline(0, lw=.7, color=INK, alpha=.65)
                for period in (30, 6, 3):
                    ax.axhline(1/period, lw=.6, ls="--", color=INK, alpha=.5)
                    ax.text(.02, 1/period, f"{period} d", transform=ax.get_yaxis_transform(),
                            va="center", fontsize=8, backgroundcolor="white")
            fig.colorbar(image, ax=axes, label=caption, extend=extend, pad=.02, ticks=ticks)


def masks(ds, page):
    with page("Wave bands by equatorial symmetry", 2) as (_, axes):
        for ax, parity in zip(axes, ("symmetric", "antisymmetric")):
            handles = []
            for mode, color in MASK_COLORS.items():
                if mode not in ds or ds[mode].attrs.get("parity") != parity:
                    continue
                band = ds[mode].sel(wavenumber=slice(-20, 20))
                if band.any():
                    mesh(ax, band.where(band), "wavenumber", "frequency",
                         cmap=ListedColormap([color]), bounds=(0, 1))
                    handles.append(Patch(color=color, label=mode))
            ax.set(title=parity.capitalize(), xlabel="Zonal wavenumber (eastward +)",
                   ylabel="Frequency (cycles/day)")
            ax.axvline(0, lw=.7, color=INK)
            if handles:
                loc = "upper right" if parity == "symmetric" else "lower left"
                ax.legend(handles=handles, fontsize=8, ncol=2, loc=loc, framealpha=.92)


def seasonal(ds, page, signal, mode):
    seasons = [s for s in ("DJF", "MAM", "JJA", "SON") if s in ds.season.values]
    factor, unit = (M0.DAY, "mm/day") if signal == "pr" else (1, "W/m²")
    variance = ds.variance * factor**2
    fixed = signal == "pr" and mode in RAINFALL_WAVE_COLORS
    cmap = "Blues" if fixed else "viridis"
    bounds = (0, 20) if fixed else (0, limits(variance.values)[1])
    width = (16 if len(seasons) > 1 else 12.8) if fixed else None
    title = f"{LABELS.get(signal, signal)}  ·  {mode} seasonal variance"
    with page(title, len(seasons), width=width) as (fig, axes):
        for ax, season in zip(axes, seasons):
            image = mesh(ax, variance.sel(season=season), "lon", "lat", cmap=cmap, bounds=bounds)
            if fixed:
                add_coastlines(ax)
            peak = float(ds.peak_latitude.sel(season=season))
            lat = f"{abs(peak):.1f}°{'N' if peak >= 0 else 'S'}"
            ax.set_title(f"{season}   ·   zonal peak {lat}" if np.isfinite(peak) else season)
        fig.colorbar(image, ax=axes, label=f"Variance ({unit})²", pad=.02,
                     extend="max" if fixed else "neither")


def filtered(field, page, mode, samples):
    # Slice before averaging to keep memory bounded on full-resolution, multi-decade runs.
    tail = field.isel(time=slice(-180 * samples, None))
    factor, unit = SCALES.get(field.attrs.get("units"), (1, field.attrs.get("units", "")))
    section = M0.area_mean(tail, lat=(-10, 10), dims="lat") * factor
    time = tail.time.values
    section = section.assign_coords(time=np.arange(len(time)))
    label = LABELS.get(field.name, field.name)
    cmap = RAINFALL_WAVE_COLORS.get(mode) if field.name == "pr" else None
    bounds = RAINFALL_ANOMALY_BOUNDS if cmap else limits(section, True)
    with page(f"{label}  ·  {mode} filter, 10°S–10°N, end of record") as (fig, axes):
        ax = axes[0]
        image = mesh(ax, section, "lon", "time", cmap=cmap or "RdBu", bounds=bounds)
        dates(ax, time, "y")
        fig.colorbar(image, ax=ax, label=unit, extend="both" if cmap else "neither",
                     ticks=RAINFALL_ANOMALY_TICKS if cmap else None)


def regression(field, page, band):
    """Plot a longitude–lag response or three longitude–pressure slices."""
    factor, unit = SCALES.get(field.attrs.get("units"), (1, field.attrs.get("units", "")))
    field = field * factor
    label = "November–April local index" if band == "winter" else "Kelvin index"
    title = f"{LABELS.get(field.name, field.name)} response to the {label}  ·  10°S–10°N"
    if "plev" in field.dims:
        span = 10 if band == "winter" else 3
        lags = np.unique(field.sel(lag=[-span, 0, span], method="nearest").lag)
        sections = field.sel(lag=lags)
        scale = limits(sections, True)
        with page(title, len(lags), cols=1, size=(10, 2.45 * len(lags) + 1), sharex=True) as (fig, axes):
            for ax, lag in zip(axes, lags):
                image = mesh(ax, sections.sel(lag=lag), "lon", "plev", cmap="RdBu", bounds=scale)
                ax.set_title(f"Lag {lag:+g} days", loc="left")
                if ax != axes[-1]:
                    ax.set_xlabel("")
            fig.colorbar(image, ax=axes, label=f"{unit} per index SD", pad=.02)
    else:
        mode = "MJO" if band == "winter" else band
        cmap = RAINFALL_WAVE_COLORS.get(mode) if field.name == "pr" else None
        bounds = RAINFALL_ANOMALY_BOUNDS if cmap else limits(field, True)
        with page(title) as (fig, axes):
            ax = axes[0]
            image = mesh(ax, field, "lon", "lag", cmap=cmap or "RdBu", bounds=bounds)
            ax.axvline(90, lw=.9, ls="--", color=INK)
            ax.axhline(0, lw=.9, ls="--", color=INK)
            fig.colorbar(image, ax=ax, label=f"{unit} per index SD",
                         extend="both" if cmap else "neither",
                         ticks=RAINFALL_ANOMALY_TICKS if cmap else None)


def ridge(ds, page):
    speed = float(ds.speed)
    label = f"{speed:.2f} m/s" if np.isfinite(speed) else "speed unavailable"
    with page(f"November–April propagation  ·  {label}") as (_, axes):
        ax = axes[0]
        selected = ds.peak_lon.where(ds.in_ridge)
        ax.scatter(ds.lag, ds.peak_lon, color="#8395a7", label="Positive peak")
        ax.plot(ds.lag, selected, "o-", color=TEAL, label="Segment used for speed")
        ax.set(xlabel="Lag (days)", ylabel="Peak longitude (°E)", ylim=(82, 153))
        ax.grid(axis="y", color="white")
        ax.legend(loc="best")


def series(ax, field, unit):
    ax.axhline(0, lw=.8, color="#99aaba")
    ax.plot(field.values, lw=.8, color=TEAL)
    ax.set_ylabel(unit)
    ax.margins(x=.01)
    dates(ax, field.time.values)


def index_plot(field, page, label, samples):
    factor, unit = SCALES.get(field.attrs.get("units"), (1, field.attrs.get("units", "")))
    with page(f"{label} index  ·  85–95°E, 5°S–5°N", 2, cols=1, size=(11, 6)) as (_, axes):
        series(axes[0], field * factor, unit)
        axes[0].set_title("Full filtered record", loc="left")
        series(axes[1], field.isel(time=slice(-180 * samples, None)) * factor, unit)
        axes[1].set_title("End of record  ·  up to 180 days", loc="left")


def field_pages(ds, page, name):
    """Maps for M0, M3 and M4. Show profiles as equatorial pressure sections."""
    title = {"M0_climatology": "Mean climate", "M1_pr_persistence": "Rainfall persistence",
             "M3_moisture": "Column moisture", "M3_convective_fraction": "Convective fraction",
             "M4_moisture_budget": "Moisture budget", "M4_mse_budget": "Moist static energy budget",
             "M4_sumatra": "South of Sumatra  ·  850–700 hPa", "M4_fluxes": "Atmospheric fluxes",
             "M4_regime_columns": "Tropospheric columns"}[name]
    if name == "M4_mse_budget":
        title += "  ·  " + ds.attrs.get("column", "")
    names = list(ds.data_vars)
    for first in range(0, len(names), 6):
        group = names[first:first+6]
        suffix = f"_{first // 6 + 1}" if len(names) > 6 else ""
        layout = {}
        if name == "M0_climatology" and "pr" in group:
            layout["width"] = 18 if len(group) > 1 else 14.4
            if len(group) == 2:
                layout["gridspec_kw"] = {"width_ratios": [1.6 if key == "pr" else 1 for key in group]}
        with page(title, len(group), suffix=suffix, **layout) as (fig, axes):
            for ax, key in zip(axes, group):
                f = ds[key]
                units = f.attrs.get("units", "")
                factor, unit = SCALES.get(units, (1, units))
                label = LABELS.get(key, key.replace("_", " "))
                if name == "M1_pr_persistence":
                    # This is a correlation even if xarray retained precipitation units.
                    factor, unit, label = 1, "Correlation", "One-sample autocorrelation"
                if f.dims == ("time",):
                    series(ax, f * factor, unit)
                    ax.set_title(label)
                    continue
                if "time" in f.dims:
                    f = f.chunk({"time": 32})
                    if key.endswith(("_eddy", "_mean_gradient", "_mean_wind")):
                        f = f.std("time")
                        label += "  ·  temporal SD"
                    else:
                        f = f.mean("time")
                        label += "  ·  time mean"
                y = "lat"
                if "plev" in f.dims:
                    f = M0.area_mean(f, lat=(-10, 10), dims="lat")
                    y = "plev"
                    label += "  ·  10°S–10°N"
                f = (f * factor).compute()
                style = FIELD_STYLES.get((name, key))
                if style is None:
                    low, high = limits(f.values)
                    bounds = limits(f, True) if low < 0 < high else (low, high)
                    cmap, extend, ticks = ("RdBu" if bounds[0] < 0 else "viridis"), "neither", None
                else:
                    cmap, bounds, extend, ticks = style
                image = mesh(ax, f, "lon", y, cmap=cmap, bounds=bounds)
                if key == "pr" and y == "lat" and name in ("M0_climatology", "M1_pr_persistence"):
                    add_coastlines(ax)
                ax.set_title(label)
                fig.colorbar(image, ax=ax, label=unit, pad=.02, extend=extend, ticks=ticks)


def process_plot(ds, page, name):
    if name == "M3_greenhouse":
        with page(f"Greenhouse enhancement  ·  weak-rain factor {float(ds.weak_gef):.3g}") as (_, axes):
            axes[0].plot(ds.rain_mm_day, ds.gef, "o-", color=TEAL)
            axes[0].set(xlabel="Rainfall anomaly (mm/day)", ylabel="Greenhouse enhancement factor")
    elif name == "M3_rh_percentiles":
        rh = ds.rh.swap_dims({"bin": "percentile"}) * 100
        with page(f"Ocean humidity  ·  wet–dry difference {100 * float(ds.delta_rhcp):.2f} pp") as (fig, axes):
            image = mesh(axes[0], rh, "percentile", "plev")
            axes[0].set_xlabel("Rainfall percentile")
            fig.colorbar(image, ax=axes[0], label="Relative humidity (%)")
    elif name == "M3_ngms":
        with page(f"Dry stability  ·  normalized gross moist stability {float(ds.ngms):.3g}") as (_, axes):
            axes[0].plot(ds.dry_stability, ds.plev / 100, "o-", color=TEAL)
            axes[0].set(xlabel="Dry stability (J/kg/Pa)", ylabel="Pressure (hPa)")
            axes[0].invert_yaxis()
    else:
        field_pages(ds, page, name)


def plot_run(folder, output):
    """Render only products in the run manifest, ignoring stale files from older runs."""
    settings = json.loads((folder / "settings.json").read_text())["settings"]
    run = settings["run"]
    note = "   ·   ".join([run["model"], run["experiment"], run["member"],
                           f"{settings['start']} – {settings['end']}"])
    samples = settings["samples_per_day"]
    written = []
    for name in settings["products"]:
        if name.startswith("prepared_"):
            continue
        path = folder / f"{name}.nc"
        if not path.is_file():
            print(f"Skipping missing product {path}", file=sys.stderr)
            continue

        def page(title, count=1, suffix="", **kwargs):
            dest = output / (name + suffix + ".png")
            written.append(dest)
            return figure(dest, title, note, count, **kwargs)

        # Lag values in days must stay numeric, even on older xarray versions.
        with xr.open_dataset(path, engine="h5netcdf", decode_timedelta=False) as ds:
            field = next(iter(ds.data_vars.values()))
            if name.endswith("_spectra"):
                spectrum(ds, page)
            elif name == "M1_masks":
                masks(ds, page)
            elif name.endswith("_seasonal"):
                signal, mode, _ = name[3:].rsplit("_", 2)
                seasonal(ds, page, signal, mode)
            elif name.endswith("_filtered"):
                filtered(field, page, name.split("_")[-2], samples)
            elif name.endswith("_index"):
                index_plot(field, page, "Kelvin" if "_Kelvin_" in name else "20–100 day local", samples)
            elif name.endswith("_ridge"):
                ridge(ds, page)
            elif name.startswith("M2_"):
                regression(field, page, name.split("_")[-2])
            else:
                process_plot(ds, page, name)
    print(f"{folder.name}: {len(written)} figures")
    return written


def metric_label(key):
    """Use human-scale rainfall units, retaining the original CSV values."""
    if key == "pr_ridge_speed":
        return "Winter ridge", "m/s", 1
    for suffix, label, unit in [
        ("east_west", "E/W power", "ratio"), ("speed", "speed", "m/s"),
        ("period_days", "period", "days"), ("prominence", "prominence", "ratio"),
        ("wavenumber_peak", "peak", "wavenumber"), ("std", "SD", ""), ("variance", "variance", "")
    ]:
        if key.endswith("_" + suffix):
            prefix = key[:-len(suffix)-1]
            factor = 1
            if suffix in ("std", "variance"):
                unit = "mm/day" if key.startswith("pr_") else "W/m²" if key.startswith("rlut_") else "m/s"
                factor = M0.DAY if key.startswith("pr_") else 1
                if suffix == "variance":
                    factor, unit = factor**2, f"({unit})²"
            return prefix.removeprefix("pr_").replace("_", " ") + " " + label, unit, factor
    return key.replace("_", " "), "", 1


def comparison(means, experiment, period, output, metrics=None):
    """One row per model. A missing value must never become a zero."""
    means = means.replace([np.inf, -np.inf], np.nan).sort_index()
    common = [k for k in means if means[k].count() >= 2]
    keys = metrics or [k for k in DEFAULT_METRICS if k in common] or common[:6]
    if not keys or not any(k in common for k in keys):
        print(f"Skipping {experiment}: need at least two models sharing a metric.", file=sys.stderr)
        return None
    if Path(experiment).name != experiment:
        raise ValueError(f"Invalid experiment name: {experiment}")
    suffix = "_custom" if metrics else ""
    path = output / f"{experiment}_comparison{suffix}.png"
    title = f"Inter-model comparison   ·   {experiment}   ·   {period}"
    note = "One point per model after averaging members   ·   Dashed line = equal-model mean   ·   Blank = unavailable"
    y = np.arange(len(means))
    size = (max(10, 2.45 * len(keys) + 1.6), max(3.8, len(y) * .39 + 2.35))
    with figure(path, title, note, len(keys), len(keys), size=size, sharey=True) as (_, axes):
        for ax, key in zip(axes, keys):
            label, unit, factor = metric_label(key)
            values = means[key].to_numpy(dtype=float) * factor
            valid = np.isfinite(values)
            ax.set_title(label + (f"\n({unit})" if unit else ""), fontsize=10)
            ax.set_yticks(y, means.index)
            ax.set_ylim(len(y)-.45, -.55)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.grid(axis="y", color="white", lw=1.3)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(axis="x", labelsize=8)
            if valid.any():
                avg = values[valid].mean()
                ax.axvline(avg, color=ORANGE, ls="--", lw=1.25)
                ax.scatter(values[valid], y[valid], s=48, color=TEAL, edgecolor="white", zorder=3)
                for row in y[valid]:
                    x = values[row]
                    right = x <= avg
                    ax.annotate(f"{x:.3g}", (x, row), xytext=(7 if right else -7, 0),
                                textcoords="offset points", va="center", fontsize=8,
                                ha="left" if right else "right",
                                bbox={"fc": "white", "ec": "none", "alpha": .85, "pad": 1})
                ax.margins(x=.18)
                ax.set_xlabel(f"Mean {avg:.3g}   ·   n = {valid.sum()}", fontsize=9)
    print(f"Comparison: {path}")
    return path


def comparison_data(paths, summary):
    """Use exported model means or apply the same validation and averaging as M5."""
    if summary:
        means = pd.read_csv(paths[0] / "model_means.csv", dtype={"model": str, "experiment": str})
        runs = pd.read_csv(paths[0] / "runs.csv", dtype=str)
    else:
        table, runs = collect_runs(paths)
        columns = [k for k in table if k not in M5.KEYS]
        means = pd.concat([M5.model_means(group, columns).reset_index().assign(experiment=exp)
                           for exp, group in table.groupby("experiment")])
    return means, runs


def plot(paths, output=None, *, runs_only=False, comparison_only=False, metrics=None, dpi=160):
    """Accept complete batches, individual run folders, or an exported M5 directory."""
    output = output or paths[0] / "figures"
    summary = len(paths) == 1 and (paths[0] / "model_means.csv").is_file()
    if runs_only and (summary or comparison_only or metrics):
        raise ValueError("Use --runs-only with batch or run directories and no comparison options.")
    if not runs_only:
        means, runs = comparison_data(paths, summary)
    if metrics:
        unknown = set(metrics) - (set(means) - {"experiment", "model"})
        if unknown:
            raise ValueError(f"Unknown comparison metrics: {sorted(unknown)}")
        if len(metrics) > 6 or len(set(metrics)) != len(metrics):
            raise ValueError("Choose up to six distinct metrics.")
    written = []
    with plt.rc_context({**STYLE, "savefig.dpi": dpi}):
        if not runs_only:
            for exp, group in means.groupby("experiment"):
                matching = runs.loc[runs.experiment == exp]
                if matching.empty:
                    raise ValueError(f"No run metadata for {exp}.")
                info = matching.iloc[0]
                period = f"{info.start} – {info.end}"
                frame = group.drop(columns="experiment").set_index("model")
                if not frame.index.is_unique:
                    raise ValueError(f"Multiple model means for the same model in {exp}.")
                result = comparison(frame, exp, period, output / "M5", metrics)
                if result:
                    written.append(result)
        if not comparison_only and not summary:
            folders = run_folders(paths) if runs_only else map(Path, runs.directory)
            for folder in folders:
                written.extend(plot_run(folder, output / folder.name))
    if not written:
        raise ValueError("No figures available for this selection.")
    print(f"Saved {len(written)} PNG files under {output}")
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="batches, run folders, or one M5 directory")
    parser.add_argument("--output-dir", type=Path, help="default: figures/ under the first input")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--runs-only", action="store_true", help="skip inter-model comparisons")
    modes.add_argument("--comparison-only", action="store_true", help="read CSV and JSON only")
    parser.add_argument("--metrics", nargs="+", help="one to six metrics.csv columns for the comparison")
    parser.add_argument("--dpi", type=int, default=160, help="PNG resolution (default 160)")
    args = parser.parse_args(argv)
    if args.dpi < 1 or (args.runs_only and args.metrics):
        parser.error("Use a positive DPI and supply --metrics only when comparing models.")
    try:
        plot(args.paths, args.output_dir, runs_only=args.runs_only,
             comparison_only=args.comparison_only, metrics=args.metrics, dpi=args.dpi)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot plot diagnostics: {error}\n")


if __name__ == "__main__":
    main()
