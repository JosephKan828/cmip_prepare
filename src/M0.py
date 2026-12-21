"""M0 — input inventory, climatology and common diagnostic utilities.

Required preprocessing (also applies to M1–M5)
----------------------------------------------
Open one model/experiment/member or observational reference at a time. Use
xarray with CMIP variable names and 1-D coordinates time (decoded datetime64
or CFTime), lat (degrees north), lon (degrees east), plev (Pa). Match windows
(e.g. 1995–2014), calendars within runs, units, sampling, grids and masks
before comparing. Keep time increasing, gap-free and unpadded. Preserve
the native grid and simultaneous subdaily fields for budgets. For wave work
use e.g. a 2.5 degree global grid without a duplicate meridian, retaining
at least 25 S–25 N. Select wind levels before spectral analysis.

Supply unadjusted fields for means, a separate set of deseasonalized anomalies
for wave diagnostics, and document any detrending. Never splice winters before
filtering or lagging. Use kg m-2 s-1 for rain (multiply by DAY for mm/day
plots), K, kg/kg, m for zg, m/s, Pa/s (negative wap for ascent), W/m2 and
m2 for areacella. Decode missing data to NaN. Pass valid cell areas on
irregular grids. The cosine fallback assumes regular lat/lon cells.
"""
import numpy as np
import pandas as pd
import xarray as xr

DAY = 86400
RADIUS = 6_371_000.0
G = 9.80665
CP = 1004.0
LV = 2.5e6
RD = 287.05
WINTER = (11, 12, 1, 2, 3, 4)

FIELDS = {
    "wave": "pr rlut ua",
    "structure": "va wap ta hus zg ps prc sftlf prw hur",
    "energy": "rsdt rsut rsds rsus rlds rlus hfls hfss",
    "context": "tas tos",
    "fixed": "areacella orog",
}


def availability(ds):
    """Return a field inventory including units and available pressure levels."""
    rows = []
    for group, names in FIELDS.items():
        for name in names.split():
            field = ds.get(name)
            levels = ""
            if field is not None and "plev" in field.dims:
                levels = " ".join(map(str, field.plev.values))
            rows.append(dict(group=group, variable=name, available=field is not None,
                             units=field.attrs.get("units", "") if field is not None else "",
                             levels_pa=levels))
    return pd.DataFrame(rows).set_index("variable")


def samples_per_day(field):
    """Validate regular daily/subdaily sampling on a decoded time axis."""
    time = field.time
    if not hasattr(time, "dt") or time.size < 2:
        raise ValueError("Supply at least two decoded timestamps.")
    intervals = np.diff(time.values).astype("timedelta64[us]").astype(float) / (DAY * 1e6)
    if not (intervals[0] > 0 and np.allclose(intervals, intervals[0], atol=1e-9, rtol=0)):
        raise ValueError("Time must be increasing with no gaps or duplicates.")
    n = round(1 / intervals[0])
    if n < 1 or not np.isclose(n * intervals[0], 1):
        raise ValueError("Use an integer number of samples per day.")
    return n


def region(field, lon=None, lat=None):
    """Select inclusive bounds in degrees, including wrapped longitude boxes."""
    if lon is not None:
        west, east = lon
        if abs(east - west) < 360:
            inside = (field.lon - west) % 360 <= (east - west) % 360
            field = field.isel(lon=inside)
    if lat is not None:
        field = field.isel(lat=(field.lat >= lat[0]) & (field.lat <= lat[1]))
    if any(field.sizes.get(dim, 1) == 0 for dim in ("lat", "lon")):
        raise ValueError("No cells in the requested region.")
    return field


def weights(field, area=None):
    """Return area weights on a selected grid. Missing or zero area excludes a cell."""
    if area is None:
        return np.cos(np.deg2rad(field.lat)).clip(min=0)
    if not set(area.dims) <= {"lat", "lon"}:
        raise ValueError("Use static lat/lon cell areas.")
    subset = area.sel({dim: field[dim] for dim in area.dims})
    return subset.where(np.isfinite(subset) & (subset > 0), 0)


def area_mean(field, lon=None, lat=None, *, area=None, dims=("lat", "lon")):
    """Compute a valid-cell weighted mean. Accept a full or subset area grid."""
    selected = region(field, lon, lat)
    return selected.weighted(weights(selected, area)).mean(dims)


def climatology(ds, variables=("pr", "rlut", "hus", "ua", "va", "prw"), *, by=None):
    """Mean fields from matched regular samples, optionally by month or season."""
    selected = ds[[v for v in variables if v in ds and "time" in ds[v].dims]]
    if not selected.data_vars:
        raise ValueError("No requested time-dependent fields are available.")
    if by is None:
        return selected.mean("time", keep_attrs=True)
    if by not in ("month", "season"):
        raise ValueError("by must be 'month', 'season' or None.")
    return selected.groupby(f"time.{by}").mean("time", keep_attrs=True)


def divide(numerator, denominator, tolerance=0):
    """Divide labelled arrays, masking small or zero denominators."""
    return numerator / denominator.where(abs(denominator) > tolerance)


def with_units(result, **units):
    """Replace inherited input metadata on newly computed diagnostic variables."""
    for name, unit in units.items():
        result[name].attrs = {"units": unit} if unit else {}
    return result


def linear_stats(x, y, dims, weight=None):
    """Pairwise-valid slope of y on x, intercept, correlation and count."""
    x, y = xr.align(x, y, join="exact")
    if weight is not None:
        xr.align(x, y, weight, join="exact")
    valid = np.isfinite(x) & np.isfinite(y)
    w = valid.astype(float) if weight is None else weight.where(valid & (weight > 0), 0)
    x, y = x.where(valid, 0), y.where(valid, 0)
    total = w.sum(dims)
    mx = divide((x * w).sum(dims), total)
    my = divide((y * w).sum(dims), total)
    dx, dy = x - mx, y - my
    xx, yy = (w * dx**2).sum(dims), (w * dy**2).sum(dims)
    xy = (w * dx * dy).sum(dims)
    slope = divide(xy, xx)
    result = xr.Dataset(dict(slope=slope, intercept=my - slope * mx,
                             r=divide(xy, np.sqrt(xx * yy)).clip(-1, 1), n=(w > 0).sum(dims)))
    return with_units(result, slope="", intercept=y.attrs.get("units", ""), r="1", n="1")
