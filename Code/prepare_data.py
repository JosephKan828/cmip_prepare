"""Load explicitly selected CMIP NetCDF files for Code/run_diagnostics.py.

Use open_run as a context manager so the lazy arrays retain their file handles
until the diagnostics have been written. No archive search or gap filling.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

from src import M0

FLUXES = ("rlus", "rlds", "rlut", "rsdt", "rsut", "rsds", "rsus", "hfls", "hfss")
PROFILES = ("ua", "va", "wap", "ta", "zg", "hus", "hur")
FIXED = ("areacella", "sftlf")
VARIABLES = ("pr", "prc", "ps", "prw", *PROFILES, *FLUXES, *FIXED)
ALIASES = {"latitude": "lat", "longitude": "lon", "level": "plev",
           "pressure_level": "plev", "precipitation_flux": "pr"}

# Unit spellings are normalized by _convert. Each rule gives the multiplier
# from an input unit to the target unit. Celsius additionally needs an offset.
_UNITS = {
    "pr": ("kg m-2 s-1", {"kgm-2s-1": 1, "kg/m2/s": 1, "mm/s": 1,
                          "mm/day": 1 / M0.DAY, "mmday-1": 1 / M0.DAY, "mmd-1": 1 / M0.DAY}),
    "ps": ("Pa", {"pa": 1, "hpa": 100, "mbar": 100, "mb": 100}),
    "ta": ("K", {"k": 1, "kelvin": 1, "degc": 1, "celsius": 1, "degrees_celsius": 1}),
    "ua": ("m s-1", {"ms-1": 1, "m/s": 1}),
    "wap": ("Pa s-1", {"pas-1": 1, "pa/s": 1, "hpa/s": 100, "hpas-1": 100}),
    "hus": ("kg kg-1", {"1": 1, "kgkg-1": 1, "kg/kg": 1, "g/kg": .001, "gkg-1": .001}),
    "hur": ("1", {"1": 1, "%": .01, "percent": .01}),
    "zg": ("m", {"m": 1, "gpm": 1, "m2s-2": 1 / M0.G, "m2/s2": 1 / M0.G}),
    "prw": ("kg m-2", {"kgm-2": 1, "kg/m2": 1, "mm": 1}),
    "areacella": ("m2", {"m2": 1, "km2": 1e6}),
    "rlut": ("W m-2", {"wm-2": 1, "w/m2": 1}),
}
for _name in FLUXES:
    _UNITS[_name] = _UNITS["rlut"]
for _name, _like in {"prc": "pr", "plev": "ps", "va": "ua", "sftlf": "hur"}.items():
    _UNITS[_name] = _UNITS[_like]


def _convert(field, name):
    """Convert recognized units explicitly. Reject ambiguous or missing metadata."""
    unit = field.attrs.get("units", "")
    key = unit.lower().replace(" ", "").replace("**", "").replace("^", "")
    target, scales = _UNITS[name]
    if key not in scales:
        raise ValueError(f"{name}: unrecognized units {unit!r}. Supply units convertible to {target}.")
    # Promote packed short integers before scaling (1000 hPa exceeds int16 in Pa).
    factor = float(scales[key])
    result = field if factor == 1 else field * factor
    if name == "ta" and key not in ("k", "kelvin"):
        result = result + 273.15
    return result.assign_attrs(units=target)


def _prepare(field, name, years):
    """Select the tropical domain and standardize one variable before merging."""
    dims = ["lat", "lon"]
    if name in PROFILES:
        dims.insert(0, "plev")
    if name not in FIXED:
        dims.insert(0, "time")
    if set(field.dims) != set(dims) or any(d not in field.indexes for d in dims):
        raise ValueError(f"{name}: expected coordinates {dims}, got {field.dims}.")
    field = field.transpose(*dims).reset_coords(drop=True)
    if "time" in dims:
        if not hasattr(field.time, "dt"):
            raise ValueError(f"{name}: decode the CF time coordinate first.")
        start, end = years
        field = field.sel(time=slice(str(start) if start else None, str(end) if end else None))
    field = M0.region(field, lat=(-25, 25))
    field = field.assign_coords(lon=(field.lon % 360).assign_attrs(units="degrees_east"))
    if "plev" in dims:
        field = field.assign_coords(plev=_convert(field.plev, "plev"))
    for dim in set(dims) - {"time"}:
        if not field.indexes[dim].is_unique:
            raise ValueError(f"{name}: duplicate {dim} coordinates. Remove any cyclic endpoint.")
        if not field.indexes[dim].is_monotonic_increasing:
            field = field.sortby(dim)
    return _convert(field, name)


@contextmanager
def open_run(files, *, combined="", years=(None, None)):
    """Yield one aligned tropical Dataset from a merged file or per-variable files.

    Each nonblank path may also be a list of time slices. Explicit variable
    entries take precedence over the merged input. Shared time, pressure and
    horizontal coordinates must match exactly after conversion and selection.
    """
    selected = {k: v for k, v in files.items() if v}
    if not combined and not selected:
        raise ValueError("Fill in INPUT_FILE or a filename in INPUT_FILES in Code/run_diagnostics.py.")
    if set(selected) - set(VARIABLES):
        raise ValueError(f"Unknown inputs: {set(selected) - set(VARIABLES)}")
    fields = {}
    metadata = {}
    with ExitStack() as stack:
        for requested, paths in [(None, combined), *selected.items()]:
            if not paths:
                continue
            if isinstance(paths, (str, Path)):
                paths = [paths]
            for path in paths:
                if not path:
                    raise ValueError("Remove blank entries inside a list of input files.")
                path = Path(path).expanduser()
                # Use the same HDF5 backend as the writer for NetCDF4. Let
                # xarray choose an available reader for older NetCDF formats.
                engine = "h5netcdf" if h5py.is_hdf5(path) else None
                source = stack.enter_context(xr.open_dataset(path, engine=engine, chunks="auto"))
                aliases = {old: new for old, new in ALIASES.items()
                           if old in source.variables and new not in source.variables}
                source = source.rename(aliases)
                names = [requested] if requested else [v for v in VARIABLES
                                                       if v in source and v not in selected]
                for name in names:
                    if name not in source.data_vars:
                        raise ValueError(f"Missing {name} in {path}. Found {list(source.data_vars)}.")
                    field = _prepare(source[name], name, years)
                    if not field.sizes.get("time", 1):
                        continue
                    fields.setdefault(name, []).append(field)
                    if name in FIXED:
                        continue
                    for attr in ("source_id", "experiment_id", "variant_label", "grid_label"):
                        value = source.attrs.get(attr)
                        if value and metadata.setdefault(attr, value) != value:
                            raise ValueError(f"Mixed {attr} across input files, including {path}.")

        variables = []
        for name, pieces in fields.items():
            if name in FIXED:
                if any(not pieces[0].equals(part) for part in pieces[1:]):
                    raise ValueError(f"Inconsistent static field {name}.")
                variables.append(pieces[0])
                continue
            pieces.sort(key=lambda part: part.time.values[0])
            field = xr.concat(pieces, dim="time", join="exact") if len(pieces) > 1 else pieces[0]
            M0.samples_per_day(field)
            variables.append(field)

        missing = set(selected) - set(fields)
        if missing or not (set(fields) - set(FIXED)):
            raise ValueError(f"No time-dependent samples for {sorted(missing) or 'this run'} in {years}.")
        ds = xr.merge(variables, join="exact", combine_attrs="override")
        ds.attrs = metadata
        for coord in ds.coords.values():
            coord.attrs.pop("bounds", None)
        # Keep complete spatial axes for pressure and horizontal derivatives.
        # Avoid a final time chunk of one, which cannot support a derivative.
        n = ds.sizes["time"]
        chunks = (32,) * (n // 32) + ((n % 32,) if n % 32 else ())
        if chunks[-1] == 1:
            chunks = chunks[:-2] + (33,)
        ds = ds.chunk({d: chunks if d == "time" else -1 for d in ds.dims})
        for name in FIXED:
            if name in ds:
                ds[name].load()
        yield ds


def anomalies(field):
    """Remove a mean and three annual harmonics using each calendar year's length.

    Supply continuous samples. No trend removal or interpolation is applied.
    A missing sample invalidates that location's fit for the whole record.
    """
    dt = field.time.dt
    fraction = (dt.hour + dt.minute / 60 + dt.second / 3600) / 24
    phase = 2 * np.pi * ((dt.dayofyear - 1 + fraction) / dt.days_in_year).values
    angles = phase[:, None] * np.arange(1, 4)
    design = np.column_stack([np.ones(len(phase)), np.sin(angles), np.cos(angles)])
    basis = xr.DataArray(design, dims=("time", "harmonic"), coords={"time": field.time})
    inverse = xr.DataArray(np.linalg.pinv(design), dims=("harmonic", "time"),
                           coords={"time": field.time})
    coefficients = xr.dot(inverse, field, dim="time")
    cycle = xr.dot(basis, coefficients, dim="harmonic")
    result = (field - cycle).astype(np.result_type(field.dtype, np.float32))
    return result.rename(field.name).assign_attrs(units=field.attrs.get("units", ""),
                                                  seasonal_harmonics_removed=3)
