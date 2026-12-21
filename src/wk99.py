"""Wheeler–Kiladis wavenumber–frequency spectra for in-memory tropical fields.

Use wk99(field) for an xarray.DataArray or compute_spectra(ds, "rlut") for
an xarray.Dataset. Set remove_seasonal=False for deseasonalized anomalies.
Call save_spectra(spectra, "WK99_rlut.nc") to export all three spectral pairs.

Dependencies: NumPy, SciPy and xarray. Numba and Rocket-FFT are optional.

Reference: Wheeler and Kiladis (1999), Journal of the Atmospheric Sciences,
56, 374–399, sections 2 and 3. The defaults reproduce WK99_workflow.ipynb.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from scipy import fft
from scipy.ndimage import convolve1d
from scipy.signal import detrend


# Analysis settings. WK99 describes the overlap as about two months.
WINDOW_DAYS = 96
OVERLAP_DAYS = 60
FREQUENCY_PASSES = 10

# WK99 specifies two increases from 10 to 40 wavenumber passes.
# The two cutoffs and the intermediate pass count follow the notebook.
K_BREAKS = (1 / 20, 1 / 5)  # cycles per day
K_PASSES = (10, 20, 40)

SPECTRAL_FIELDS = {
    "symmetric": "Symmetric power",
    "antisymmetric": "Antisymmetric power",
    "mean_power": "Mean of symmetric and antisymmetric power",
    "background": "Smoothed background power",
    "symmetric_ratio": "Symmetric power divided by the smoothed background",
    "antisymmetric_ratio": "Antisymmetric power divided by the smoothed background",
}


# ---------------------------------------------------------------------------
# Coordinate checks and equatorial band
# ---------------------------------------------------------------------------

def check_grid(field: xr.DataArray) -> tuple[xr.DataArray, int]:
    """Return the sorted 15°S–15°N field and number of samples per day.

    Require paired latitudes, a uniform global longitude grid and continuous
    daily or subdaily timestamps. Both CFTime and datetime64 are supported.
    """
    names = {"latitude": "lat", "longitude": "lon"}
    field = field.rename({old: new for old, new in names.items() if old in field.dims})
    for dim in ("time", "lat", "lon"):
        if dim not in field.indexes:
            raise ValueError(f"Expected a one-dimensional {dim} coordinate.")
    if not hasattr(field.time, "dt"):
        raise ValueError("Supply decoded datetime64 or CFTime timestamps.")
    for dim in set(field.dims) - {"time", "lat", "lon"}:
        if field.sizes[dim] != 1:
            raise ValueError(f"Select one {dim} coordinate before computing the spectra.")
        field = field.isel({dim: 0}, drop=True)

    field = field.transpose("time", "lat", "lon")
    band = np.flatnonzero(np.abs(field.lat.values) <= 15)
    if not band.size:
        raise ValueError("No latitudes between 15°S and 15°N.")
    if np.all(np.diff(band) == 1):
        field = field.isel(lat=slice(band[0], band[-1] + 1))
    else:
        field = field.isel(lat=band)
    for dim in ("lat", "lon", "time"):
        if not field.indexes[dim].is_monotonic_increasing:
            field = field.sortby(dim)

    lat = field.lat.values
    lon = field.lon.values.astype(float)
    paired = np.allclose(lat, -lat[::-1], atol=1e-5)
    if lat.size < 2 or np.any(np.diff(lat) <= 0) or not paired:
        raise ValueError("Expected unique latitude pairs at +φ and −φ.")
    if lon.size < 3 or not np.allclose(np.diff(lon), 360 / lon.size, atol=5e-5):
        raise ValueError("Use uniform global longitudes with no repeated cyclic endpoint.")

    intervals = np.diff(field.time.values).astype("timedelta64[us]")
    days = intervals.astype(float) / 86_400_000_000
    if not days.size or days[0] <= 0 or not np.allclose(days, days[0], atol=1e-8, rtol=0):
        raise ValueError("Check timestamps for duplicates, overlaps or gaps.")
    samples = int(round(1 / days[0]))
    if samples < 1 or not np.isclose(samples * days[0], 1):
        raise ValueError("Use daily data or an integer number of samples per day.")
    return field, samples


def _finite_block(block: np.ndarray, start: int) -> np.ndarray:
    """Validate a time block and preserve single or double precision."""
    if not np.isfinite(block).all():
        last = start + len(block) - 1
        raise ValueError(f"Missing or infinite values in samples {start} through {last}.")
    return np.ascontiguousarray(block, dtype=np.result_type(block.dtype, np.float32))


# ---------------------------------------------------------------------------
# Seasonal adjustment and spectral estimation
# ---------------------------------------------------------------------------

def seasonal_fit(field: xr.DataArray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit an intercept and the first three annual harmonics at each grid point.

    Calendar-year phase includes the time of day. Accumulate the full-record
    least-squares fit in blocks of block_size samples. Return the design matrix
    (time, 7) and coefficients (7, lat × lon) for use in the second pass.
    """
    time = field.time.dt
    fraction = (time.hour + time.minute / 60 + time.second / 3600) / 24
    year_phase = ((time.dayofyear - 1 + fraction) / time.days_in_year).values
    phase = 2 * np.pi * year_phase[:, None] * np.arange(1, 4)
    design = np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))
    inverse = np.linalg.pinv(design)
    coefficients = np.zeros((7, field.sizes["lat"] * field.sizes["lon"]))
    data = field.data
    for start in range(0, len(field), block_size):
        stop = min(start + block_size, len(field))
        block = _finite_block(data[start:stop], start)
        coefficients += inverse[:, start:stop] @ block.reshape(len(block), -1)
    return design, coefficients


def segment_power(component: np.ndarray) -> np.ndarray:
    """Compute latitude-summed power for a tapered (time, lat, lon) component.

    The longitude FFT and positive-exponent time transform assign eastward
    waves to positive wavenumbers. The output uses FFT wavenumber order and
    one-sided temporal frequencies. Only interior frequencies are doubled.
    """
    zonal = fft.fft(component, axis=-1, norm="forward")
    coeff = np.asarray(fft.ifft(zonal, axis=0, overwrite_x=True))
    ntime = component.shape[0]
    magnitude = np.abs(coeff[:ntime // 2 + 1])
    power = np.asarray(magnitude * magnitude).sum(axis=1, dtype=np.float64)
    power[1:(ntime + 1) // 2] *= 2
    return power


def average_power(
    field: xr.DataArray,
    samples: int,
    remove_seasonal: bool,
    *,
    use_rocket_fft: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Average complete windows while reusing the overlapping samples.

    field and samples are the outputs of check_grid. Set remove_seasonal to
    False for data with the annual harmonics already removed. Each time series
    is linearly detrended before applying the Hann window.

    Return zonal wavenumbers, frequencies in cycles/day, linear power with
    shape (2, frequency, wavenumber) and the window count. Component 0 is
    symmetric and 1 is antisymmetric. Power retains the Hann attenuation.
    """
    length = WINDOW_DAYS * samples
    step = (WINDOW_DAYS - OVERLAP_DAYS) * samples
    if not 0 < step <= length or len(field) < length:
        raise ValueError("Check the overlap and supply at least one complete window.")

    power_function = segment_power
    if use_rocket_fft:
        import rocket_fft  # Register SciPy FFT support with Numba.
        from numba import njit
        power_function = njit(segment_power)

    if remove_seasonal:
        if len(field) < int(field.time.dt.days_in_year[0]) * samples:
            raise ValueError("Supply at least one year for the seasonal fit or use deseasonalized data.")
        design, coefficients = seasonal_fit(field, length)

    nlon = field.sizes["lon"]
    count = 1 + (len(field) - length) // step
    total = np.zeros((2, length // 2 + 1, nlon))
    taper = np.hanning(length)[:, None, None]

    data = field.data
    for index in range(count):
        stop = index * step + length
        start = 0 if index == 0 else stop - step
        new = _finite_block(data[start:stop], start)
        if remove_seasonal:
            cycle = (design[start:stop] @ coefficients).reshape(new.shape)
            new = np.subtract(new, cycle, dtype=new.dtype)
            del cycle

        if index == 0:
            window = new.copy()
        else:
            window[:-step] = window[step:]
            window[-step:] = new
        del new

        segment = detrend(window, axis=0, type="linear")
        segment *= taper
        mirror = segment[:, ::-1, :]
        total[0] += power_function(0.5 * (segment + mirror))
        total[1] += power_function(0.5 * (segment - mirror))
        del segment, mirror

    freq = fft.rfftfreq(length, d=1 / samples)
    k = fft.fftshift(np.rint(fft.fftfreq(nlon) * nlon).astype(int))
    power = fft.fftshift(total / count, axes=-1)
    return k, freq, power, count


def smooth_121(values: np.ndarray, axis: int, passes: int) -> np.ndarray:
    """Apply repeated [1, 2, 1] / 4 smoothing with replicated endpoints.

    Use axis 0 for frequency and axis 1 for wavenumber on a power spectrum.
    """
    for _ in range(passes):
        values = convolve1d(values, [0.25, 0.5, 0.25], axis=axis, mode="nearest")
    return values


def wk99(
    field: xr.DataArray,
    *,
    remove_seasonal: bool = True,
    use_rocket_fft: bool = False,
) -> xr.Dataset:
    """Compute Wheeler–Kiladis spectra from one in-memory gridded field.

    Parameters
    ----------
    field : xarray.DataArray
        Real data with time, lat and lon coordinates in any dimension order.
        Latitude and longitude may also be named latitude and longitude.
        Supply daily or subdaily decoded times and uniform global longitudes.
        The calculation uses paired latitudes within 15 degrees of the equator.
    remove_seasonal : bool
        Fit and subtract three annual harmonics using at least one year of
        data. Set False for anomalies that already have this cycle removed.
    use_rocket_fft : bool
        Compile the segment FFT calculation with Numba and Rocket-FFT.

    Returns
    -------
    xarray.Dataset
        Symmetric and antisymmetric power, their mean, the smoothed background
        and two power ratios. Dimensions are frequency (cycles/day) and zonal
        wavenumber (positive eastward). All powers are in linear units.
    """
    if not isinstance(field, xr.DataArray):
        raise TypeError("Pass a DataArray to wk99 or a Dataset and variable to compute_spectra.")
    field, samples = check_grid(field)
    k, freq, power, count = average_power(
        field, samples, remove_seasonal, use_rocket_fft=use_rocket_fft
    )

    # Smooth the mean linear power across the full frequency–wavenumber grid.
    mean_power = power.mean(axis=0)
    background = smooth_121(mean_power, axis=0, passes=FREQUENCY_PASSES)
    bands = np.digitize(freq, K_BREAKS)
    for band, passes in enumerate(K_PASSES):
        rows = bands == band
        if rows.any():
            background[rows] = smooth_121(background[rows], axis=1, passes=passes)
    ratio = np.divide(
        power, background, out=np.full_like(power, np.nan), where=background > 0
    )

    first, last = (str(t)[:10] for t in field.time.values[[0, -1]])

    dims = ("frequency", "wavenumber")
    result = xr.Dataset(
        {
            "symmetric": (dims, power[0]),
            "antisymmetric": (dims, power[1]),
            "mean_power": (dims, mean_power),
            "background": (dims, background),
            "symmetric_ratio": (dims, ratio[0]),
            "antisymmetric_ratio": (dims, ratio[1]),
        },
        coords={"frequency": freq, "wavenumber": k},
        attrs={
            "variable": field.name or "field",
            "source": field.attrs.get("source_id", ""),
            "period": f"{first} – {last}",
            "input_units": field.attrs.get("units", ""),
            "samples_per_day": samples,
            "segments": count,
            "window_days": WINDOW_DAYS,
            "overlap_days": OVERLAP_DAYS,
            "taper": "Hann",
            "seasonal_harmonics_removed": 3 if remove_seasonal else 0,
            "latitude_range_degrees_north": (float(field.lat.min()), float(field.lat.max())),
            "calendar": field.time.dt.calendar,
            "frequency_smoothing_passes": FREQUENCY_PASSES,
            "wavenumber_smoothing_breaks_cpd": K_BREAKS,
            "wavenumber_smoothing_passes": K_PASSES,
            "power_convention": "Linear power per bin, summed over latitude and averaged over windows",
        },
    )
    result.frequency.attrs.update(long_name="Temporal frequency", units="cycles/day")
    result.wavenumber.attrs.update(long_name="Zonal wavenumber", units="1", positive="eastward")
    units = result.attrs["input_units"]
    for name, description in SPECTRAL_FIELDS.items():
        result[name].attrs["long_name"] = description
        if name.endswith("_ratio"):
            result[name].attrs["units"] = "1"
        elif units:
            result[name].attrs["units"] = f"({units})^2"
    return result


def compute_spectra(
    series: xr.Dataset,
    variable: str,
    *,
    remove_seasonal: bool = True,
    use_rocket_fft: bool = False,
) -> xr.Dataset:
    """Apply wk99 to a named variable in an in-memory Dataset.

    The two options have the same meaning as in wk99. Preserve the dataset's
    source and selection metadata when available.
    """
    result = wk99(
        series[variable],
        remove_seasonal=remove_seasonal,
        use_rocket_fft=use_rocket_fft,
    )
    source = series.attrs.get("source_id") or result.attrs["source"]
    selection = series.attrs.get("selection")
    result.attrs["source"] = " · ".join(filter(None, [source, selection]))
    return result


def save_spectra(spectra: xr.Dataset, path: str | Path) -> Path:
    """Save the three WK99 spectral pairs in a single NetCDF file.

    Pass the Dataset returned by wk99 or compute_spectra. Each variable
    has dimensions (frequency, wavenumber). The full grid and original
    precision are retained, including NaNs where a ratio is undefined.

    Parent directories are created as needed. An existing destination is
    replaced only after the new file is complete. Return the output path.
    """
    dims = ("frequency", "wavenumber")
    for dim in dims:
        if dim not in spectra.indexes:
            raise ValueError(f"Missing spectral coordinate: {dim}")
    for name in SPECTRAL_FIELDS:
        if name not in spectra.data_vars or spectra[name].dims != dims:
            raise ValueError(f"Expected {name} with dimensions {dims}.")

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        temporary = Path(folder) / "spectra.nc"
        spectra[list(SPECTRAL_FIELDS)].to_netcdf(temporary)
        temporary.replace(target)
    return target
