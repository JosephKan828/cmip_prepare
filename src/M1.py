"""M1 — wave spectra, band filters and activity (protocol §§1.1–1.3).

Required preprocessing
----------------------
Follow M0. Supply finite, real, deseasonalized anomalies on continuous daily
or subdaily time and increasing, uniformly spaced global lon. Detrend upstream
if desired. Use all seasons. Spectra require paired latitudes within ±15°
and one variable/level per array. Cross spectra require simultaneous samples,
e.g. -rlut and ua850. Pass meridional=True for va. For geography, filter the
wider domain before selecting months, retaining the original lat structure.
Filters operate in memory. Choose edge_days by testing the record and filter
length (default 100 d each end, set 0 for periodic tests). Supply matched
grids and masks for observed comparisons.

Use spectra(x), wave_masks(spectrum), metrics(spectrum, "MJO") and
wave_filter(x, "Kelvin"). Frequency is cycles/day, positive k eastward.
Matsuno branch equations follow Shamir et al. (2019), §2,
https://doi.org/10.5194/gmd-12-2181-2019 with signed k and positive frequency.
"""
import numpy as np
import xarray as xr
from scipy import fft, ndimage

from . import M0, wk99

# k limits, period limits (days), scalar parity. IG periods extend to Nyquist.
MODES = {
    "MJO": ((1, 6), (20, 100), "symmetric"),
    "Kelvin": ((2, 14), (3, 20), "symmetric"),
    "ER": ((-10, -1), (10, 72), "symmetric"),
    "MRG": ((-10, 0), (3, 8), "antisymmetric"),
    "EIG": ((1, 20), None, "antisymmetric"),
    "WIG1": ((-20, -1), None, "symmetric"),
    "WIG2": ((-20, -1), None, "antisymmetric"),
}
BETA = 2 * 7.292115e-5 / M0.RADIUS
SPECTRAL_DIMS = ("frequency", "wavenumber")


def _grid(x, n, samples):
    lon = x.lon.values.astype(float)
    if len(lon) < 3 or not np.allclose(np.diff(lon), 360 / len(lon), atol=5e-5):
        raise ValueError("Use uniform increasing global longitudes without an endpoint.")
    k = np.rint(fft.fftfreq(len(lon)) * len(lon)).astype(int)
    return fft.rfftfreq(n, d=1 / samples), fft.fftshift(k)


def _transform(data):
    # Positive exponent in time and negative in longitude, both normalized.
    if not np.isfinite(data).all() or not np.isrealobj(data):
        raise ValueError("FFT input must be finite real anomalies.")
    t = fft.rfft(data, axis=0, norm="forward").conj()
    return fft.fftshift(fft.fft(t, axis=-1, norm="forward"), axes=-1)


def _parity_coefficients(field, start, taper, meridional):
    block = field.isel(time=slice(start, start + len(taper))).values
    z = _transform(block * taper[:, None, None])
    mirror = z[:, ::-1] * (-1 if meridional else 1)
    return np.stack([(z + mirror) / 2, (z - mirror) / 2])


def spectra(x, y=None, *, window_days=192, overlap_days=96, taper_days=15,
            lat_limit=15, area=None, meridional=False, y_meridional=False):
    """Return raw bin variance, background and ratios, optionally coherence and phase.

    Average over complete windows and latitude with valid area weights. Summing
    both parities gives the window-averaged taper-weighted mean square for
    anomalies, including DC. Phase in radians is arg(mean(conj(X) * Y)).
    Use multiple windows for coherence. Cross terms are split for NetCDF.
    """
    samples = M0.samples_per_day(x)
    n, step, edge = (window_days * samples, (window_days - overlap_days) * samples,
                     taper_days * samples)
    if not (0 < step <= n <= x.sizes["time"] and 0 <= 2 * edge < n):
        raise ValueError("Check segment length, overlap, taper and available record.")
    if y is not None:
        x, y = xr.align(x, y, join="exact")
    x = M0.region(x, lat=(-lat_limit, lat_limit)).transpose("time", "lat", "lon")
    if y is not None:
        y = y.sel(lat=x.lat).transpose(*x.dims)
    lat = x.lat.values
    if len(lat) < 2 or not np.allclose(lat, -lat[::-1], atol=1e-5) or not x.indexes["lat"].is_unique:
        raise ValueError("Supply paired latitudes about the equator.")
    weights = M0.weights(x, area)
    if "lon" in weights.dims:
        weights = weights.sum("lon")
    if float(weights.sum()) <= 0:
        raise ValueError("No valid cell area.")
    w = (weights / weights.sum()).values[None, None, :, None]
    freq, k = _grid(x, n, samples)
    taper = np.ones(n)
    if edge:
        taper[:edge] = np.sin(np.arange(edge) * np.pi / (2 * edge)) ** 2
        taper[-edge:] = taper[:edge][::-1]
    starts = range(0, x.sizes["time"] - n + 1, step)
    scale = np.ones(len(freq))
    scale[1:(n + 1) // 2] = 2  # one-sided time power except DC and Nyquist
    scale = scale[:, None] / (len(starts) * np.mean(taper**2))
    power = np.zeros((2, len(freq), len(k)))
    if y is not None:
        other = np.zeros_like(power)
        cross = np.zeros_like(power, dtype=complex)
    for start in starts:
        a = _parity_coefficients(x, start, taper, meridional)
        power += (w * abs(a)**2).sum(axis=2) * scale
        if y is not None:
            b = _parity_coefficients(y, start, taper, y_meridional)
            other += (w * abs(b)**2).sum(axis=2) * scale
            cross += (w * a.conj() * b).sum(axis=2) * scale

    bg = wk99.smooth_121(power.mean(axis=0), 0, wk99.FREQUENCY_PASSES)
    for band, passes in enumerate(wk99.K_PASSES):
        rows = np.digitize(freq, wk99.K_BREAKS) == band
        if rows.any():
            bg[rows] = wk99.smooth_121(bg[rows], 1, passes)
    result = xr.Dataset({"background": (SPECTRAL_DIMS, bg)},
                        coords=dict(frequency=freq, wavenumber=k))
    for i, name in enumerate(("symmetric", "antisymmetric")):
        result[name] = (SPECTRAL_DIMS, power[i])
        result[name + "_ratio"] = M0.divide(result[name], result.background)
        if y is not None:
            result[name + "_y"] = (SPECTRAL_DIMS, other[i])
            result[name + "_cospectrum"] = (SPECTRAL_DIMS, cross[i].real)
            result[name + "_quadrature"] = (SPECTRAL_DIMS, cross[i].imag)
            valid = power[i] * other[i]
            coherence = np.divide(abs(cross[i])**2, valid,
                                  out=np.full_like(valid, np.nan), where=valid > 0)
            result[name + "_coherence"] = (SPECTRAL_DIMS, coherence.clip(0, 1))
            phase = np.where(abs(cross[i]) > 0, np.angle(cross[i]), np.nan)
            result[name + "_phase"] = (SPECTRAL_DIMS, phase, {"units": "radian"})
    result.frequency.attrs["units"] = "cycles/day"
    result.wavenumber.attrs["positive"] = "eastward"
    result.attrs.update(window_days=window_days, overlap_days=overlap_days,
                        taper_days=taper_days, segments=len(starts), lat_limit=lat_limit,
                        samples_per_day=samples, variable=x.name or "x",
                        input_units=x.attrs.get("units", ""), taper="cosine ends, RMS corrected",
                        cross_variable=(y.name or "y") if y is not None else "")
    for name in ("symmetric", "antisymmetric"):
        result[name + "_ratio"].attrs["units"] = "1"
        if y is not None:
            result[name + "_coherence"].attrs["units"] = "1"
    if result.attrs["input_units"]:
        for name in ("symmetric", "antisymmetric", "background"):
            result[name].attrs["units"] = f"({result.attrs['input_units']})^2"
    return result


def dispersion(mode, k, depth):
    """Matsuno frequency (cycles/day) on the named branch at depth in m."""
    c = np.sqrt(M0.G * depth)
    kx = np.asarray(k) / M0.RADIUS
    if mode == "Kelvin":
        omega = c * kx
    elif mode in ("MRG", "EIG"):
        omega = c * kx / 2 + np.sqrt((c * kx / 2)**2 + BETA * c)
    else:
        n = {"ER": 1, "WIG1": 1, "WIG2": 2}[mode]
        # Solve omega^3 - A omega - B = 0 for the middle (ER) or largest (IG) root.
        a = (c * kx)**2 + (2 * n + 1) * BETA * c
        b = BETA * c**2 * kx
        angle = np.arccos(np.clip(b / (2 * (a / 3)**1.5), -1, 1)) / 3
        if mode == "ER":
            angle -= 2 * np.pi / 3
        omega = 2 * np.sqrt(a / 3) * np.cos(angle)
    return omega * M0.DAY / (2 * np.pi)


def _period_mask(freq, periods):
    short, long = periods
    if not 0 < short <= long:
        raise ValueError("Pass positive (short, long) periods in days.")
    return (freq >= 1 / long - 1e-12) & (freq <= 1 / short + 1e-12)


def wave_mask(grid, mode, *, depths=(8, 90), mjo_periods=(20, 100)):
    """Boolean pilot mask on a spectra grid, excluding ambiguous Nyquist bins."""
    (lo, hi), periods, parity = MODES[mode]
    f = grid.frequency.values[:, None]
    k = grid.wavenumber.values[None, :]
    # Even grids have an unpaired -N/2 longitude bin.
    mask = (f > 0) & (f < grid.attrs["samples_per_day"] / 2) & (abs(k) < k.size / 2)
    mask &= (k >= lo) & (k <= hi)
    if mode == "MJO":
        mask &= _period_mask(f, mjo_periods)
    else:
        if not 0 < depths[0] < depths[1]:
            raise ValueError("Use two increasing positive equivalent depths.")
        lower, upper = (dispersion(mode, k, d) for d in depths)
        mask &= (f >= np.minimum(lower, upper)) & (f <= np.maximum(lower, upper))
        if periods:
            mask &= _period_mask(f, periods)
    return xr.DataArray(mask, dims=SPECTRAL_DIMS, name=mode, attrs={"parity": parity},
                        coords={dim: grid[dim] for dim in SPECTRAL_DIMS})


def wave_masks(grid, **options):
    """All pilot masks plus number of overlapping bands per spectral bin."""
    masks = xr.Dataset({mode: wave_mask(grid, mode, **options) for mode in MODES})
    masks["multiplicity"] = masks.to_array().sum("variable")
    return masks


def _trim(field, edge_days, samples):
    n = edge_days * samples
    if not 0 <= 2 * n < field.sizes["time"]:
        raise ValueError("Choose edge_days leaving a nonempty interior.")
    return field.isel(time=slice(n, -n or None)).assign_attrs(edge_days=edge_days)


def wave_filter(x, mode, *, edge_days=100, **options):
    """Apply a full-record k–f mask to each original latitude, retaining both parities.

    The real inverse time FFT supplies conjugate (-k,-f) partners implicitly
    after inverse longitude transformation. No seasonal subsetting is done.
    """
    samples = M0.samples_per_day(x)
    n = x.sizes["time"]
    f, k = _grid(x, n, samples)
    grid = xr.Dataset(coords=dict(frequency=f, wavenumber=k), attrs=dict(samples_per_day=samples))
    mask = wave_mask(grid, mode, **options).values
    if not mask.any():
        raise ValueError("No resolvable bins in the requested band.")
    work = x.transpose("time", ..., "lon")
    z = _transform(work.values)
    z *= mask.reshape((len(f),) + (1,) * (z.ndim - 2) + (len(k),))
    temp = fft.ifft(fft.ifftshift(z, axes=-1), axis=-1, norm="forward")
    filtered = fft.irfft(temp.conj(), n=n, axis=0, norm="forward")
    out = work.copy(data=filtered).transpose(*x.dims).assign_attrs(wave=mode)
    return _trim(out, edge_days, samples)


def time_filter(x, periods, *, edge_days=100):
    """Time-only Fourier bandpass for B4 (20–100), B5 (20–96) or B2 (30–90)."""
    samples = M0.samples_per_day(x)
    n = x.sizes["time"]
    keep = _period_mask(fft.rfftfreq(n, d=1 / samples), periods)
    if not keep.any():
        raise ValueError("No resolvable frequencies in band.")
    work = x.transpose("time", ...)
    values = work.values
    if not np.isfinite(values).all():
        raise ValueError("Use complete finite time series for the bandpass.")
    z = fft.rfft(values, axis=0)
    z[~keep] = 0
    out = work.copy(data=fft.irfft(z, n=n, axis=0)).transpose(*x.dims)
    return _trim(out.assign_attrs(period_days=periods), edge_days, samples)


def metrics(spectrum, mode, *, observed=None, ridge=None, **options):
    """Band power, deviation, prominence, peak, speed and mirrored power ratio.

    Use the connected half-maximum peak for ridge speed unless a coherent
    Boolean ridge is supplied. Pass an observed spectrum for the power ratio.
    E/W uses the exact reflection of MJO bins. Speed is signed in m/s.
    """
    mask = wave_mask(spectrum, mode, **options)
    power = spectrum[MODES[mode][2]]
    band = power.where(mask)
    variance = band.sum(min_count=1)
    peak = band.max()
    maximum = np.argmax(band.fillna(-1).values)
    if ridge is None:
        labels, _ = ndimage.label((band >= peak / 2).values, structure=np.ones((3, 3)))
        ridge = mask.copy(data=labels == labels.flat[maximum])
    xr.align(ridge, band, join="exact")
    k, f = power.wavenumber, power.frequency
    selected = band.where(ridge & (k != 0))
    velocity = 2 * np.pi * M0.RADIUS * f / (M0.DAY * k.where(k != 0))
    speed = M0.divide((velocity * selected).sum(), selected.sum())
    i, j = np.unravel_index(maximum, band.shape)
    result = xr.Dataset(dict(variance=variance, std=np.sqrt(variance), speed=speed,
                             prominence=M0.divide(variance, spectrum.background.where(mask).sum()),
                             period_days=xr.where(peak > 0, 1 / float(f[i]) if f[i] else np.nan, np.nan),
                             wavenumber_peak=xr.where(peak > 0, int(k[j]), np.nan)),
                        attrs=dict(mode=mode))
    if mode == "MJO":
        west = power.reindex(wavenumber=-k.values).assign_coords(wavenumber=k)
        result["east_west"] = M0.divide(variance, west.where(mask).sum())
    if observed is not None:
        xr.align(spectrum, observed, join="exact")
        reference = observed[MODES[mode][2]].where(mask).sum()
        result["model_observed"] = M0.divide(variance, reference)
    units = spectrum.attrs.get("input_units", "")
    return M0.with_units(result, variance=power.attrs.get("units", ""), std=units,
                         prominence="1", speed="m s-1", period_days="d", wavenumber_peak="1",
                         **{v: "1" for v in ("model_observed", "east_west") if v in result})


def activity(filtered, *, by=None, area=None):
    """Variance maps and peak latitude of zonal-mean variance by month/season or overall."""
    if by not in (None, "month", "season"):
        raise ValueError("Use by=None, 'month' or 'season'.")
    groups = filtered.groupby(f"time.{by}") if by else filtered
    variance = groups.var("time")
    zonal = M0.area_mean(variance, area=area, dims="lon")
    result = xr.Dataset(dict(variance=variance, peak_latitude=zonal.idxmax("lat")))
    units = filtered.attrs.get("units", "")
    return M0.with_units(result, variance=f"({units})^2" if units else "",
                         peak_latitude="degrees_north")


def map_skill(model, observed, *, area=None):
    """Area-weighted spatial pattern correlation and RMSE on matched valid cells."""
    dims = ("lat", "lon")
    fit = M0.linear_stats(observed, model, dims, M0.weights(model, area))
    rmse = np.sqrt(M0.area_mean((model - observed)**2, area=area))
    return M0.with_units(xr.Dataset(dict(pattern_r=fit.r, rmse=rmse)),
                         pattern_r="1", rmse=model.attrs.get("units", ""))


def persistence(pr):
    """Precipitation autocorrelation at a one-sample lag on continuous anomalies."""
    M0.samples_per_day(pr)
    return xr.corr(pr, pr.shift(time=1), dim="time")
