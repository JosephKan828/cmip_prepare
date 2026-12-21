"""M2 — lag regressions, propagation, EOFs and wave structure (§§2.1–2.4).

Required preprocessing
----------------------
Follow M0. Pass continuous, aligned time series after removing filter edges
(e.g. select field.sel(time=index.time)). For a total response use unfiltered
anomalies. For within-mode structure use M1-filtered anomalies. Keep profile
levels (plev in Pa) and both hemispheres for ER/MRG circulation. Use positive
rain or negative OLR for enhanced convection. The following indices differ:

* B4: local_index on 20–100 d time-only rain, then longitude_lag on rain.
* B5: fit_olr_eof on observed 20–96 d time-only OLR, project_olr on identically
  filtered observations/models on the same grid. Use ±30 d lag_regression.
* Kelvin: local_index on Kelvin k–f filtered rain, then ±10 d regressions.
* B1: combined_fields on identically filtered rlut, u850 and u250, followed
  by fit_eof. Match the sign/orientation of both PCs before comparing phases.

M1 provides the filters. Use calendar months on the reference date only
after creating lag pairs. Lags and peak spacing are in days. Pass raw indices
to regressions, which retain the selected index standard deviation in attrs.
"""
import numpy as np
import xarray as xr
from scipy import signal

from . import M0


def local_index(filtered, lon=(85, 95), lat=(-5, 5), *, area=None):
    """Local filtered rain or negative OLR in its original amplitude units."""
    return M0.area_mean(filtered, lon, lat, area=area).transpose("time").rename("index")


def _standardize(index, months=None):
    if index.dims != ("time",):
        raise ValueError("Supply a one-dimensional time index.")
    if months is not None:
        index = index.where(index.time.dt.month.isin(months))
    std = float(index.std("time"))
    if not np.isfinite(std) or std == 0:
        raise ValueError("Index must have nonzero, finite variance.")
    return (index - index.mean("time")) / std, std


def _lag_steps(lags, samples, size):
    lags = np.asarray(list(lags), dtype=float)
    steps = np.rint(lags * samples).astype(int)
    if (not len(steps) or not np.allclose(lags * samples, steps)
            or abs(steps).max() >= size or len(np.unique(steps)) != len(steps)):
        raise ValueError("Use distinct resolvable lags within the record.")
    return lags, steps


def lag_regression(field, index, lags=range(-30, 31), *, months=None, response="total"):
    """Slope of X(t+lag) on a unit-variance index at t, with a pairwise intercept.

    Accept a DataArray or Dataset. Set response='within-mode' to document
    band-filtered fields. Positive lag follows convection. Never wrap endpoints.
    """
    field, index = xr.align(field, index, join="exact")
    samples = M0.samples_per_day(index)
    z, std = _standardize(index, months)
    days, steps = _lag_steps(lags, samples, z.size)
    lag = xr.IndexVariable("lag", days, attrs={"units": "days"})
    predictor = xr.concat([z.shift(time=int(step)) for step in steps], dim=lag)

    def slope(y):
        if "time" not in y.dims:
            raise ValueError("Regress time-dependent fields only.")
        # Matrix products avoid allocating a lag × time × space array.
        ok = np.isfinite(y).astype(float)
        y = y.where(ok > 0, 0)
        x = predictor.fillna(0)
        valid = predictor.notnull().astype(float)
        count = xr.dot(valid, ok, dim="time")
        sx = xr.dot(x, ok, dim="time")
        sy = xr.dot(valid, y, dim="time")
        cov = xr.dot(x, y, dim="time") - M0.divide(sx * sy, count)
        var = xr.dot(x**2, ok, dim="time") - M0.divide(sx**2, count)
        beta = M0.divide(cov, var.where(count >= 2))
        beta.attrs = {"units": y.attrs.get("units", "")}
        return beta

    result = field.map(slope) if isinstance(field, xr.Dataset) else slope(field).rename(field.name)
    return result.assign_attrs(index_std=std, index_units=index.attrs.get("units", ""),
                               response=response, positive_lag="field follows index",
                               reference_months="all" if months is None else str(tuple(months)))


def longitude_lag(field, index, lags=range(-30, 31), *, lat=(-10, 10), area=None, **options):
    """Equatorial longitude–lag Hovmöller or longitude–pressure–lag sections."""
    section = M0.area_mean(field, lat=lat, area=area, dims="lat")
    return lag_regression(section, index, lags, **options)


def mc_score(model, observed):
    """B4 ratio of positive rain responses, 100–150 E and days 0–25 inclusive."""
    model, observed = xr.align(model, observed, join="exact")
    def downstream(x):
        y = M0.region(x, lon=(100, 150)).transpose("lag", "lon")
        if not np.isin(np.arange(26), y.lag).all():
            raise ValueError("MC score requires all integer lags 0 through 25 days.")
        return y.sel(lag=np.arange(26)).clip(min=0)
    a, b = downstream(model), downstream(observed)
    valid = np.isfinite(a) & np.isfinite(b)
    result = M0.divide(a.where(valid).sum(), b.where(valid).sum()).rename("mc_score")
    result.attrs = {"units": "1"}
    return result


def ridge_speed(section, lon=(85, 150), lag=(0, 25), *, max_jump=15, min_amplitude=0):
    """Track positive maxima on consecutive lags and fit the longest continuous run.

    max_jump is degrees per day. Inspect peak_lon, the fitted run, slope and
    correlation together. Stationary or westward ridges are not forced east.
    """
    # Locate maxima before cropping so a departing ridge cannot park on a box edge.
    local = (section >= section.shift(lon=1)) & (section >= section.shift(lon=-1))
    data = M0.region(section.where(local), lon=lon).transpose("lag", "lon").sortby("lag")
    data = data.sel(lag=slice(*lag))
    if data.lag.size < 2:
        raise ValueError("Need at least two lag rows.")
    peaks = data.idxmax("lon").where(data.max("lon") > min_amplitude)
    times, positions = data.lag.values, peaks.values
    broken = (~np.isfinite(np.diff(positions)) |
              (abs(np.diff(positions)) > max_jump * np.diff(times)))
    runs = np.split(np.arange(len(times)), np.flatnonzero(broken) + 1)
    best = max(runs, key=lambda i: np.isfinite(positions[i]).sum())
    use = peaks.notnull() & peaks.lag.isin(times[best])
    fit = M0.linear_stats(peaks.lag, peaks.where(use), "lag")
    speed = np.deg2rad(fit.slope) * M0.RADIUS / M0.DAY
    result = xr.Dataset(dict(speed=speed, peak_lon=peaks, in_ridge=use, r=fit.r, n=fit.n))
    return M0.with_units(result, speed="m s-1", peak_lon="degrees_east")


def lag_relationship(reference, response, offsets):
    """Compare two M2 composites at relative offsets in days, without wrapping.

    Positive offset means the response follows the reference, e.g. W after P
    or Q1 after ascent. Inspect the r and slope curves for hysteresis.
    """
    reference, response = xr.align(reference, response, join="exact")
    step = np.diff(reference.lag.values)
    if not step.size or step[0] <= 0 or not np.allclose(step, step[0]):
        raise ValueError("Use uniformly spaced increasing lag coordinates in days.")
    days, shifts = _lag_steps(offsets, 1 / step[0], reference.lag.size)
    shifted = xr.concat([reference.shift(lag=int(i)) for i in shifts],
                        dim=xr.IndexVariable("offset", days, attrs={"units": "d"}))
    fit = M0.linear_stats(shifted, response, "lag")
    fit["peak_offset"] = fit.r.where(fit.n >= 3).idxmax("offset")
    fit.peak_offset.attrs = {"units": "d"}
    return fit


def event_composite(field, index, lags, *, spacing_days, threshold=1., months=None,
                    draws=500, seed=0):
    """Mean and event-bootstrap 95% interval for distinct positive index peaks."""
    field, index = xr.align(field, index, join="exact")
    samples = M0.samples_per_day(index)
    z, _ = _standardize(index, months)
    days, steps = _lag_steps(lags, samples, z.size)
    # Check both neighbors on the continuous record even at season boundaries.
    active = z.notnull()
    continuous = (index - index.where(active).mean()) / index.where(active).std()
    peaks, _ = signal.find_peaks(continuous.values, height=threshold,
                                 distance=spacing_days * samples)
    peaks = peaks[active.values[peaks]]
    peaks = peaks[(peaks + steps.min() >= 0) & (peaks + steps.max() < z.size)]
    if len(peaks) < 2:
        raise ValueError("Need at least two distinct complete events.")
    offsets = xr.DataArray(peaks[:, None] + steps, dims=("event", "lag"), coords={"lag": days})
    events = field.isel(time=offsets).drop_vars("time")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(peaks), np.full(len(peaks), 1 / len(peaks)), size=draws)
    weights = xr.DataArray(counts, dims=("draw", "event"))
    means = M0.divide(xr.dot(weights, events.fillna(0), dim="event"),
                      xr.dot(weights, events.notnull().astype(float), dim="event"))
    interval = means.quantile([.025, .975], dim="draw")
    return xr.Dataset(dict(composite=events.mean("event"), interval=interval,
                           peak_time=("event", index.time.values[peaks])),
                      attrs=dict(spacing_days=spacing_days, threshold=threshold, draws=draws))


def combined_fields(rlut, u850, u250, *, lat=(-15, 15), area=None):
    """Return B1 equatorial mean fields with a common variable coordinate."""
    fields = xr.align(rlut, u850, u250, join="exact")
    means = [M0.area_mean(x, lat=lat, area=area, dims="lat").reset_coords(drop=True)
             for x in fields]
    return xr.concat(means, dim=xr.IndexVariable("channel", ["rlut", "u850", "u250"]))


def fit_eof(field, n_modes=2, *, area=None):
    """Fit spatial EOFs by SVD, normalizing each combined channel by its RMS.

    The returned center, multiplier and orthonormal vectors define a reusable
    projection. Supply complete finite (time, lat, lon) or (channel, time, lon)
    data. Area weighting uses the square root of relative cell area.
    """
    field = field.transpose("time", ...).reset_coords(drop=True)
    center = field.mean("time")
    anomaly = field - center
    if "channel" in field.dims:
        multiplier = 1 / np.sqrt((anomaly**2).mean(("lon", "time")))
    else:
        weight = M0.weights(field, area)
        multiplier = np.sqrt(weight / weight.mean())
    weighted = (anomaly * multiplier).transpose(*field.dims)
    matrix = weighted.values.reshape(len(field), -1)
    if not np.isfinite(matrix).all() or not 1 <= n_modes <= min(matrix.shape):
        raise ValueError("Check EOF domain, valid values, scales and mode count.")
    _, s, vectors = np.linalg.svd(matrix, full_matrices=False)
    if s[0] == 0:
        raise ValueError("EOF data have no variability.")
    mode = np.arange(1, n_modes + 1)
    basis = xr.DataArray(vectors[:n_modes].reshape((n_modes,) + center.shape),
                         dims=("mode", *center.dims), coords={"mode": mode, **center.coords})
    explained = xr.DataArray((s**2 / (s**2).sum())[:n_modes], dims="mode", coords={"mode": mode})
    return xr.Dataset(dict(basis=basis, center=center, multiplier=multiplier,
                           explained_fraction=explained))


def project_eof(field, fit):
    """Project identically prepared fields onto a saved, fixed EOF basis."""
    if set(field.dims) != {"time", *fit.center.dims}:
        raise ValueError("EOF input dimensions differ from the fitted grid.")
    field, fit = xr.align(field, fit, join="exact")
    weighted = (field - fit.center) * fit.multiplier
    return xr.dot(weighted, fit.basis, dim=list(fit.center.dims)).rename("pc")


def fit_olr_eof(observed, *, area=None):
    """B5 leading observed EOF with negative OLR near 90 E for a positive PC."""
    fit = fit_eof(M0.region(observed, lat=(-15, 15)), 1, area=area)
    pattern = fit.basis.sel(mode=1, drop=True) / fit.multiplier
    anchor = float(M0.area_mean(pattern, (85, 95), (-5, 5), area=area))
    if not np.isfinite(anchor) or anchor == 0:
        raise ValueError("Cannot determine the EOF sign near 90 E.")
    if anchor > 0:
        fit["basis"] = -fit.basis
    return fit


def project_olr(filtered, fit):
    """B5 raw PC for OLR on the observational domain."""
    return project_eof(M0.region(filtered, lat=(-15, 15)), fit).sel(mode=1, drop=True)


def phase_composites(field, pc, *, minimum_radius=1, phases=8):
    """Composite by angle of standardized PC1+i PC2, starting at zero radians."""
    field, pc = xr.align(field, pc, join="exact")
    x, _ = _standardize(pc.sel(mode=1, drop=True))
    y, _ = _standardize(pc.sel(mode=2, drop=True))
    angle = np.arctan2(y, x) % (2 * np.pi)
    phase = (np.floor(angle * phases / (2 * np.pi)) + 1).where(np.hypot(x, y) >= minimum_radius)
    return field.groupby(phase.rename("phase")).mean("time").reindex(phase=np.arange(1, phases + 1))


def pc_coupling(pc, lags=range(-30, 31), *, window_days=192):
    """Lead–lag correlation and Welch coherence of PC1 and PC2."""
    samples = M0.samples_per_day(pc)
    x, y = [pc.sel(mode=i, drop=True) for i in (1, 2)]
    days, steps = _lag_steps(lags, samples, x.size)
    if x.size < 1.5 * window_days * samples:
        raise ValueError("Need two or more overlapping windows for PC coherence.")
    corr = [float(xr.corr(x.shift(time=int(i)), y, dim="time")) for i in steps]
    freq, coh = signal.coherence(x.values, y.values, fs=samples, nperseg=window_days * samples)
    return xr.Dataset(dict(r=("lag", corr), coherence=("frequency", coh)),
                      coords=dict(lag=days, frequency=freq))
