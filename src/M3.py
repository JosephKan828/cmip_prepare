"""M3 — moist processes and convection (§§3.1–3.3).

Required preprocessing
----------------------
Use the M0 SI conventions. Supply coincident pressure profiles on monotone
plev in Pa, surface ps in Pa, zg in m, hus in kg/kg, ta in K and wap in Pa/s.
Use dense levels, including at least 100–1000 hPa for the default troposphere.
For column closure pass actual contiguous bounds (plev, bnds) in Pa. For
saturation supply model-consistent qs if available. The fallback uses liquid
water throughout. Use relative humidity as a fraction and a Boolean ocean
mask derived from sftlf on the common grid. Keep actual rain for Fc, RHCP
and CRH fits, anomalies for GEF, M2 lag composites for wave adjustment, and
time-mean regional profiles for NGMS. Select a common ocean sample (B1
60–180 E, ±15 degrees) before regional comparisons. Never substitute missing
prc. For B2 supply continuous 30–90 d time-only filtered waves before winter
selection and a separate unfiltered mean dry static energy profile.
"""
import numpy as np
import xarray as xr

from . import M0


def _pressure(field):
    p = field.plev.values.astype(float)
    if (p.size < 2 or not (np.all(np.diff(p) > 0) or np.all(np.diff(p) < 0))
            or p.min() <= 0 or p.max() <= 1100):
        raise ValueError("Use at least two distinct monotone pressure levels in Pa.")
    return p


def layer_mass(field, ps, *, top=10000., bottom=100000., bounds=None):
    """Positive layer masses in kg/m², clipped at ps and optional bottom (Pa).

    For point levels use midpoint quadrature with the deepest above-ground
    value extended to the surface. For supplied bounds, values represent
    layer means over the exposed part of each layer. Use bottom=None for
    an uncapped surface. Columns with incomplete coverage return NaN.
    """
    p = _pressure(field)
    if top < 0 or (bottom is not None and bottom <= top):
        raise ValueError("Check pressure limits in Pa.")
    if not isinstance(ps, xr.DataArray):
        ps = xr.DataArray(ps)
    xr.align(field, ps, join="exact")
    if "plev" in ps.dims:
        raise ValueError("Surface pressure cannot have a plev dimension.")
    order = np.argsort(p)
    levels = field.plev.isel(plev=order)
    surface = ps if bottom is None else ps.clip(max=bottom)
    if bounds is None:
        mid = (levels.values[1:] + levels.values[:-1]) / 2
        low = np.r_[levels.values[0], mid]
        high = np.r_[mid, levels.values[-1]]
    else:
        xr.align(field, bounds, join="exact")
        if bounds.ndim != 2 or bounds.transpose("plev", ...).shape[1] != 2:
            raise ValueError("Supply bounds of shape (plev, 2).")
        low, high = np.sort(bounds.transpose("plev", ...).values[order], axis=1).T
        if (not np.allclose(high[:-1], low[1:], atol=1e-4, rtol=0)
                or np.any(high <= low) or np.any((low > p[order]) | (high < p[order]))):
            raise ValueError("Check pressure layer centers and contiguous bounds.")
    if low[0] > top or high[-1] <= top:
        raise ValueError("Pressure levels or layer bounds must cover the column top.")
    coords = {"plev": levels}
    upper = xr.DataArray(low, dims="plev", coords=coords).clip(min=top)
    lower = xr.DataArray(high, dims="plev", coords=coords)
    if bounds is None:
        last = (levels <= ps) & (levels.astype(float).shift(plev=-1, fill_value=np.inf) > ps)
        lower = xr.where(last, surface, lower)
    dp = (np.minimum(lower, surface) - upper).clip(min=0)
    if bounds is None:
        dp = dp.where(levels <= ps, 0)
    covered = (surface > top) & (surface <= high[-1])
    mass = (dp / M0.G).where(covered).sel(plev=field.plev)
    return mass.rename("layer_mass").assign_attrs(units="kg m-2")


def integrate(field, mass):
    """Mass integral. Missing data inside a nonempty layer invalidate the column."""
    field, mass = xr.align(field, mass, join="exact")
    result = (field.where(mass > 0, 0) * mass).sum("plev", skipna=False)
    result.attrs = {}
    if isinstance(result, xr.Dataset):
        for name in result:
            result[name].attrs = {}
    return result


def column_integral(field, ps, **limits):
    """Integrate X dp/g, default 100 hPa to min(ps, 1000 hPa)."""
    return integrate(field, layer_mass(field, ps, **limits))


def dp_derivative(field):
    """Pressure derivative with one-sided differences next to terrain."""
    _pressure(field)
    central = field.differentiate("plev")
    p = field.plev
    forward = (field.shift(plev=-1) - field) / (p.shift(plev=-1) - p)
    backward = (field - field.shift(plev=1)) / (p - p.shift(plev=1))
    return central.fillna(forward).fillna(backward).where(field.notnull())


def static_energy(ta, zg, hus):
    """Dry and moist static energy in J/kg."""
    xr.align(ta, zg, hus, join="exact")
    s = M0.CP * ta + M0.G * zg
    return M0.with_units(xr.Dataset(dict(s=s, h=s + M0.LV * hus)), s="J kg-1", h="J kg-1")


def saturation_humidity(ta):
    """Liquid-water saturation specific humidity, Bolton (1980) vapor pressure.

    https://unidata.github.io/MetPy/v1.2/api/generated/metpy.calc.saturation_vapor_pressure.html
    """
    _pressure(ta)
    celsius = ta - 273.15
    es = 611.2 * np.exp(17.67 * celsius / (celsius + 243.5))
    qs = (0.622 * es / (ta.plev - 0.378 * es)).where(ta.plev > es)
    qs.attrs = {"units": "kg kg-1", "phase": "liquid"}
    return qs


def moisture(hus, ta, ps, *, qs=None, **limits):
    """Return W and Ws (kg/m²), and dimensionless column relative humidity."""
    if qs is None:
        qs = saturation_humidity(ta)
    xr.align(hus, ta, qs, join="exact")
    mass = layer_mass(hus, ps, **limits)
    w, ws = integrate(hus, mass), integrate(qs, mass)
    result = xr.Dataset(dict(W=w, Ws=ws, CRH=M0.divide(w, ws)))
    return M0.with_units(result, W="kg m-2", Ws="kg m-2", CRH="1")


def convective_fraction(pr, prc=None):
    """Pointwise Pc/P for wet cells, or None when convective rain is unavailable."""
    if prc is None:
        return None
    xr.align(pr, prc, join="exact")
    fraction = M0.divide(prc, pr.where(pr > 0)).rename("Fc")
    fraction.attrs = {"units": "1"}
    return fraction


def _sample_weights(field, area):
    if "lat" in field.dims:
        return M0.weights(field, area)
    return xr.ones_like(field)


def _bins(x, y, edges, area=None):
    """Pooled conditional means with left-closed bins and a closed final edge."""
    xr.align(x, y, join="exact")
    edges = np.asarray(edges, float)
    if edges.size < 2 or np.any(np.diff(edges) < 0):
        raise ValueError("Supply increasing bin edges.")
    weights = _sample_weights(x, area)
    parts = []
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        keep = (x >= left) & ((x <= right) if i == len(edges) - 2 else (x < right))
        w = weights.where(keep & y.notnull(), 0)
        parts.append(xr.Dataset(dict(x=x.weighted(w).mean(x.dims), y=y.weighted(w).mean(x.dims),
                                     count=(w > 0).sum(x.dims))))
    return xr.concat(parts, dim="bin").assign_coords(lower=("bin", edges[:-1]), upper=("bin", edges[1:]))


def rh_percentiles(pr, rh, ocean, *, area=None, percentiles=range(0, 101, 10)):
    """B1 pooled ocean RH profiles by area-weighted rain percentile and ΔRHCP.

    Use inclusive tails (P≥P90 and P≤P20) at 850 and 700 hPa. Tied rain
    values can leave empty bins, particularly over very dry regions.
    """
    xr.align(pr, rh, ocean, join="exact")
    p = M0.region(pr.where(ocean), (60, 180), (-15, 15))
    humidity = rh.sel(lat=p.lat, lon=p.lon)
    weight = M0.weights(p, area)
    values = p.values.ravel()
    w = weight.broadcast_like(p).values.ravel()
    good = np.isfinite(values) & (w > 0)
    if not good.any():
        raise ValueError("No valid ocean precipitation samples.")
    order = np.argsort(values[good])
    v, w = values[good][order], w[good][order]
    cdf = 100 * (np.cumsum(w) - w / 2) / w.sum()
    pct = np.asarray(list(percentiles))
    edges = np.interp(pct, cdf, v)
    p20, p90 = np.interp([20, 90], cdf, v)
    bins = _bins(p, humidity, edges, area).rename({"x": "rain", "y": "rh"})
    bins = bins.assign_coords(percentile=("bin", (pct[1:] + pct[:-1]) / 2))
    pair = humidity.sel(plev=[85000, 70000])
    wet = pair.where(p >= p90).weighted(weight).mean(p.dims)
    dry = pair.where(p <= p20).weighted(weight).mean(p.dims)
    bins["delta_rhcp"] = (wet - dry).mean("plev", skipna=False)
    bins.attrs.update(p20=float(p20), p90=float(p90))
    return M0.with_units(bins, rain="kg m-2 s-1", rh="1", delta_rhcp="1")


def wave_adjustment(rain, water, *, dims=("lag",), area=None):
    """Slope W on P in seconds and correlation on coincident M2 composites."""
    weight = M0.weights(rain, area) if "lat" in dims else None
    fit = M0.linear_stats(rain, water, dims, weight).rename(slope="tau_wave")
    fit.tau_wave.attrs["units"] = "s"
    return fit


def rain_sensitivity(crh, pr, edges, *, ws, p_star, area=None):
    """B3 log-linear fit of positive conditional rain means over supplied CRH bins.

    ws (kg/m²) and p_star (kg/m²/s) are fixed reference scalars. Report the
    OLS standard error across bins. Use M5 blocks for sampling uncertainty.
    """
    if ws <= 0 or p_star <= 0:
        raise ValueError("Reference saturation water and rain must be positive.")
    curve = _bins(crh, pr, edges, area).rename({"x": "crh", "y": "rain"})
    logp = np.log(curve.rain.where(curve.rain > 0))
    fit = M0.linear_stats(curve.crh, logp, "bin")
    residual = logp - fit.intercept - fit.slope * curve.crh
    xx = curve.crh.where(logp.notnull())
    ssx = ((xx - xx.mean())**2).sum()
    se = np.sqrt(M0.divide((residual**2).sum(), (fit.n - 2).where(fit.n > 2) * ssx))
    curve = curve.assign(alpha=fit.slope, alpha_se=se, p0=np.exp(fit.intercept),
                         tau_fit=M0.divide(ws, fit.slope * p_star), r=fit.r, n=fit.n)
    curve.attrs.update(ws=float(ws), p_star=float(p_star))
    return M0.with_units(curve, crh="1", rain="kg m-2 s-1", p0="kg m-2 s-1",
                         tau_fit="s", alpha="1", alpha_se="1")


def ngms(wap, h, s, ps, *, tolerance=1.e-6, **limits):
    """B1 NGMSv from regional time-mean profiles. Flag weak dry export (W/m²)."""
    xr.align(wap, h, s, join="exact")
    mass = layer_mass(h, ps, **limits)
    valid = mass > 0 if limits.get("bounds") is not None else h.plev <= ps
    dh, ds = dp_derivative(h.where(valid)), dp_derivative(s.where(valid))
    moist, dry = integrate(wap * dh, mass), integrate(wap * ds, mass)
    result = xr.Dataset(dict(ngms=M0.divide(moist, dry, tolerance), moist_export=moist,
                             dry_export=dry, weak_denominator=abs(dry) <= tolerance,
                             dry_stability=-ds))
    return M0.with_units(result, ngms="1", moist_export="W m-2", dry_export="W m-2",
                         dry_stability="J kg-1 Pa-1")


def circulation(pr, wap500, u850, *, dim="time"):
    """Separate precipitation, vertical velocity and wind amplitudes and their ratio."""
    xr.align(pr, wap500, u850, join="exact")
    p, omega, u = [x.std(dim).reset_coords(drop=True) for x in (pr, wap500, u850)]
    result = xr.Dataset(dict(sigma_pr=p, sigma_wap500=omega, sigma_u850=u,
                             rain_ascent_ratio=M0.divide(p, omega)))
    return M0.with_units(result, sigma_pr="kg m-2 s-1", sigma_wap500="Pa s-1",
                         sigma_u850="m s-1", rain_ascent_ratio="kg m-2 Pa-1")


def b2_stability(waves, mean_s, ocean, *, area=None):
    """B2 winter ocean amplitudes and 400–600 hPa stability in the southern warm pool.

    waves is a Dataset with 30–90 d time-filtered pr, wap500 and u850.
    Return maps masked to ocean and area means of the local statistics.
    """
    xr.align(waves, ocean, mean_s, join="exact")
    box = M0.region(waves.where(ocean), (90, 180), (-10, 0))
    winter = box.isel(time=box.time.dt.month.isin(M0.WINTER))
    maps = circulation(winter.pr, winter.wap500, winter.u850)
    stability = (mean_s.sel(plev=40000, drop=True) - mean_s.sel(plev=60000, drop=True)) / 20000
    maps["dry_stability"] = stability.where(ocean).sel(lat=box.lat, lon=box.lon)
    maps.dry_stability.attrs = {"units": "J kg-1 Pa-1"}
    regional = M0.area_mean(maps, area=area)
    return xr.merge([maps, regional.rename({name: "mean_" + name for name in regional})])


def greenhouse(pr_anomaly, rlut_anomaly, *, edges=range(0, 21), area=None):
    """Conditional GEF and pooled 1–5 mm/day GEF. Bin edges are in mm/day."""
    mm = (pr_anomaly * M0.DAY).where(pr_anomaly > 0)
    bins = _bins(mm, rlut_anomaly, edges, area).rename({"x": "rain_mm_day", "y": "olr"})
    bins["gef"] = M0.divide(-bins.olr, M0.LV * bins.rain_mm_day / M0.DAY)
    weak = _bins(mm, rlut_anomaly, [1, 5], area).isel(bin=0, drop=True)
    bins["weak_gef"] = M0.divide(-weak.y, M0.LV * weak.x / M0.DAY)
    return M0.with_units(bins, rain_mm_day="mm d-1", olr="W m-2", gef="1", weak_gef="1")
