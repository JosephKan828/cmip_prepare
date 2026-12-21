"""M4 — pressure-coordinate budgets and thermodynamic regime (§§4.1–4.2).

Required preprocessing
----------------------
Follow M0/M3. Supply simultaneous *unfiltered* fields on the same native,
rectilinear pressure grid, preferably 3- or 6-hourly. Convert hybrid levels
to fixed pressure before taking these derivatives. Use increasing, unwrapped
longitude, monotone latitude away from poles, time in order and plev in Pa.
Include spatial/time halos for regional derivatives. Mask terrain. Compute
products here before daily averaging, seasonal removal, filtering and M2 lag
regression. Compare against a daily-only calculation to assess lost covariance.

Use M3.static_energy for h and s. For full closure provide layer means with
matching contiguous bounds spanning 0 to at least max(ps). Flux inputs are
positive in their CMIP directions, W/m². For B5 use tropospheric integrals
instead, regress each deseasonalized term on the same B5 PC, then pass
regressions in SI units to regime_tests. Supply complete Q1 in W/kg when
available, converting K/s by CP. Condensate, unresolved transport and
discretization errors remain in the residual unless separately supplied.
"""
import numpy as np
import xarray as xr

from . import M0, M3


def tendency(field):
    """Time derivative per second, centered inside with one-sided endpoints."""
    seconds = M0.DAY / M0.samples_per_day(field)
    # Use sample positions for calendar-independent finite differences.
    return (field.assign_coords(time=np.arange(field.sizes["time"]))
            .differentiate("time").assign_coords(time=field.time) / seconds)


def horizontal_gradient(field, *, periodic=True):
    """East and north derivatives per metre on constant-pressure surfaces."""
    lon, lat = field.lon.values, field.lat.values
    if (len(lon) < 3 or len(lat) < 2 or np.any(abs(lat) >= 90) or np.any(np.diff(lon) <= 0)
            or not (np.all(np.diff(lat) > 0) or np.all(np.diff(lat) < 0))):
        raise ValueError("Use increasing lon, monotone lat and no poles.")
    if periodic:
        delta = 360 / len(lon)
        if not np.allclose(np.diff(lon), delta, atol=5e-5):
            raise ValueError("Use periodic=False for regional or nonuniform longitude.")
        east = (field.roll(lon=-1) - field.roll(lon=1)) / (2 * delta)
    else:
        east = field.differentiate("lon")
    metres = M0.RADIUS * np.pi / 180
    return east / (metres * np.cos(np.deg2rad(field.lat))), field.differentiate("lat") / metres


def advection(field, ua, va, wap, *, periodic=True):
    """Separate signed zonal, meridional and vertical tendencies in field units/s."""
    xr.align(field, ua, va, wap, join="exact")
    dx, dy = horizontal_gradient(field, periodic=periodic)
    return xr.Dataset(dict(zonal=-ua * dx, meridional=-va * dy,
                           vertical=-wap * M3.dp_derivative(field)))


def moisture_budget(hus, ua, va, wap, *, periodic=True):
    """Local q budget (kg/kg/s) with residual Sq and fixed-mean decomposition.

    The three anomaly terms per direction sum to the horizontal advection
    anomaly on a fixed valid mask. Mean gradients are means of the instantaneous
    gradients. Keep a common valid time sample where terrain moves.
    """
    budget = advection(hus, ua, va, wap, periodic=periodic)
    budget["tendency"] = tendency(hus)
    budget["Sq"] = budget.tendency - budget.zonal - budget.meridional - budget.vertical
    for label, wind, grad in zip(("zonal", "meridional"), (ua, va),
                                 horizontal_gradient(hus, periodic=periodic)):
        valid = wind.notnull() & grad.notnull()
        mean_wind, mean_grad = wind.where(valid).mean("time"), grad.where(valid).mean("time")
        dw, dg = wind - mean_wind, grad - mean_grad
        product = dw * dg
        budget[label + "_mean_wind"] = -mean_wind * dg
        budget[label + "_mean_gradient"] = -dw * mean_grad
        budget[label + "_eddy"] = -(product - product.mean("time"))
    budget.attrs["sampling"] = "daily approximate" if M0.samples_per_day(hus) == 1 else "subdaily"
    return M0.with_units(budget.transpose(*hus.dims), **{v: "kg kg-1 s-1" for v in budget})


def sampling_effect(mean_products, products_of_means):
    """Estimate subdaily contributions as mean(products) minus products(means).

    Supply the same advection terms on matched daily timestamps. First input
    is daily-averaged subdaily diagnostics, second is computed on daily inputs.
    For integrated terms the difference also includes moving layer effects.
    """
    if set(mean_products.data_vars) != set(products_of_means.data_vars):
        raise ValueError("Select matching daily budget terms.")
    a, b = xr.align(mean_products, products_of_means, join="exact")
    if M0.samples_per_day(a) != 1:
        raise ValueError("Aggregate both budgets to the same daily sampling.")
    difference = a - b
    return difference.assign_attrs(difference="mean of products minus product of daily means")


def sumatra(budget, ps, *, area=None, bounds=None):
    """B4 mass-weighted 850–700 hPa mean south of Sumatra, before lag selection."""
    mass = M3.layer_mass(budget, ps, top=70000, bottom=85000, bounds=bounds)
    layer = M0.divide(M3.integrate(budget, mass), mass.sum("plev", skipna=False))
    result = M0.area_mean(layer, (95, 120), (-15, -7.5), area=area)
    result.attrs = {"layer_pa": (70000, 85000)}
    return M0.with_units(result, **{v: "kg kg-1 s-1" for v in result})


def fluxes(ds):
    """Column LW, SW, net radiation and upward turbulent fluxes, positive heating."""
    lw = ds.rlus - ds.rlds - ds.rlut
    sw = ds.rsdt - ds.rsut - ds.rsds + ds.rsus
    result = xr.Dataset(dict(RLW=lw, RSW=sw, R=lw + sw, LH=ds.hfls, SH=ds.hfss),
                        attrs={"positive": "into atmosphere"})
    return M0.with_units(result, **{v: "W m-2" for v in result})


def mse_budget(h, ua, va, wap, ps, surface_fluxes, *, bounds=None, full_column=False,
               periodic=True, extra_heating=None):
    """MSE budget in W/m², except H in J/m². Pass the output of fluxes().

    storage = dH/dt. moving_boundary = dH/dt - integral(dh/dt), including
    discrete layer changes. residual = integral(dh/dt) - summed physical
    tendencies. extra_heating is an optional independently diagnosed net
    source in W/m². The default 100–1000 hPa residual includes the mismatch
    with full-column fluxes and cannot be interpreted as closure error alone.
    """
    xr.align(h, ua, va, wap, ps, surface_fluxes, join="exact")
    if full_column and bounds is None:
        raise ValueError("Full-column closure requires explicit pressure bounds.")
    limits = dict(top=0, bottom=None) if full_column else {}
    mass = M3.layer_mass(h, ps, bounds=bounds, **limits)
    if bounds is None:
        h = h.where(h.plev <= ps)
    else:
        h = h.where(mass > 0)
    adv = advection(h, ua, va, wap, periodic=periodic)
    result = M3.integrate(adv, mass)
    result["H"] = M3.integrate(h, mass)
    result["storage"] = tendency(result.H)
    result["local_tendency"] = M3.integrate(tendency(h), mass)
    result["moving_boundary"] = result.storage - result.local_tendency
    result = xr.merge([result, surface_fluxes[["RLW", "RSW", "R", "LH", "SH"]]], join="exact")
    forcing = result.zonal + result.meridional + result.vertical + result.R + result.LH + result.SH
    if extra_heating is not None:
        xr.align(forcing, extra_heating, join="exact")
        result["extra_heating"] = extra_heating
        forcing = forcing + extra_heating
    result["residual"] = result.local_tendency - forcing
    result["column_mass"] = mass.sum("plev", skipna=False)
    for name in result:
        unit = {"H": "J m-2", "column_mass": "kg m-2"}.get(name, "W m-2")
        result[name].attrs = {"units": unit}
    return result.assign_attrs(
        column="full" if full_column else "truncated 100–1000 hPa with full-column flux mismatch",
        sampling="daily approximate" if M0.samples_per_day(h) == 1 else "subdaily",
        residual_includes="unresolved transport, condensate unless supplied, discretization")


def apparent_heating(ta, ua, va, wap, *, periodic=True):
    """Q1 = cp DT/Dt - omega Rd T/p, in W/kg."""
    adv = advection(ta, ua, va, wap, periodic=periodic)
    material = tendency(ta) - adv.zonal - adv.meridional - adv.vertical
    q1 = M0.CP * material - M0.RD * ta * wap / ta.plev
    return q1.rename("Q1").assign_attrs(units="W kg-1")


def regime_columns(hus, s, wap, q1, ps, *, bounds=None):
    """Compute simultaneous B5 tropospheric quantities before lag regression."""
    xr.align(hus, s, wap, q1, ps, join="exact")
    mass = M3.layer_mass(hus, ps, bounds=bounds)
    valid = mass > 0 if bounds is not None else s.plev <= ps
    ds = M3.dp_derivative(s.where(valid))
    fields = xr.Dataset(dict(W=hus, H=s + M0.LV * hus, Q1=q1, dry_export=wap * ds))
    return M0.with_units(M3.integrate(fields, mass), W="kg m-2", H="J m-2", Q1="W m-2",
                         dry_export="W m-2")


def projections(H, terms, *, area=None, dims=("lag", "lat", "lon")):
    """Area/lag projections of regressed budget terms on H and its lag derivative.

    Supply a Dataset of individual tendencies, and uniform lag coordinates in
    days. Maintenance units are s^-1 and propagation is dimensionless.
    """
    xr.align(H, terms, join="exact")
    steps = np.diff(H.lag.values)
    if not steps.size or steps[0] <= 0 or not np.allclose(steps, steps[0]):
        raise ValueError("Use uniformly spaced increasing lags in days.")
    weight = M0.weights(H, area) if "lat" in dims else 1.
    data = terms.to_array("term")
    def project(x):
        valid = data.notnull() & x.notnull()
        return M0.divide((weight * x * data).where(valid).sum(dims),
                         (weight * x**2).where(valid).sum(dims))
    result = xr.Dataset(dict(maintenance=project(H),
                             propagation=project(H.differentiate("lag") / M0.DAY)))
    return M0.with_units(result, maintenance="s-1", propagation="1")


def regime_tests(composite, *, speed, period_days, c=50., area=None,
                 lon=(75, 100), lat=(-10, 10), max_lag=30):
    """B5 continuous diagnostics on regressed pr, W, Q1, dry_export, H.

    Pool area-weighted space–lag pairs. Regress W on P, Q1 on omega ds/dp,
    and Lv W on H. speed is the measured ridge speed (m/s). Only positive
    tau permits a mode number. No MJO thresholds are applied to other waves.
    """
    if period_days <= 0 or c <= 0:
        raise ValueError("Use a positive period and reference speed.")
    d = M0.region(composite, lon, lat)
    d = d.isel(lag=abs(d.lag) <= max_lag)
    dims = ("lag", "lat", "lon")
    w = M0.weights(d, area)
    control = M0.linear_stats(d.pr, d.W, dims, w)
    wtg = M0.linear_stats(d.dry_export, d.Q1, dims, w)
    dominance = M0.linear_stats(d.H, M0.LV * d.W, dims, w)
    tau = control.slope
    number = M0.divide((speed / c)**2 * period_days * M0.DAY, tau.where(tau > 0))
    tests = xr.Dataset(dict(tau_seconds=tau, moisture_r=control.r,
                            wtg_slope=wtg.slope, wtg_r=wtg.r,
                            dominance_slope=dominance.slope, dominance_r=dominance.r,
                            nmode=number, log10_nmode=np.log10(number.where(number > 0))),
                       attrs=dict(speed_ms=float(speed), period_days=float(period_days), c_ms=float(c)))
    return M0.with_units(tests, **{v: "s" if v == "tau_seconds" else "1" for v in tests})
