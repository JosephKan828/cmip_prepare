"""Synthetic checks for the CMIP7 Group 6 diagnostic modules."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src import M0, M1, M2, M3, M4, M5


def wave(k=2, period=48, phase=0, n=384, samples=1):
    time = pd.date_range("2000-01-01", periods=n, freq=f"{24 // samples}h")
    lat, lon = np.arange(-15, 16, 5), np.arange(0., 360, 5)
    angle = k * np.deg2rad(lon) - 2 * np.pi * np.arange(n)[:, None, None] / (period * samples)
    values = np.cos(angle + phase) + np.zeros((1, lat.size, 1))
    return xr.DataArray(values, coords=dict(time=time, lat=lat, lon=lon),
                        dims=("time", "lat", "lon"), name="pr")


def test_inventory_calendar_and_valid_weights():
    x = wave(n=360)
    x["time"] = xr.date_range("2001", periods=360, calendar="360_day", use_cftime=True)
    assert M0.samples_per_day(x) == 1
    ds = x.to_dataset()
    inventory = M0.availability(ds)
    assert inventory.loc["pr", "available"] and not inventory.loc["prc", "available"]
    assert M0.climatology(ds, by="month").sizes["month"] == 12
    box = M0.region(x, lon=(355, 5), lat=(-5, 5))
    assert box.shape == (360, 3, 3)
    weights = xr.ones_like(x.isel(time=0, drop=True)).where(x.lon == 0)
    np.testing.assert_allclose(M0.area_mean(box, area=weights), x[:, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="gaps"):
        M1.spectra(x.drop_isel(time=3))


def test_direction_parity_power_and_coherence():
    x = wave()
    y = wave(phase=.4)
    s = M1.spectra(x, y)
    np.testing.assert_allclose(s.symmetric.sum(), .5, atol=1e-12)
    assert float(s.antisymmetric.sum()) == 0
    peak = s.sel(frequency=1 / 48, wavenumber=2)
    assert float(peak.symmetric_coherence) == pytest.approx(1.)
    assert float(peak.symmetric_phase) == pytest.approx(.4)
    result = M1.metrics(s, "MJO", observed=s)
    assert result.wavenumber_peak == 2 and result.period_days == 48
    assert result.east_west > 100 and result.model_observed == 1
    assert float(result.speed) == pytest.approx(2 * np.pi * M0.RADIUS / (96 * M0.DAY))
    antisymmetric = wave(-2) * np.sign(x.lat)
    a = M1.spectra(antisymmetric, taper_days=0)
    expected = M0.area_mean((antisymmetric**2).mean("time"))
    assert float(a.antisymmetric.sel(wavenumber=-2).sum()) == pytest.approx(float(expected))
    assert a.symmetric.sum() == 0
    v = M1.spectra(antisymmetric, taper_days=0, meridional=True)
    np.testing.assert_allclose(v.symmetric, a.antisymmetric)


@pytest.mark.parametrize("n", [191, 192])
def test_parseval_with_nonuniform_latitude_weights(n):
    x = wave(n=n)
    x.data = np.random.default_rng(55).normal(size=x.shape)
    area = (1 + x.lat**2) * xr.ones_like(x[0].reset_coords(drop=True))
    spectrum = M1.spectra(x, window_days=n, overlap_days=0, taper_days=0, area=area)
    expected = M0.area_mean((x**2).mean("time"), area=area)
    assert float(spectrum.symmetric.sum() + spectrum.antisymmetric.sum()) == pytest.approx(float(expected))


def test_full_record_masks_and_geography():
    mjo = wave() * (1 + wave().lat / 30)
    kelvin = wave(k=5, period=6)
    original = mjo + kelvin
    masks = M1.wave_masks(M1.spectra(original))
    assert all(masks[name].any() for name in M1.MODES)
    assert masks.multiplicity.max() > 1
    for mode, expected in [("MJO", mjo), ("Kelvin", kelvin)]:
        filtered = M1.wave_filter(original, mode, edge_days=0)
        np.testing.assert_allclose(filtered, expected, atol=1e-12)
    filtered = M1.time_filter(original, (30, 90), edge_days=10)
    np.testing.assert_allclose(filtered, mjo[10:-10], atol=1e-12)
    assert M1.activity(filtered, by="month").sizes["month"] == 12
    variance = M1.activity(filtered).variance
    skill = M1.map_skill(variance, variance)
    assert skill.rmse == 0 and float(skill.pattern_r) == pytest.approx(1.)
    assert M1.persistence(kelvin).mean().item() == pytest.approx(.5, abs=.005)


def test_subdaily_ig_filter_and_nyquist():
    y = wave(k=10, period=1.6, n=768, samples=4)
    s = M1.spectra(y)
    assert not M1.wave_mask(s, "EIG").isel(frequency=-1).any()
    assert M1.wave_mask(s, "EIG").sel(frequency=.625, wavenumber=10)
    np.testing.assert_allclose(M1.wave_filter(y, "EIG", edge_days=0), y, atol=1e-12)


def test_m2_lag_sign_season_and_no_edge_wrap():
    x = wave()
    index = M2.local_index(x)
    delayed = 3 * index.shift(time=4)
    out = M2.lag_regression(delayed, index, [-4, 0, 4], months=M0.WINTER)
    std = float(index.where(index.time.dt.month.isin(M0.WINTER)).std())
    assert out.attrs["index_std"] == pytest.approx(std)
    assert float(out.sel(lag=4)) == pytest.approx(3 * std)
    assert out.idxmax() == 4
    section = M2.longitude_lag(x, index)
    assert float(M2.mc_score(2 * section, section)) == pytest.approx(2.)
    ridge = M2.ridge_speed(section)
    assert float(ridge.speed) == pytest.approx(2 * np.pi * M0.RADIUS / (96 * M0.DAY), rel=.05)
    assert not ridge.in_ridge.sel(lag=25)
    phase = M2.lag_relationship(section, section.shift(lag=2), range(-4, 5))
    assert (phase.peak_offset == 2).all()
    comp = M2.event_composite(index, index, range(-2, 3), spacing_days=30, draws=10)
    assert comp.composite.idxmax() == 0 and comp.sizes["event"] >= 7
    with pytest.raises(ValueError):
        M2.lag_regression(x[1:], index)


def test_fixed_observational_eof_and_combined_fields():
    x = wave()
    obs = -x.isel(lon=18, drop=True) * np.cos(np.deg2rad(x.lon - 90))
    fit = M2.fit_olr_eof(obs)
    pc = M2.project_olr(obs, fit)
    assert float(xr.corr(pc, M2.local_index(obs))) == pytest.approx(-1.)
    np.testing.assert_allclose(M2.project_olr(2 * obs, fit), 2 * pc, atol=1e-12)
    combined = M2.combined_fields(x, 2 * x, x / 3)
    ceof = M2.fit_eof(combined)
    assert float(ceof.explained_fraction.sum()) == pytest.approx(1.)
    pcs = M2.project_eof(combined, ceof)
    assert M2.phase_composites(x, pcs).sizes["phase"] == 8
    assert M2.pc_coupling(pcs).coherence.sel(frequency=1 / 48) > .99


def profile():
    p = [100000, 92500, 85000, 70000, 60000, 50000, 40000, 20000, 10000]
    return xr.DataArray(p, dims="plev", coords={"plev": p}).astype(float)


def test_moving_terrain_pressure_integrals_and_ngms():
    p = profile()
    ps = xr.DataArray([90000., 101500.], dims="time")
    x = xr.ones_like(p).where(p <= ps)
    for field in [x, x[::-1]]:
        actual = M3.column_integral(field, ps)
        np.testing.assert_allclose(actual, np.array([80000, 90000]) / M0.G)
    assert M3.column_integral(x.where(p != 50000), ps).isnull().all()
    m = M3.moisture(.01 * x, 270 * x, ps, qs=.02 * x)
    np.testing.assert_allclose(m.CRH, .5)
    g = M3.ngms(-x, -p, -2 * p, ps)
    np.testing.assert_allclose(g.ngms, .5)
    assert (g.moist_export > 0).all()
    assert M3.ngms(0 * x, -p, -2 * p, ps).ngms.isnull().all()
    with pytest.raises(ValueError, match="Pa"):
        M3.column_integral(p.assign_coords(plev=p / 100), ps)


def test_moist_process_diagnostics():
    x = xr.DataArray(np.arange(1, 11) / 10, dims="time")
    pr = 1.e-7 * np.exp(4 * x)
    fit = M3.rain_sensitivity(x, pr, np.arange(.05, 1.1, .1), ws=50, p_star=1.e-4)
    assert float(fit.alpha) == pytest.approx(4)
    assert float(fit.tau_fit) == pytest.approx(125000)
    assert float(M3.wave_adjustment(pr, pr * M0.DAY, dims="time").tau_wave) == pytest.approx(M0.DAY)
    assert M3.convective_fraction(pr) is None
    np.testing.assert_allclose(M3.convective_fraction(pr, .4 * pr), .4)
    rain = wave(n=10).sel(lat=slice(-10, 0), lon=slice(90, 150))
    rain = xr.ones_like(rain) * x
    ocean = xr.ones_like(rain[0], dtype=bool)
    rh = xr.ones_like(profile()) * rain
    out = M3.rh_percentiles(rain, rh, ocean)
    assert float(out.delta_rhcp) > .6
    p = x * 8 / M0.DAY
    assert float(M3.greenhouse(p, -.2 * p * M0.LV).weak_gef) == pytest.approx(.2)


def test_budget_signs_decomposition_and_q1():
    z = wave(n=10)
    p = profile()
    q = 1.e-7 * p + z * 1.e-4
    zero = xr.zeros_like(q)
    budget = M4.moisture_budget(q, z, z, zero - 1)
    np.testing.assert_allclose(budget.vertical, 1.e-7, atol=1.e-16)
    for component in ("zonal", "meridional"):
        parts = sum(budget[component + suffix] for suffix in ("_mean_wind", "_mean_gradient", "_eddy"))
        np.testing.assert_allclose(parts, budget[component] - budget[component].mean("time"), atol=1e-19)
    residual = budget.tendency - budget.zonal - budget.meridional - budget.vertical
    np.testing.assert_allclose(budget.Sq, residual)
    heating = M4.apparent_heating(zero + 270, zero, zero, zero - 1)
    np.testing.assert_allclose(heating, M0.RD * 270 / p + zero, atol=1e-10)
    assert M4.sumatra(budget, zero.isel(plev=0, drop=True) + 100000).sizes == {"time": 10}


def test_mse_moving_boundaries_and_flux_signs():
    x = xr.ones_like(wave(n=5))
    values = dict(rlus=400, rlds=330, rlut=240, rsdt=360, rsut=110, rsds=180, rsus=30,
                  hfls=60, hfss=5)
    flux = M4.fluxes(xr.Dataset({name: x * v for name, v in values.items()}))
    assert (flux.RLW == -170).all() and (flux.RSW == 100).all()
    levels = [20000, 60000, 90000]
    h = 3.e5 * x.expand_dims(plev=levels)
    bounds = xr.DataArray([[0, 40000], [40000, 80000], [80000, 105000]],
                          dims=("plev", "bnds"), coords={"plev": levels})
    ps = x * xr.DataArray(95000 + 10 * np.arange(5), dims="time")
    b = M4.mse_budget(h, h * 0, h * 0, h * 0, ps, flux, bounds=bounds, full_column=True)
    np.testing.assert_allclose(b.residual, 5, atol=1.e-9)
    np.testing.assert_allclose(b.moving_boundary, 3.e5 * 10 / (M0.G * M0.DAY), atol=1.e-9)
    assert b.attrs["sampling"] == "daily approximate"
    with pytest.raises(ValueError, match="bounds"):
        M4.mse_budget(h, h * 0, h * 0, h * 0, ps, flux, full_column=True)


def test_regime_and_projections():
    rain = wave(n=61).rename(time="lag").assign_coords(lag=np.arange(-30, 31)) / M0.DAY
    d = xr.Dataset(dict(pr=rain, W=rain * M0.DAY, H=M0.LV * M0.DAY * rain,
                        Q1=rain * M0.LV, dry_export=rain * M0.LV))
    fit = M4.regime_tests(d, speed=5, period_days=40)
    assert float(fit.tau_seconds) == pytest.approx(M0.DAY)
    assert float(fit.nmode) == pytest.approx(.4)
    for name in ("wtg_r", "wtg_slope", "dominance_slope", "dominance_r", "moisture_r"):
        assert float(fit[name]) == pytest.approx(1.)
    terms = xr.Dataset(dict(a=d.H * 3, b=d.H.differentiate("lag") / M0.DAY))
    proj = M4.projections(d.H, terms)
    assert float(proj.maintenance.sel(term="a")) == pytest.approx(3)
    assert float(proj.propagation.sel(term="b")) == pytest.approx(1)


def test_synthesis_bootstrap_pairing_and_archive(tmp_path):
    rows = [dict(model=model, experiment=exp, member=member, factor=i, response=i * 2 + delta,
                 tas=299 + delta, skill=i) for i, model in enumerate("ABCD")
            for member in ("12" if model == "A" else "1")
            for exp, delta in [("historical", 0), ("future", 2)]]
    table = M5.metric_table(rows)
    historical = table.query("experiment == 'historical'")
    assert M5.spread(historical, ["factor"]).loc["factor", "mean"] == 1.5
    fit, points = M5.association(historical, "response", "factor")
    assert len(points) == 4 and fit.slope == pytest.approx(2.)
    change = M5.paired_warming(rows, "future", ["response"], skill="skill", min_skill=1)
    assert len(change) == 3 and (change.response_per_K == 1).all()
    reference = dict(speed=5, Gq=2, Ms=1, tau_c=100, k=4)
    future = dict(reference, speed=10, Gq=4)
    assert M5.mjo_scaling(reference, future)["residual"] == pytest.approx(0)
    sample = pd.DataFrame(dict(year=[1, 1, 2, 2], x=[0, 1, 2, 3]))
    draws = M5.block_bootstrap(sample, lambda d: d.x.mean(), draws=30)
    assert set(draws) == {.5, 1.5, 2.5}
    sample = wave().assign_attrs(units="kg m-2 s-1")
    products = dict(spectra=M1.spectra(sample), maps=M1.activity(sample), filtered=sample)
    M5.archive(tmp_path, products, rows, {"window_days": 192}, engine="h5netcdf")
    with xr.open_dataset(tmp_path / "spectra.nc", engine="h5netcdf") as saved:
        assert saved.attrs["window_days"] == 192
    with xr.open_dataset(tmp_path / "maps.nc", engine="h5netcdf") as saved:
        assert saved.variance.attrs["units"] == "(kg m-2 s-1)^2"
    with xr.open_dataset(tmp_path / "filtered.nc", engine="h5netcdf") as saved:
        xr.testing.assert_allclose(sample, saved.pr)
    assert len(pd.read_csv(tmp_path / "metrics.csv")) == len(rows)
    assert json.loads((tmp_path / "settings.json").read_text())["schema_version"] == 1


def test_subdaily_covariance_lost_by_daily_averaging():
    template = wave(n=8, samples=4)
    sign = xr.DataArray([1., -1.] * 4, dims="time", coords={"time": template.time})
    u = xr.ones_like(template) * sign
    q = (u * np.sin(np.deg2rad(u.lon)) * 1.e-4).expand_dims(plev=profile().values)
    zero = q * 0
    def daily(field):
        return field.resample(time="1D").mean()
    fine = M4.advection(q, u, zero, zero)
    coarse = M4.advection(daily(q), daily(u), daily(zero), daily(zero))
    difference = M4.sampling_effect(daily(fine), coarse)
    step = np.deg2rad(5)
    expected = -1.e-4 * np.sin(step) / (M0.RADIUS * step)
    np.testing.assert_allclose(difference.zonal.sel(lon=0, lat=0), expected)
    np.testing.assert_allclose(coarse.zonal, 0)


def test_b2_ocean_amplitudes_and_b5_columns():
    rain = wave(n=120)
    ocean = xr.ones_like(rain[0].reset_coords(drop=True), dtype=bool)
    mean_s = xr.ones_like(ocean) * (350000 - profile() * .5)
    waves = xr.Dataset(dict(pr=rain * 3.e-5, wap500=-rain * .1, u850=rain))
    b2 = M3.b2_stability(waves, mean_s, ocean)
    assert float(b2.mean_dry_stability) == pytest.approx(.5)
    assert float(b2.mean_rain_ascent_ratio) == pytest.approx(3.e-4)
    col = M4.regime_columns(xr.full_like(mean_s, .01), mean_s, xr.full_like(mean_s, -.2),
                            xr.full_like(mean_s, .1), xr.full_like(ocean, 98000, dtype=float))
    np.testing.assert_allclose(col.Q1, col.dry_export)
    np.testing.assert_allclose(col.W, .01 * 88000 / M0.G)
