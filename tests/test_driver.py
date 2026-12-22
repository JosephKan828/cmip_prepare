"""Local NetCDF workflow checks using only temporary, synthetic data."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from Code.prepare_data import FLUXES, open_run
from Code.run_diagnostics import run
from src import M0


def _rain(days=384):
    time = xr.date_range("2001-01-01", periods=days, calendar="noleap", use_cftime=True)
    lon = np.arange(-180., 180., 10.)
    lat = [30., 15., 10., 5., 0., -5., -10., -15., -30.]
    phase = 2 * np.deg2rad(lon) - 2 * np.pi * np.arange(days)[:, None, None] / 48
    rain = 4 + np.cos(phase) + np.zeros((1, len(lat), 1))
    return xr.DataArray(rain, name="precipitation_flux", dims=("time", "latitude", "longitude"),
                        coords={"time": time, "latitude": lat, "longitude": lon},
                        attrs={"units": "mm/day"})


def test_blank_config_creates_no_output(tmp_path):
    with pytest.raises(ValueError, match="INPUT_FILE"):
        run({"pr": "", "ua": ""}, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_split_rain_end_to_end(tmp_path):
    raw = _rain().to_dataset()
    raw.attrs.update(source_id="TestModel", experiment_id="historical", variant_label="member1")
    first, last = tmp_path / "first.nc", tmp_path / "last.nc"
    raw.isel(time=slice(0, 172)).to_netcdf(first, engine="h5netcdf")
    raw.isel(time=slice(172, None)).to_netcdf(last, engine="h5netcdf")
    out = run({"pr": [last, first], "rlut": ""}, output_dir=tmp_path, save_prepared=True)
    assert out.name.startswith("TestModel_historical_member1")
    with xr.open_dataset(out / "prepared_fields.nc", engine="h5netcdf") as ds:
        assert ds.time.dt.calendar == "noleap"
        assert ds.sizes == {"time": 384, "lat": 7, "lon": 36}
        assert ds.lon.min() == 0 and ds.lat[0] == -15
        assert ds.pr.attrs["units"] == "kg m-2 s-1"
        np.testing.assert_allclose(ds.pr.mean(), 4 / M0.DAY)
    with xr.open_dataset(out / "M2_pr_winter_hov.nc", engine="h5netcdf") as section:
        assert section.sizes == {"lag": 61, "lon": 36}
    row = pd.read_csv(out / "metrics.csv").iloc[0]
    assert row.pr_MJO_wavenumber_peak == 2 and row.pr_MJO_period_days == 48
    assert not (out / "M1_rlut_spectra.nc").exists()
    settings = json.loads((out / "settings.json").read_text())["settings"]
    assert settings["annual_harmonics"] == 3
    assert "M1_pr_Kelvin_filtered" in settings["products"]
    with open_run({"pr": [first, last]}, years=(2001, 2001)) as ds:
        assert ds.sizes["time"] == 365


def test_alignment_and_input_errors(tmp_path):
    rain = _rain(10)
    first, second = tmp_path / "pr.nc", tmp_path / "rlut.nc"
    rain.to_netcdf(first, engine="h5netcdf")
    olr = rain.rename("rlut").assign_attrs(units="W m-2")
    olr.isel(time=slice(1, None)).to_netcdf(second, engine="h5netcdf")
    with pytest.raises(ValueError, match="align"):
        with open_run({"pr": first, "rlut": second}):
            pytest.fail("Mismatched time coordinates were accepted.")
    olr.assign_coords(longitude=olr.longitude + 1).to_netcdf(second, engine="h5netcdf")
    with pytest.raises(ValueError, match="align"):
        with open_run({"pr": first, "rlut": second}):
            pytest.fail("Mismatched longitude grids were accepted.")
    with pytest.raises(ValueError, match="Missing ua"):
        with open_run({"ua": first}):
            pytest.fail("Absent variable was accepted.")
    rain.drop_isel(time=3).to_netcdf(first, engine="h5netcdf")
    with pytest.raises(ValueError, match="gaps"):
        with open_run({"pr": first}):
            pytest.fail("A time gap was accepted.")


def test_short_merged_run_with_budget_fields(tmp_path):
    x = xr.ones_like(_rain(5))
    d = xr.Dataset(dict(ps=(1000 * x).assign_attrs(units="hPa")))
    z = x.expand_dims(level=np.array([1000, 850, 700, 500, 100], dtype="int16"))
    for name, value, units in (("hus", 10, "g/kg"), ("ta", 270, "K"), ("zg", 500, "m"),
                               ("ua", 0, "m/s"), ("va", 0, "m/s"), ("wap", 0, "Pa/s")):
        d[name] = (z * value).assign_attrs(units=units)
    d.level.attrs["units"] = "hPa"
    for name in FLUXES:
        d[name] = x.assign_attrs(units="W m-2")
    path = tmp_path / "fields.nc"
    d.to_netcdf(path, engine="h5netcdf")
    out = run({}, combined=path, output_dir=tmp_path)
    with xr.open_dataset(out / "M3_moisture.nc", engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds.W, .01 * 90000 / M0.G)
    with xr.open_dataset(out / "M4_mse_budget.nc", engine="h5netcdf") as ds:
        np.testing.assert_allclose(ds.residual, -1., atol=1e-8)
        assert ds.attrs["sampling"] == "daily approximate"
        assert "truncated" in ds.attrs["column"]
