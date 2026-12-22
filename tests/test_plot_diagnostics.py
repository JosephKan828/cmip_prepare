"""Headless plotting checks using only synthetic output in temporary folders."""
from contextlib import contextmanager
import json

from matplotlib.collections import LineCollection, QuadMesh
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from Code import plot_diagnostics as plots
from Code.run_diagnostics import run
from Code.summarize import summarize


def test_plot_rain_and_humidity(tmp_path, monkeypatch):
    time = xr.date_range("2001-01-01", periods=384, calendar="360_day", use_cftime=True)
    lon = np.arange(0, 360, 10)
    lat = np.arange(-15, 16, 5)
    phase = 2 * np.deg2rad(lon) - 2 * np.pi * np.arange(len(time))[:, None, None] / 48
    pr = xr.DataArray(4 + np.cos(phase) + np.zeros((1, len(lat), 1)),
                      coords={"time": time, "lat": lat, "lon": lon},
                      dims=("time", "lat", "lon"), attrs={"units": "mm/day"})
    hus = (pr * .001).expand_dims(plev=[50000., 85000.]).assign_attrs(units="kg/kg")
    hus.plev.attrs["units"] = "Pa"
    path = tmp_path / "input.nc"
    xr.Dataset(dict(pr=pr, hus=hus)).to_netcdf(path, engine="h5netcdf")
    folder = run({}, combined=path, output_dir=tmp_path, model="Sample", save_prepared=True)
    products = json.loads((folder / "settings.json").read_text())["settings"]["products"]
    # A previous run could leave files that are no longer part of the current manifest.
    (folder / "M3_moisture.nc").touch()
    rendered = {}
    widths = {}
    original_figure = plots.figure

    @contextmanager
    def inspect_panels(path, *args, **kwargs):
        with original_figure(path, *args, **kwargs) as (fig, axes):
            yield fig, axes
            widths[path.stem] = fig.get_figwidth()
            rendered[path.stem] = [
                (mesh.get_cmap().name, mesh.get_clim(),
                 any(isinstance(layer, LineCollection) for layer in ax.collections))
                for ax in axes
                for mesh in ax.collections
                if isinstance(mesh, QuadMesh)
            ]
            if path.stem == "M1_pr_spectra_ratio":
                for ax in axes:
                    mesh = next(layer for layer in ax.collections if isinstance(layer, QuadMesh))
                    np.testing.assert_allclose(mesh.to_rgba(.79), (1, 1, 1, 1))
                    assert mesh.to_rgba(.8) != (1, 1, 1, 1)
                assert mesh.colorbar.extend == "max"
            elif path.stem == "M0_climatology":
                rainfall = next(layer for layer in axes[0].collections if isinstance(layer, QuadMesh))
                np.testing.assert_allclose(rainfall.colorbar.get_ticks(), (0, 3, 6, 9, 12, 15))

    monkeypatch.setattr(plots, "figure", inspect_panels)
    figures = plots.plot([folder], dpi=45)
    expected = {name for name in products if not name.startswith("prepared_")}
    assert {p.stem for p in figures} == expected | {"M1_pr_spectra_ratio"}
    assert {"M2_pr_winter_hus", "M2_pr_Kelvin_hov", "M1_pr_MJO_seasonal"} <= expected
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in figures)
    assert not plots.plt.get_fignums()
    assert plots.metric_label("pr_MJO_std")[2] == 86400
    assert plots.metric_label("pr_MJO_variance")[2] == 86400**2
    expected_panels = {
        "M0_climatology": [("BrBG", (0, 15), True), ("Blues", (0, 20), False)],
        "M1_pr_spectra": [("Reds", (-12, -10), False)] * 3,
        "M1_pr_spectra_ratio": [("Purples", (.8, 1.5), False)] * 2,
        "M1_pr_MJO_filtered": [("YlGn", (-5, 5), False)],
        "M2_pr_winter_hov": [("YlGn", (-5, 5), False)],
        "M1_pr_Kelvin_filtered": [("YlGnBu", (-5, 5), False)],
        "M2_pr_Kelvin_hov": [("YlGnBu", (-5, 5), False)],
        "M1_pr_MJO_seasonal": [("Blues", (0, 20), True)] * 3,
        "M1_pr_Kelvin_seasonal": [("Blues", (0, 20), True)] * 3,
        "M1_pr_persistence": [("BrBG", (0, 1), True)],
    }
    assert {name: rendered[name] for name in expected_panels} == expected_panels
    assert all(widths[name] == 16 for name in (
        "M0_climatology", "M1_pr_MJO_seasonal", "M1_pr_Kelvin_seasonal"
    ))


def _metric_run(root, model, member, value, experiment="historical"):
    folder = root / f"{model}_{experiment}_{member}"
    folder.mkdir()
    ids = dict(model=model, member=member, experiment=experiment)
    settings = dict(start="1995-01-01", end="2014-12-31", calendar="noleap", run=ids,
                    samples_per_day=1, latitude_limit=25, window_days=192, overlap_days=96,
                    taper_days=15, edge_days=100, annual_harmonics=3, detrend=False)
    (folder / "settings.json").write_text(json.dumps({"settings": settings}))
    (folder / "availability.csv").touch()
    pd.DataFrame([dict(**ids, pr_MJO_speed=value)]).to_csv(folder / "metrics.csv", index=False)
    return folder


def test_comparison_averages_members_and_accepts_exported_m5(tmp_path):
    _metric_run(tmp_path, "A", "r1", 2)
    _metric_run(tmp_path, "A", "r2", 4)
    _metric_run(tmp_path, "B", "r1", 9)
    _metric_run(tmp_path, "C", "r1", np.nan)
    _metric_run(tmp_path, "A", "r1", 12, "ssp585")
    (tmp_path / "unfinished").mkdir()
    means, _ = plots.comparison_data([tmp_path], False)
    historical = means.query("experiment == 'historical'").set_index("model")
    assert historical.pr_MJO_speed.mean() == pytest.approx(6)
    assert pd.isna(historical.loc["C", "pr_MJO_speed"])
    figures = plots.plot([tmp_path], comparison_only=True, dpi=50)
    assert figures == [tmp_path / "figures/M5/historical_comparison.png"]
    assert figures[0].is_file()
    assert not (tmp_path / "M5").exists()
    summary = summarize([tmp_path])
    exported = plots.plot([summary], metrics=["pr_MJO_speed"], dpi=50)
    assert len(exported) == 1 and exported[0].is_file()
    with pytest.raises(ValueError, match="Unknown comparison metrics"):
        plots.plot([tmp_path], metrics=["missing"])


def test_refuse_unmatched_comparisons(tmp_path):
    folder = _metric_run(tmp_path, "A", "r1", 2)
    with pytest.raises(ValueError, match="No figures"):
        plots.plot([folder], comparison_only=True)
    with pytest.raises(ValueError, match="Duplicate"):
        plots.plot([tmp_path, folder], comparison_only=True)
    other = _metric_run(tmp_path, "B", "r1", 5)
    settings = other / "settings.json"
    settings.write_text(settings.read_text().replace("1995", "1996"))
    with pytest.raises(ValueError, match="Incompatible start"):
        plots.plot([tmp_path], comparison_only=True)
    assert not (tmp_path / "figures").exists()
