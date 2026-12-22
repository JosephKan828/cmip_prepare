"""Configuration, CLI, batch diagnostics, summary and figure integration checks."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from Code.run_diagnostics import configured_runs, main
from Code.summarize import summarize

BATCH = Path(__file__).resolve().parents[1] / "Code" / "run_batch.sh"


def _write_rain(path, model, member="r1", start=0, stop=384):
    path.parent.mkdir(parents=True, exist_ok=True)
    lon = np.arange(0, 360, 10)
    lat = np.arange(-15, 16, 5)
    time = xr.date_range("2001-01-01", periods=stop, calendar="noleap", use_cftime=True)[start:]
    angle = np.deg2rad(lon) * 2 - 2 * np.pi * np.arange(start, stop)[:, None, None] / 48
    values = (4 + np.cos(angle)) * np.ones((1, len(lat), 1))
    data = xr.Dataset({"pr": (("time", "lat", "lon"), values, {"units": "mm/day"})},
                      coords={"time": time, "lat": lat, "lon": lon},
                      attrs=dict(source_id=model, experiment_id="historical",
                                 variant_label=member, grid_label="gn"))
    data.to_netcdf(path, engine="h5netcdf")


def _batch(config, *flags):
    return subprocess.run(
        ["bash", str(BATCH), "--config", str(config), "--output-dir", "output with spaces", *flags],
        cwd=config.parent, env={**os.environ, "PYTHON": sys.executable},
        text=True, capture_output=True, timeout=90,
    )


def test_cli_paths_and_metadata(tmp_path):
    paths = [tmp_path / name for name in ("early.nc", "late.nc")]
    _write_rain(paths[0], "Test", stop=5)
    _write_rain(paths[1], "Test", start=5, stop=12)
    out = tmp_path / "output"
    args = ["--file", f"pr={paths[1]}", "--file", f"pr={paths[0]}", "--output-dir", str(out)]
    with pytest.raises(ValueError, match="source_id"):
        main([*args, "--model", "Other"])
    main(["--input", str(paths[0]), "--dry-run", "--output-dir", str(out)])
    assert not out.exists()
    main([*args, "--model", "Test", "--experiment", "historical", "--member", "r1"])
    settings = json.loads(next(out.glob("*/settings.json")).read_text())["settings"]
    assert settings["start"] == "2001-01-01" and settings["end"] == "2001-01-12"
    assert settings["grid"] == "gn" and settings["calendar"] == "noleap"
    assert set(settings["files"]["pr"]) == set(map(str, paths))


def test_config_validation_and_selection(tmp_path):
    config = tmp_path / "models.json"
    item = dict(model="A", experiment="historical", member="r1", files={"pr": ""})
    config.write_text(json.dumps(dict(runs=[item])))
    with pytest.raises(ValueError, match="No configured runs"):
        configured_runs(config, {})
    item["files"]["pr"] = "rain.nc"
    config.write_text(json.dumps(dict(runs=[item, item])))
    with pytest.raises(ValueError, match="Duplicate"):
        configured_runs(config, {})
    _write_rain(tmp_path / "rain.nc", "A", stop=12)
    config.write_text(json.dumps(dict(runs=[dict(item, grid="wrong"), dict(item, member="r2")])))
    with pytest.raises(ValueError, match="grid_label"):
        main(["--config", str(config), "--member", "r1", "--dry-run"])
    with pytest.raises(ValueError, match="variant_label"):
        main(["--config", str(config), "--member", "r2", "--dry-run"])
    config.write_text(json.dumps(dict(runs=[dict(item, calendar="360_day")])))
    with pytest.raises(ValueError, match="calendar"):
        main(["--config", str(config), "--dry-run"])


def test_batch_discovers_models_isolates_failure_and_retries(tmp_path):
    config = tmp_path / "models.json"
    root = tmp_path / "input files"
    (root / "A").mkdir(parents=True)
    _write_rain(root / "B" / "B_r1_first.nc", "B", stop=200)
    _write_rain(root / "B" / "B_r1_last.nc", "B", start=200)
    config.write_text(json.dumps(dict(
        model_directory="input files",
        files={"pr": "{model_directory}/{model}/{model}_{member}_*.nc"},
        runs=[dict(model="*", experiment="historical", member="r1", calendar="noleap")],
    )))
    out = tmp_path / "output with spaces"
    check = _batch(config, "--dry-run", "--model", "B")
    assert check.returncode == 0 and "B_r1_first.nc" in check.stdout and not out.exists()
    attempted = _batch(config, "--jobs", "2")
    assert attempted.returncode != 0 and "Completed 1 of 2" in attempted.stdout
    first = next(out.iterdir())
    assert "No matching" in (first / "logs/A_historical_r1.log").read_text()
    assert len(list(first.glob("*/availability.csv"))) == 1
    assert pd.read_csv(first / "M5/runs.csv").model.tolist() == ["B"]
    assert len(list(first.glob("figures/B_*/M1_pr_spectra.png"))) == 1
    assert not (first / "figures/M5").exists()
    _write_rain(root / "A" / "A_r1_complete.nc", "A")
    retried = _batch(config, "--model", "A", "--member", "r1")
    assert retried.returncode == 0, retried.stderr
    assert len(list(out.glob("batch_*"))) == 2
    summary = summarize(sorted(out.glob("batch_*")), tmp_path / "summary")
    assert set(pd.read_csv(summary / "metrics.csv").model) == {"A", "B"}
    spread = pd.read_csv(summary / "spread.csv").set_index("metric")
    assert spread.loc["pr_MJO_period_days", "n"] == 2
    assert spread.loc["pr_MJO_period_days", "mean"] == 48


def test_one_command_runs_summary_and_plots(tmp_path):
    config = tmp_path / "models.json"
    for model in ("A", "B"):
        _write_rain(tmp_path / f"{model}.nc", model)
    config.write_text(json.dumps(dict(
        files={"pr": "{model}.nc"},
        runs=[dict(model=model, experiment="historical", member="r1") for model in ("A", "B")],
    )))
    result = _batch(config, "--jobs", "2", "--dpi", "60")
    assert result.returncode == 0, result.stdout + result.stderr
    batch = next((tmp_path / "output with spaces").iterdir())
    assert set(pd.read_csv(batch / "M5/model_means.csv").model) == {"A", "B"}
    assert (batch / "M5/spread.csv").is_file()
    assert len(list(batch.glob("figures/*/M2_pr_winter_hov.png"))) == 2
    comparison = batch / "figures/M5/historical_comparison.png"
    assert comparison.stat().st_size > 0
    assert "Comparison:" in (batch / "logs/figures.log").read_text()
    assert "2 models" in (batch / "logs/summary.log").read_text()


def test_batch_options_and_incompatible_periods(tmp_path):
    config = tmp_path / "models.json"
    _write_rain(tmp_path / "A.nc", "A", stop=8)
    _write_rain(tmp_path / "B.nc", "B", stop=12)
    config.write_text(json.dumps(dict(
        files={"pr": "{model}.nc"},
        runs=[dict(model=model, experiment="historical", member="r1") for model in ("A", "B")],
    )))
    out = tmp_path / "output with spaces"
    assert _batch(config, "--dpi", "0").returncode == 2
    assert not out.exists()
    result = _batch(config, "--model", "A", "--diagnostics-only")
    assert result.returncode == 0, result.stderr
    first = next(out.iterdir())
    assert list(first.glob("*/availability.csv"))
    assert not (first / "M5").exists() and not (first / "figures").exists()
    result = _batch(config)
    assert result.returncode != 0
    second, = set(out.iterdir()) - {first}
    assert "Incompatible end" in (second / "logs/summary.log").read_text()
    assert len(list(second.glob("figures/*/M0_climatology.png"))) == 2
    assert not (second / "figures/M5").exists()


def test_summary_weights_models_and_checks_periods(tmp_path):
    for model, member, score in [("A", "r1", 2), ("A", "r2", 4), ("B", "r1", 9)]:
        folder = tmp_path / f"{model}_{member}"
        folder.mkdir()
        pd.DataFrame([dict(model=model, member=member, experiment="historical", score=score)]).to_csv(
            folder / "metrics.csv", index=False)
        settings = dict(start="1995-01-01", end="2014-12-31", calendar="noleap",
                        samples_per_day=1, latitude_limit=25, window_days=192, overlap_days=96,
                        taper_days=15, edge_days=100, annual_harmonics=3, detrend=False)
        (folder / "settings.json").write_text(json.dumps({"settings": settings}))
        (folder / "availability.csv").touch()
    out = summarize([tmp_path])
    assert pd.read_csv(out / "spread.csv")["mean"].item() == 6
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([tmp_path, tmp_path])
    settings["start"] = "2000-01-01"
    (folder / "settings.json").write_text(json.dumps({"settings": settings}))
    with pytest.raises(ValueError, match="Incompatible start"):
        summarize([tmp_path])
