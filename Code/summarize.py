"""Collect finished diagnostic runs and apply M5 separately to each experiment."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import M5


def run_folders(batches):
    """Yield completed runs from batch directories or individual run folders."""
    for batch in batches:
        if not batch.is_dir():
            raise ValueError(f"Batch directory not found: {batch}")
        if (batch / "availability.csv").is_file():
            yield batch
        else:
            for marker in sorted(batch.glob("*/availability.csv")):
                yield marker.parent


def collect_runs(batches):
    """Combine one or more batch directories, including successful reruns only once.

    Require one row per model, experiment and member, and matching periods,
    sampling and diagnostic settings within each experiment. A run's final
    availability.csv is written only after all M5.archive products succeed.
    """
    rows, details = [], []
    comparisons = {}
    keys = ("start", "end", "samples_per_day", "latitude_limit", "window_days",
            "overlap_days", "taper_days", "edge_days", "annual_harmonics", "detrend")
    for folder in run_folders(batches):
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))["settings"]
        data = pd.read_csv(folder / "metrics.csv", dtype={k: str for k in M5.KEYS})
        if len(data) != 1:
            raise ValueError(f"Expected one metrics row in {folder}")
        row = data.iloc[0].to_dict()
        identity = {k: row[k] for k in M5.KEYS}
        if identity != settings.get("run", identity):
            raise ValueError(f"Metrics and settings identify different runs in {folder}")
        # December ends one day earlier in 360-day model years.
        choices = {key: settings[key] for key in keys}
        if settings["calendar"] == "360_day" and choices["end"].endswith("-12-30"):
            choices["end"] = choices["end"][:4] + "-12-31"
        expected = comparisons.setdefault(row["experiment"], choices)
        differences = [k for k in keys if choices[k] != expected[k]]
        if differences:
            raise ValueError(f"Incompatible {', '.join(differences)} in {folder}")
        rows.append(row)
        details.append(dict(**identity, start=settings["start"], end=settings["end"],
                            calendar=settings["calendar"], grid=settings.get("grid"),
                            directory=str(folder.resolve())))
    if not rows:
        raise ValueError("No completed runs in the specified batch directories.")
    return M5.metric_table(rows), M5.metric_table(details)


def summarize(batches, output_dir=None):
    """Write per-run tables and equal-model summaries for each experiment."""
    table, details = collect_runs(batches)
    metrics = [k for k in table.columns if k not in M5.KEYS]
    means, spreads = [], []
    for experiment, group in table.groupby("experiment"):
        means.append(M5.model_means(group, metrics).reset_index().assign(experiment=experiment))
        if metrics:
            spread = M5.spread(group, metrics).rename_axis("metric").reset_index()
            spreads.append(spread.assign(experiment=experiment))

    out = output_dir or batches[0] / "M5"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False)
    details.to_csv(out / "runs.csv", index=False)
    pd.concat(means).to_csv(out / "model_means.csv", index=False)
    if spreads:
        pd.concat(spreads).to_csv(out / "spread.csv", index=False)
    else:
        print("No scalar metrics were produced. Check the supplied variables and record lengths.")
    print(f"M5: {len(table)} runs from {table.model.nunique()} models in {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path, help="one or more batch directories")
    parser.add_argument("--output-dir", type=Path, help="default: M5 under the first batch")
    args = parser.parse_args()
    try:
        summarize(args.batches, args.output_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Cannot summarize: {error}\n")
