"""M5 — historical synthesis, paired warming response and output (§§5.1–5.3).

Required preprocessing
----------------------
Assemble one row per model, experiment and member with scalar M1–M4 metrics.
Use consistent observational windows, grids, masks, units and settings.
Analyze one experiment at a time. Keep absent optional metrics as NaN.
Supply family, resolution and mean rain for sensitivity tests. For bootstrap
uncertainty prepare complete year/season blocks, including a single year
label for each Nov–Apr season. Keep precomputed filters and lag pairs intact.

For future comparisons match members, use equal-length windows, and add a
global area-weighted mean tas (K) from each period. Select skill subsets
using historical results only. For the optional MJO scaling supply positive
B3 Gq (meridional column humidity gradient magnitude), Ms (first-baroclinic
gross dry stability), tau_c, speed and nonzero k using identical reference
points, domains and units. This scaling is specific to the MJO.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

KEYS = ["model", "experiment", "member"]


def metric_table(rows):
    """Validate run identifiers and return a tidy table ready for CSV export."""
    frame = pd.DataFrame(rows).copy()
    if not set(KEYS) <= set(frame) or frame[KEYS].isna().any().any():
        raise ValueError("Identify every row by model, experiment and member.")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate model, experiment and member.")
    return frame.sort_values(KEYS).reset_index(drop=True)


def model_means(table, metrics, *, family=None):
    """Average members, then optionally models within a genealogy group."""
    df = metric_table(table)
    if df.experiment.nunique() != 1:
        raise ValueError("Select a single experiment.")
    means = df.groupby("model")[list(metrics)].mean()
    if family:
        if (df[family].isna().any() or (df.groupby("model")[family].nunique() != 1).any()):
            raise ValueError("Supply one family per model.")
        means = means.groupby(df.groupby("model")[family].first()).mean()
    return means


def spread(table, metrics, *, family=None):
    """Equal-model mean, sample SD, quantiles and available unit count."""
    df = model_means(table, metrics, family=family)
    return pd.DataFrame(dict(n=df.count(), mean=df.mean(), std=df.std(),
                             p05=df.quantile(.05), median=df.median(), p95=df.quantile(.95)))


def association(table, response, factor, *, controls=(), family=None):
    """Intermodel slope and partial correlation after removing linear controls.

    Use complete common members before averaging. Repeat with controls such
    as resolution/mean rain or family='family' to check sensitivity. Return
    residualized points for scatterplots when controls are supplied.
    """
    names = [factor, response, *controls]
    data = metric_table(table).replace([np.inf, -np.inf], np.nan).dropna(subset=names)
    if data.empty:
        raise ValueError("No common members.")
    means = model_means(data, names, family=family)
    design = np.column_stack([np.ones(len(means)), means[list(controls)].to_numpy()])
    if len(means) <= design.shape[1] + 1 or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Need more independent models or fewer controls.")
    points = means[[factor, response]].copy()
    if controls:
        values = points.to_numpy()
        points.loc[:, :] = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    x, y = points[factor], points[response]
    if np.ptp(x) == 0:
        raise ValueError("Factor has no intermodel variation.")
    slope = x.cov(y) / x.var()
    fit = pd.Series(dict(n=len(points), slope=slope, intercept=y.mean() - slope * x.mean(),
                         r=x.corr(y)))
    return fit, points


def scatter(table, response, factor, *, ax=None, **options):
    """Plot one point per model/family and the association fit on a Matplotlib axis."""
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
    fit, points = association(table, response, factor, **options)
    x, y = points[factor], points[response]
    ax.scatter(x, y)
    limits = np.array([x.min(), x.max()])
    ax.plot(limits, fit.intercept + fit.slope * limits, color="0.3")
    suffix = " (adjusted)" if options.get("controls") else ""
    ax.set(xlabel=factor + suffix, ylabel=response + suffix,
           title=f"r = {fit.r:.2f}, n = {len(points)}")
    return ax


def block_bootstrap(data, statistic, *, block="year", draws=1000, seed=0):
    """Resample whole labelled blocks jointly and recompute a scalar statistic.

    data is a DataFrame of observations or summaries with a year/season column.
    statistic receives a DataFrame with a resampled block id ('draw_block').
    Preserve paired models/references within each block. Do not rerun FFTs
    across the concatenated blocks.
    """
    if data[block].isna().any() or draws < 1:
        raise ValueError("Use complete block labels and a positive draw count.")
    groups = [g for _, g in data.groupby(block, sort=False)]
    if len(groups) < 2:
        raise ValueError("Need two or more complete blocks.")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        indices = rng.integers(len(groups), size=len(groups))
        sample = pd.concat([groups[i].assign(draw_block=j) for j, i in enumerate(indices)],
                           ignore_index=True)
        estimates.append(float(statistic(sample)))
    return pd.Series(estimates, name="bootstrap")


def paired_warming(table, future, metrics, *, historical="historical", tas="tas",
                   skill=None, min_skill=None):
    """Paired metric changes per K. Return only matched, positively warming runs.

    Specify variance and standard deviation as separate metric columns.
    An optional historical skill cutoff is applied before pairing.
    """
    if historical == future:
        raise ValueError("Use distinct experiments.")
    df = metric_table(table)
    keys = ["model", "member"]
    before = df[df.experiment == historical].set_index(keys)
    after = df[df.experiment == future].set_index(keys)
    if skill is not None:
        if min_skill is None:
            raise ValueError("Provide a historical skill threshold.")
        before = before[before[skill] >= min_skill]
    before, after = before.align(after, join="inner", axis=0)
    warming = after[tas] - before[tas]
    if not (warming > 0).any():
        raise ValueError("No matched runs with positive warming.")
    delta = (after[list(metrics)] - before[list(metrics)]).div(warming.where(warming > 0), axis=0)
    result = delta.add_suffix("_per_K").assign(warming_K=warming, experiment=future)
    return result[result.warming_K > 0].reset_index()


def mjo_scaling(historical, future):
    """Measured Δln(speed), signed MJO contributions, prediction and residual.

    Inputs are matching mappings of scalars or aligned pandas Series. Missing
    or nonpositive log arguments produce NaN. Divide by warming for per-K rates.
    """
    def change(key):
        a, b = historical[key], future[key]
        if isinstance(a, pd.Series) and not a.index.equals(b.index):
            raise ValueError("Align the paired runs first.")
        if key == "k":
            a, b = abs(a), abs(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.log(b) - np.log(a)
        if isinstance(value, pd.Series):
            return value.where((a > 0) & (b > 0))
        return value if a > 0 and b > 0 else np.nan

    terms = dict(gradient=change("Gq"), stability=-change("Ms"),
                 adjustment=-change("tau_c"), scale=-2 * change("k"))
    predicted, measured = sum(terms.values()), change("speed")
    return dict(**terms, predicted=predicted, measured=measured, residual=measured - predicted)


def archive(directory, products, rows, settings, *, engine=None):
    """Write named xarray products (.nc), run metrics and versioned JSON settings.

    Supply a distinct directory per analysis and JSON-compatible parameter
    choices (including periods, filters, masks, preprocessing and input IDs).
    Set engine to an installed xarray NetCDF backend or use its default.
    """
    path = Path(directory)
    config = json.dumps({"schema_version": 1, "settings": settings}, indent=2, allow_nan=False)
    frame = metric_table(rows)
    path.mkdir(parents=True, exist_ok=True)
    for name, product in products.items():
        if isinstance(product, xr.DataArray) and product.name is None:
            product = product.rename(name)
        product.to_netcdf(path / f"{name}.nc", engine=engine)
    frame.to_csv(path / "metrics.csv", index=False)
    (path / "settings.json").write_text(config + "\n", encoding="utf-8")
