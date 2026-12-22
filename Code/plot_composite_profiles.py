"""Create matched per-run figures and document the composite criteria."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np

from Code.composite_profiles import BANDS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, RUN_KEYS, THRESHOLD

INK = "#112e3d"
MUTED = "#425a65"
TEAL = "#007c78"
RUST = "#b64b27"
PAPER = "#faf9f5"
RULE = "#d0dcd9"
PRESSURES = [100, 250, 500, 700, 850, 1000]
CMAP = matplotlib.colormaps["RdBu"].with_extremes(bad="#e8eded")
COLORS = {"MJO": TEAL, "Kelvin": RUST}
LABELS = {"MJO": "MJO-scale  ·  November–April", "Kelvin": "Kelvin  ·  all months"}
PROFILE_COLORS = (TEAL, INK, RUST)


def text(fig, x, y, value, size=13, color=INK, bold=False, align="left"):
    fig.text(x / 960, 1 - y / 540, value, fontsize=size, color=color, ha=align,
             va="top", fontweight="bold" if bold else "normal")


def rule(fig, y):
    fig.add_artist(plt.Line2D([42 / 960, 918 / 960], [1 - y / 540] * 2,
                              color=RULE, linewidth=.85, transform=fig.transFigure))


def page(title, section, subtitle):
    fig = plt.figure(figsize=(960 / 72, 540 / 72), facecolor=PAPER)
    text(fig, 42, 24, section.upper(), 10.7, TEAL, True)
    text(fig, 918, 24, "CMIP6   /   HUMIDITY EVENT COMPOSITES", 10.7, MUTED, True, "right")
    text(fig, 40, 47, title, 30, INK, True)
    text(fig, 43, 89, subtitle, 14, MUTED)
    return fig


def axis(fig, x, y, w, h):
    return fig.add_axes([x / 960, 1 - (y + h) / 540, w / 960, h / 540])


def finish(pdf, fig, number, note):
    rule(fig, 497)
    text(fig, 42, 510, note, 10.7, MUTED)
    text(fig, 918, 509, f"{number:02d}", 11.5, TEAL, True, "right")
    pdf.savefig(fig, facecolor=PAPER)
    plt.close(fig)


def profile_axis(ax, limit):
    ax.set(xlim=(-limit, limit), ylim=(1030, 70), xlabel="Specific humidity anomaly (g/kg)")
    ax.set_yticks(PRESSURES)
    ax.set_ylabel("Pressure (hPa)")
    ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    ax.grid(axis="y", color=RULE, lw=.6)
    ax.axvline(0, color="#94a9ae", lw=.9)


def profile_rows(frame, lag):
    levels = frame.loc[frame.lag_days.eq(lag)].set_index("pressure_pa")
    return levels.reindex(np.array(PRESSURES) * 100)


def reporting_levels(frame):
    """Match nominal Pa levels despite small roundoff in native coordinates."""
    pressure = frame.pressure_pa.to_numpy()
    rounded = np.round(pressure)
    nominal = np.where(np.abs(pressure - rounded) < .001, rounded, pressure)
    rows = frame.assign(pressure_pa=nominal)
    return rows.loc[rows.pressure_pa.isin(np.array(PRESSURES) * 100)]


def axis_limit(values, step):
    return max(step, step * np.ceil(np.nanmax(np.abs(values)) / step))


def overview(pdf, runs, data, event_counts, limit):
    period = f"{runs.start.min()[:4]}–{runs.end.max()[:4]}"
    fig = page("Specific humidity around rainfall peaks", "Overview",
               f"{runs.model.nunique()} CMIP6 models  ·  {period}  ·  85–95°E, 10°S–10°N response box")
    for x, mode in zip((89, 544), BANDS):
        ax = axis(fig, x, 179, 341, 227)
        profile_axis(ax, limit)
        selected = data.loc[data.wave.eq(mode) & data.lag_days.eq(0)]
        curves = selected.pivot(index="pressure_pa", columns=RUN_KEYS, values="hus_anomaly_g_kg")
        curves = curves.reindex(np.array(PRESSURES) * 100)
        for curve in curves:
            ax.plot(curves[curve], PRESSURES, color=COLORS[mode], alpha=.28, lw=1.05)
        ax.plot(curves.median(axis=1), PRESSURES, "o-", color=COLORS[mode], lw=2.55, ms=4.5)
        counts = event_counts.xs(mode, level="wave")
        text(fig, x, 132, LABELS[mode], 17, COLORS[mode], True)
        text(fig, x, 155, f"{counts.min()}–{counts.max()} events per run", 11.3, MUTED)
    text(fig, 43, 459, "Day 0 is the filtered rainfall peak. Thin lines show individual runs. Bold lines show the median across runs.", 12.4)
    finish(pdf, fig, 1, "Both panels use the same horizontal scale. Each pressure level uses the runs with valid humidity there.")


def method_page(pdf):
    fig = page("Which rainfall peaks count as events", "Event selection",
               "Both indices use rainfall averaged over 85–95°E and 5°S–5°N.")
    for x, mode, lines in [
        (43, "MJO", ["20–100 day time-filtered rainfall", "November–April reference dates",
                     "Minimum spacing of 30 days", "Composite lags from −30 to +30 days"]),
        (514, "Kelvin", ["Kelvin wavenumber–frequency filtered rainfall", "Reference dates from all months",
                        "Minimum spacing of 7 days", "Composite lags from −10 to +10 days"]),
    ]:
        text(fig, x, 129, "MJO-scale" if mode == "MJO" else mode, 18, COLORS[mode], True)
        for row, line in enumerate(lines):
            text(fig, x, 162 + 20 * row, line, 13.5)
    for y, title, lines in [
        (261, "Select peaks", ["Use local maxima at least 1 standard deviation above each model’s reference-month mean.",
                              "Keep stronger nearby peaks first. Retain eligible dates with a complete lag window."]),
        (332, "Composite the humidity", ["Area-average specific humidity at each native pressure over 85–95°E, 10°S–10°N.",
                                        "Remove the mean and three annual harmonics. Average the anomalies across events."]),
        (402, "Quantify sampling uncertainty", ["The shaded day-zero interval uses 1,000 event bootstrap resamples.",
                                             "The event list and full pointwise intervals accompany the report."]),
    ]:
        rule(fig, y - 11)
        text(fig, 43, y, title, 15, TEAL, True)
        for row, line in enumerate(lines):
            text(fig, 43, y + 22 + 17 * row, line, 13)
    finish(pdf, fig, 2, "The indices identify local rainfall events. Humidity anomalies describe the total response.")


def run_page(pdf, number, identity, data, event_counts, coverage, map_limit, profile_limit):
    fig = page(identity[0], "Per-model vertical profiles",
               f"{identity[1]}  ·  {identity[2]}  ·  Specific humidity at 85–95°E, 10°S–10°N")
    for x, (mode, band) in zip((85, 541), BANDS.items()):
        frame = data.loc[data.wave.eq(mode)]
        text(fig, x, 121, LABELS[mode], 16, COLORS[mode], True)
        text(fig, x + 341, 123, f"{event_counts[(*identity, mode)]} events", 11.3, MUTED, True, "right")
        matrix = frame.pivot(index="pressure_pa", columns="lag_days", values="hus_anomaly_g_kg")
        matrix = matrix.reindex(np.array(PRESSURES) * 100)
        pressure_rows = np.arange(len(PRESSURES))
        top = axis(fig, x, 149, 341, 121)
        image = top.pcolormesh(matrix.columns, pressure_rows, matrix, cmap=CMAP,
                               vmin=-map_limit, vmax=map_limit, shading="nearest")
        top.set_yticks(pressure_rows, PRESSURES)
        top.set(ylim=(len(PRESSURES)-.5, -.5), ylabel="Pressure (hPa)", xlabel="Lag (days)")
        ticks = np.linspace(-band.window_days, band.window_days, 7 if mode == "MJO" else 5)
        top.set_xticks(ticks)
        top.axvline(0, color=INK, lw=.85, ls=(0, (3, 2)))
        lag_values = (-band.profile_lag, 0, band.profile_lag)
        lower = axis(fig, x, 356, 341, 94)
        profile_axis(lower, profile_limit)
        lower.tick_params(labelsize=9)
        zero = profile_rows(frame, 0)
        lower.fill_betweenx(PRESSURES, zero.lower_95_g_kg, zero.upper_95_g_kg,
                            color="#d1e3e5", linewidth=0)
        for index, (lag, color) in enumerate(zip(lag_values, PROFILE_COLORS)):
            profile = profile_rows(frame, lag)
            lower.plot(profile.hus_anomaly_g_kg, PRESSURES, "o-", lw=1.85, ms=3.0, color=color)
            text(fig, x + 111 * index, 337, f"Day {lag:+d}".replace("-", "−") if lag else "Day 0",
                 11.5, color, True)
    bar = axis(fig, 345, 309, 270, 6)
    fig.colorbar(image, cax=bar, orientation="horizontal", ticks=[-map_limit, 0, map_limit])
    bar.tick_params(labelsize=8, pad=2)
    text(fig, 330, 306, "Humidity anomaly (g/kg)", 9.8, MUTED, True, "right")
    bottom = coverage.loc[coverage.pressure_pa.eq(100000), "valid_area_fraction"]
    if not bottom.empty and bottom.iloc[0] < .999:
        retained = bottom.iloc[0]
        note = (f"1000 hPa uses {100 * retained:.1f}% of the response box."
                if retained > 0 else "1000 hPa is unavailable in the response box.")
        text(fig, 43, 481, note, 10.6, MUTED)
    finish(pdf, fig, number, "Top panels show all lags. Day 0 shading in the profiles shows the 95% pointwise event bootstrap interval.")


def write_criteria(path: Path, runs, event_counts):
    first = runs.start.min()
    last = runs.end.max()
    counts = event_counts.unstack("wave").reindex(columns=list(BANDS))
    rows = ["| Model | Experiment | Member | MJO-scale | Kelvin |", "| --- | --- | --- | ---: | ---: |"]
    rows.extend(f"| {model} | {experiment} | {member} | {int(row.MJO)} | {int(row.Kelvin)} |"
                for (model, experiment, member), row in counts.iterrows())
    counts_table = "\n".join(rows)
    document = f"""# Vertical humidity composites and event selection

The report uses model-native daily records from {first} through {last}. It reuses the
saved rainfall indices in each run directory and reads the corresponding daily specific
humidity (hus) files listed in the run metadata.

| Selection | MJO-scale rainfall | Kelvin rainfall |
| --- | --- | --- |
| Rainfall reference box | 85–95°E, 5°S–5°N | 85–95°E, 5°S–5°N |
| Filter | 20–100 day time-only bandpass | Kelvin wavenumber–frequency mask with zonal wavenumbers 2–14, periods 3–20 days and equivalent depths 8–90 m |
| Reference dates | November through April | All months |
| Minimum peak spacing | {BANDS["MJO"].spacing_days} days | {BANDS["Kelvin"].spacing_days} days |
| Composite window | ±{BANDS["MJO"].window_days} days | ±{BANDS["Kelvin"].window_days} days |
| Lags shown as profiles | −10, 0 and +10 days | −3, 0 and +3 days |

## Event selection

1. Standardize each model's saved index using the mean and population standard
   deviation of the eligible reference months on its edge-trimmed record. The
   1995–2014 historical batch dropped the first and last 100 days when filtering.
2. Find local maxima on the continuous standardized index at or above **+{THRESHOLD:.1f}
   standard deviation**. When maxima are closer than the minimum spacing, the
   peak finder gives priority to the taller peak.
3. Keep peaks whose dates fall in the eligible months and whose full lag windows
   fit inside the available index record. The month check applies to the peak
   date only. Peaks just outside the eligible months can affect spacing near a
   seasonal boundary. Day 0 is the peak date and positive lags follow it.

The MJO-scale index identifies local intraseasonal rainfall events. It uses the
local 20–100 day rainfall method in §2.2 of the workshop protocol. The observed
OLR EOF index described separately in §2.3 requires observational inputs.

## Humidity composite and uncertainty

- Use native pressure levels and average humidity over **85–95°E, 10°S–10°N** with
  model cell areas when supplied or cosine-latitude weights otherwise.
- At each pressure, keep a fixed set of cells with finite humidity on every
  day. Apply the surface-pressure mask when surface pressure is supplied.
  The historical batch supplies rainfall and specific humidity, so its near-surface
  mask depends on the humidity archive's missing values. A level with no valid
  cells appears blank. The coverage table gives the retained fraction of the box.
- Remove a fitted mean and three annual harmonics from the area-mean series.
  Keep the trend and use the resulting unfiltered anomalies in g/kg. Average
  those anomalies at each lag with one equal weight per event. The figures
  display native levels between 100 and 1000 hPa. The profile table includes all levels.
- Use {BOOTSTRAP_DRAWS:,} resamples of events with replacement, seed {BOOTSTRAP_SEED},
  and the central 95% percentile interval at each lag and pressure. Adjacent
  lag windows can overlap. The intervals describe event sampling and are
  pointwise. They exclude adjustments for dependence between events or for multiple
  comparisons. The day-zero medians in the overview give the same weight to each run.
- The two wave samples have different seasons, event spacing and lag windows.
  Peak amplitudes are in physical humidity units and event thresholds scale
  with each model's own rainfall index variability.

## Selected events by run

{counts_table}

The [event catalog](events.csv) records native-calendar peak dates, standardized
heights and filtered rainfall amplitudes. The [profile table](profiles.csv) contains
composite means and intervals by pressure and lag. The [coverage table](coverage.csv)
records the fixed spatial support for each model and pressure.
"""
    path.write_text(document, encoding="utf-8")


def write_report(output, runs, profiles, events, coverage):
    """Write a methods page and one matched pair of lag plots per run."""
    counts = events.groupby(RUN_KEYS + ["wave"]).size()
    write_criteria(output / "event_selection.md", runs, counts)
    troposphere = reporting_levels(profiles)
    pressure_coverage = reporting_levels(coverage).set_index(RUN_KEYS)
    bound = axis_limit(troposphere.hus_anomaly_g_kg, .2)
    limits_at_peak = troposphere.loc[troposphere.lag_days.eq(0), ["lower_95_g_kg", "upper_95_g_kg"]]
    profile_bound = max(bound, axis_limit(limits_at_peak.to_numpy(), .2))
    style = {"font.family": "Liberation Sans", "pdf.fonttype": 42, "font.size": 10,
             "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": RULE,
             "axes.facecolor": PAPER, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED}
    with plt.rc_context(style), PdfPages(
        output / "Vertical_Profile_Composites.pdf", metadata={"Title": "CMIP6 vertical humidity event composites"}
    ) as pdf:
        overview(pdf, runs, troposphere, counts, profile_bound)
        method_page(pdf)
        for number, (identity, frame) in enumerate(profiles.groupby(RUN_KEYS), 3):
            support = pressure_coverage.loc[[identity]]
            run_page(pdf, number, identity, reporting_levels(frame), counts, support, bound, profile_bound)
