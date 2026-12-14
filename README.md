# the-running-model

Interactive models of endurance/running performance, built as an
[ngapp](https://pypi.org/project/ngapp/) app with Plotly.

## Run

```bash
uv run the-running-model            # local dev server
uv run python -m the_running_model  # same thing via the module
```

Build the static site (as the GitHub Pages workflow does):

```bash
uv run python -m ngapp.cli.build_website -a the_running_model.appconfig
```

## Layout

- `src/the_running_model/app.py` — the app (`TheRunningModel`), tabs and plots
- `src/the_running_model/cli.py` — batch fitting command (`the-running-model fit`)
- `src/the_running_model/models.py` — model equations in SI units
- `src/the_running_model/fitting.py` — NumPy least-squares fitting for Data modes
- `src/the_running_model/parameters.py` — shared parameter state and sidebar metadata
- `src/the_running_model/data.py` — loading steady-state and run data (CSV or FIT)
- `src/the_running_model/sessions.py` — predefined interval session
- `src/the_running_model/richtext.py` — `RichText` component rendering `$...$` / `$$...$$` math via KaTeX
- `src/the_running_model/appconfig.py` — app metadata used by ngapp
- `examples/steady_state_example.csv` — example steady-state upload
- `examples/run_example.csv` — example real-run upload
- `.github/workflows/deploy.yml` — builds and deploys the static app to GitHub Pages

## The model so far

The app is organised as five tabs with a sidebar that shows only the
parameters relevant to the active model. The underlying values are shared, so
changing `H_start`, `H_rest`, `pace`, `tau` or any other value in one tab is
carried over to the others. `T_end` is the shared time horizon for the steady
models; reduce it (for example to 10 min) to inspect the transient more
closely. The interval session has a fixed 49 min duration.

1. **Steady state** — the equilibrium of the heart-rate ODE,
   `H = H_inf(v)`, plotted on a speed-linear axis with pace labels for a
   linear and a saturating `H_inf(v)` relation. This is the limit `t >> tau`
   of a constant-pace run (or the fast-dynamics limit `tau -> 0`), and the
   right model for steady-state observations.
2. **Free H_inf** — the exponential response
   `H(t) = H_inf - (H_inf - H_start) * exp(-t / tau)` to a freely chosen
   asymptote.
3. **Pace-driven** — the linear response
   `H_inf = min(H_max, H_rest + k_linear * v)`, capped at the maximal heart
   rate. A run-type selector in the sidebar switches
   between a steady run at the sidebar pace, a fixed interval session, and a
   real-world run:
   - **Steady** — constant pace for `T_end`.
   - **Intervals** — 10 min warm-up at 5:30/km, 5 × 5 min at 3:30/km with
     1 min recovery at 6:00/km, and 10 min cool-down at 5:30/km.
   - **Data** — upload a run (CSV or FIT); the model follows the uploaded
     pace profile (recorded or grade-adjusted) and is compared with the
     actual HR.

   The interval and data plots solve the ODE piecewise and show the pace
   profile on the right axis; the interval work blocks are shaded.
4. **Cardiac drift** — `H_inf(t) = H_rest + k_linear * v + beta * t`, with
   the closed-form solution of the linear ODE. The solid curve is `H(t)`,
   the dashed curve is the drifting asymptote. The run-type selector also
   offers **Intervals** and **Data** modes; both apply the drift model to a
   variable pace profile and compare the result with the actual HR in data
   mode.
5. **Slow component** — a slow drift state on top of the linear pace model:
   `dD/dt = b(v) - D / tau_d` with `b(v) = b_slope * max(0, v - v0)`, and
   `dH/dt = (H_rest + k_linear * v + D - H) / tau`. Drift is gated by pace,
   saturates at `b(v) * tau_d` at a constant pace, and builds during work and
   decays during recovery when the recovery pace is below `v0`. The pace term
   is capped at `H_max`, and above 92 % of `H_max` the drift rate is scaled
   down so it vanishes at the ceiling; below that it is unchanged.
   `b_slope = 0` reproduces the pace-driven model and `v0 = 0` makes drift
   proportional to speed. The same Steady, Intervals and Data modes are
   available, and the data mode offers the same fit.

The model is evaluated in SI units (Hz, m/s, s). The inputs and plots use the
units runners think in: bpm, min/km, min and km.

## Comparing with real-world data

**Steady-state data** is uploaded in the steady-state sidebar. Use one
observation per row:

```csv
pace_min_per_km,hr_bpm
6.0,130
5.0,150
```

The points are overlaid on the steady-state plot.

**A real run** is uploaded in the pace-driven, cardiac-drift or slow-component
sidebar after selecting **Data** as the run type. The upload is shared by all
tabs, and a **Load example run** button loads a built-in interval session
without any upload. Three formats are accepted: a simple CSV, a Garmin CSV
export, or a binary FIT file. The bundled example is a plain `time,pace,hr`
CSV (`src/the_running_model/examples/interval_session.csv`) with no location
or device metadata.

Simple format:

```csv
time,pace,hr
0,5.5,50
1,5.5,107
2,5.5,114
```

Garmin-style export:

```text
Duration,Distance,HeartRate,OriginalPace,...
```

The Garmin reader uses `Duration` (seconds), `Distance` (km), `HeartRate`
(bpm) and `OriginalPace` (seconds per km), converting pace to min/km. If
`CalculatedGradeAdjustedPace` is available, a **grade-adjusted pace**
checkbox becomes active; otherwise the recorded pace is used.

FIT files are decoded with [fitdecode](https://pypi.org/project/fitdecode/).
Their `record` messages provide the elapsed time from the timestamps and the
distance, speed, heart rate, altitude and temperature; the `session` message
supplies sport, start time and elapsed/timer time. Recording gaps larger than
`--max-gap-s` are reported as pauses; `--pause-policy compress` removes them
from the time axis. Pace comes from the recorded speed,
falling back to the distance profile. FIT files carry no grade-adjusted pace,
so the app estimates one from the elevation profile: the vertical trace is
smoothed over roughly 20 m and the flat-equivalent speed follows Minetti's
energy-cost polynomial. The estimate is marked as estimated in the plot
legend and is only offered when the file has an elevation profile.

Missing or implausible pace values are interpolated. On upload, `H_start` is
set to the first actual heart rate so the model starts like-for-like. The
model then follows the selected pace profile and is plotted against the
actual HR. The pace profile is shown on the right axis and the distance on
the top axis.

The Data modes also print the model–actual HR error: **RMSE**, **MAE**, and
**bias** (model minus actual). A **Fit parameters** button then minimizes the
L2 residual. For each candidate `tau` the model is linear in `H_rest`,
`k_linear` and the drift term, so the fit uses a bounded linear least-squares
step and a one-dimensional search over `tau`:

- pace-driven Data fits `H_rest`, `k_linear`, and `tau`;
- cardiac-drift Data additionally fits `beta`;
- slow-component Data additionally fits `b_slope`, with `tau_d` and `v0`
  held at their sidebar values;
- `H_start` stays fixed at the run's first measured HR.

Samples above `0.92 * H_max` are excluded from the fit: the linear relation is
not valid at the ceiling. `H_max` also caps the plotted and simulated
asymptote. The slope is reported both as `k_linear` (bpm per km/h) and as
`16.667 / k_linear` metres per excess heartbeat (`60 * k_linear` excess beats
per km); for example `k_linear = 6` is 2.78 m per excess beat.

The slow fit estimates `tau_d` and `v0` only in the pooled command-line fit
once long runs are available; a single run of an hour or less cannot separate
them from the other parameters.

The fit is NumPy-only, so it also runs in the static browser build. It uses a
representative subsample of the run and writes the fitted values back to the
shared sidebar parameters.

For CSV uploads, column names are case/separator insensitive (`pace` and
`hr` work too), and extra columns are ignored. The bundled example files are
synthetic. Uploads stay in the browser; no personal data is written to the
repository.

## Command line

The web app is the interactive front end; the same parser and fitter are
available as a batch command:

```bash
the-running-model fit data/fit/ --model drift --out drift.csv
the-running-model fit runs/*.fit --model pace --fix h_rest=50
the-running-model fit runs/*.fit --model slow --tau-d 30 --v0 10
```

- Paths are FIT files or CSV exports. Directories are searched for `.fit`
  files; add `--recursive` to include subdirectories.
- `--model pace` fits `H_rest`, `k_linear` and `tau`; `--model drift` also
  fits `beta`, and `--model slow` fits `b_slope` with `--tau-d` (minutes) and
  `--v0` (km/h) held at the given values. Drift with `--fix beta=0` is
  exactly the pace model.
- `--h-max BPM` sets the maximal heart rate used for the fit ceiling and the
  asymptote cap (default 190); `--max-hr-fraction F` controls which samples
  enter the fit (default 0.92).
- `--h-rest-file FILE` supplies per-run resting-HR anchors from a CSV with
  `file,h_rest` columns; single-run fits only.
- `--fix NAME=VALUE` holds a parameter fixed (`h_rest`, `k_linear`, `tau`,
  the model's drift coefficient, `h_start`). Fixing `tau` reduces the fit to
  a single linear solve. `h_start` defaults to the first measured heart rate.
- `--metadata-file FILE` supplies per-run anchors as `file,h_rest,h_max`
  (either value optional); per-run `h_rest` is single-run only, per-run
  `h_max` applies in both modes. `--h-rest-file` is an alias.
- `--pause-policy keep|compress` and `--max-gap-s S` handle FIT recording
  gaps; `--crc-check disabled|warn|raise` checks FIT CRCs; `--dedupe` skips
  content-identical files (`sha256`).
- `--gap` uses the estimated grade-adjusted pace when the file has an
  elevation profile.
- Results are written to stdout as CSV when piped and as a table when
  interactive; use `--format csv|table` to choose, or `--out FILE` to write
  a file. Progress and warnings go to stderr, so the output stays clean.
- `--workers N` fits files in parallel and keeps the input order;
  `--strict` stops at the first failure. The exit code is 1 if any run
  failed.

Each CSV row reports the file, model, number of points, duration, distance,
the model parameters (`beta` or `b_slope` depending on the model),
`m_per_excess_beat` and `excess_beats_per_km`, RMSE/MAE/bias, the parameters
that were held fixed, the status and a message.
Parameters use the app's units (bpm, min/km, min, bpm/min, bpm/min per km/h).
A fitted parameter that ends up on a bound is named in the message.

### One parameter set for many runs

By default every file gets its own fit. Add `--pooled` to fit a single
shared `H_rest`, `k_linear`, `tau` and the model's drift coefficient to all
runs at once, minimizing the pooled squared error over every sample. Each
run keeps its own `H_start` (its first measured heart rate, unless
`--fix h_start=...` is given). All other `--fix` options work as usual.

```bash
the-running-model fit runs/ --pooled --model drift \
    --out pooled.csv --per-run-out pooled-per-run.csv
```

The main output is a single row (`scope=pooled`) with the number of runs,
the pooled sample count, duration, distance and pooled RMSE/MAE/bias.
`--per-run-out` writes the usual one-row-per-file table with the shared
parameters applied to each run, which shows which workouts the shared model
explains badly.

Pooled fits are sequential, so `--workers` does not apply. Files that
cannot be read are skipped and reported on stderr; the pooled row then has
`status=partial` and the command exits with status 1.

Run the tests with:

```bash
uv run pytest
```
