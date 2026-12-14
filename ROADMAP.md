# Roadmap

## Next: Slow component tab

The current cardiac-drift model lets `H_inf` grow as `beta * t`, independent of
pace. A physiologically better picture has two time scales: a fast heart-rate
response (`tau` ≈ 0.5 min) and a slow drift state (`tau_d` ≈ 30 min) whose
forcing depends on intensity. The new tab adds that slow state and supersedes
the unbounded `beta * t` drift for long or variable-pace runs, while the
existing Cardiac drift tab stays as the simpler limit.

*Status: implemented — model core, tab (steady/intervals/data), fitting and
the `--model slow` CLI with pooled support, plus the HRmax cap,
reserve-scaled drift, excess-beat units and per-run resting-HR anchors in the
CLI. Verified in the dev server and the static/Pyodide build.*

### Model

Two coupled linear states, evaluated in SI units internally:

```
dH/dt = (A + D - H) / tau
dD/dt = b_eff(v) - D / tau_d
A        = min(H_max, H_rest + k_linear * v)
b_eff(v) = b(v)                                  if A_raw <= onset*H_max
         = b(v) * (H_max - A_raw)/(H_max - onset*H_max) otherwise
onset    = 0.92
b(v)     = b_slope * max(0, v - v0)
```

- `H` is heart rate (bpm), `D` the drift offset (bpm).
- `v = 60 / pace` is speed in km/h; `b` is a drift rate in bpm/min.
- Sidebar units: `tau`, `tau_d` in min; `k_linear` in bpm per km/h;
  `b_slope` in bpm/min per km/h; `v0` in km/h.

Behaviour:

- `b_slope = 0` reproduces the pace-driven model exactly.
- `v0 = 0` gives drift proportional to speed; `v0 > 0` gates drift to paces
  faster than the threshold ("no drift at easy pace").
- At constant pace the drift saturates at `b(v) * tau_d` instead of growing
  without bound.
- In intervals the drift builds only during work and decays with `tau_d`
  during recovery — something `beta * t` cannot express.
- `tau_d -> ∞` is the current linear drift model; the old tab remains the
  pedagogical comparison.
- The pace asymptote is capped at `H_max`; above 92 % of `H_max` the drift
  rate is scaled down and vanishes at the ceiling. Below that threshold the
  drift is unchanged, so the fit and the plotted model agree on all fitted
  samples.
- `k_linear` is reported as bpm per km/h and as metres per excess heartbeat.

Per segment (constant `v`), with `A = min(H_max, H_rest + k_linear * v)`,
`E = b_eff(v) * tau_d`, `a = exp(-dt/tau)`, `ad = exp(-dt/tau_d)` and
`c = tau_d / (tau_d - tau) * (ad - a)`:

```
D' = ad * D + (1 - ad) * E
H' = a * H + c * D + (1 - a) * A + (1 - a - c) * E
```

Guard the `tau ≈ tau_d` case. The same recurrence returns both `H(t)` and
`D(t)` for plotting the drifting asymptote `A + D(t)`.

### App

- Tab label **Slow component**, placed after Cardiac drift; the existing tabs
  are unchanged. The shared parameters (`H_start`, `H_rest`, `k_linear`,
  `tau`, `pace`, `T_end`) keep working across tabs.
- Run type: Steady / Intervals / Data, mirroring the drift tab.
- New parameters and defaults: `tau_d = 30` min, `b_slope = 0.1`,
  `v0 = 10` km/h.
- Sidebar per mode: Runner (`H_start`, `H_rest`), Pace and duration,
  Dynamics (`tau`, `tau_d`), Slow drift (`b_slope`, `v0`),
  Pace to heart rate (`k_linear`, `H_max`), and the Data group in data mode
  (upload, status, GAP toggle, RMSE/MAE/bias, fit button).
- Plot: `H(t)` solid, drifting asymptote `H_rest + k_linear * v + D(t)`
  dashed; pace on the right axis for intervals/data; work blocks shaded;
  cumulative distance on the top axis. Optionally show `D(t)` as a faint
  third trace.
- Data mode uses the shared uploaded run, the recorded/GAP pace choice and
  the existing error line.

### Fitting

- For fixed `tau_d` and `v0` the model is linear in `H_rest`, `k_linear` and
  `b_slope` at fixed `tau`, so the existing bounded least-squares solve and
  the 1-D search over `tau` apply directly (four bases: start, rest, `k`,
  slow drift). Cost is comparable to the current drift fit.
- Single-run fits estimate `H_rest`, `k_linear`, `tau`, `b_slope` and hold
  `tau_d`, `v0` at their sidebar values. Fitting all five is not identifiable
  on runs shorter than ~2 h.
- Samples with observed HR above `0.92 * H_max` are excluded from the fit;
  the cap is applied to simulations and plots. `H_max` defaults to 190 and is
  set with the shared sidebar field or `--h-max`.
- CLI: extend `--model` with `slow`, add `--tau-d MIN` and `--v0 KMH`,
  support `--fix b_slope=...`, and allow pooled fits. The per-run CSV gains a
  `b_slope` column (0 for the other models).
- With long runs available, a later step can estimate `tau_d` (pooled) and
  `v0` (pooled, 1-D search); no single-run estimate.

### Files

- `models.py`: `simulate_slow(...)` returning `(t, H, D)`; constant-pace
  closed form for the steady plot; limit/recovery tests.
- `parameters.py`: `tau_d`, `b_slope`, `v0` specs.
- `app.py`: tab, panel, mode selector, visibility/note handlers, three
  drawers, fit handler, data group.
- `fitting.py`: slow-state basis, `b_slope` coefficient and bounds,
  `model="slow"` in single and pooled fits; extend `FitResult`.
- `cli.py`: `--model slow`, `--tau-d`, `--v0`, `b_slope` column and fixes.
- `README.md`: model equations, tab description, CLI flags.

### Phases

1. **Model core** — `simulate_slow`, steady closed form, tests: `b=0`
   matches the pace model; drift saturates at `b * tau_d`; recovery decays
   with `tau_d`; `tau ≈ tau_d` guard.
2. **Steady tab** — new tab and panel, sidebar parameters, steady plot,
   visibility handlers. Other tabs unaffected.
3. **Intervals and data** — pace profile, work shading, distance axis,
   drift asymptote, data upload, GAP, error line.
4. **Fitting** — fit button, status text, CLI `--model slow`, pooled
   support, `b_slope` column.
5. **Docs and verification** — README, tests, dev-server and static/Pyodide
   checks.

### Units and anchors

- `k_linear` is reported both as bpm per km/h and as metres per excess
  heartbeat: `d = 16.667 / k_linear`, or `60 * k_linear` excess beats per km.
  The app shows the derived value after a fit and the CLI writes
  `m_per_excess_beat` and `excess_beats_per_km`.
- Per-run resting-HR measurements can anchor single-run fits with
  `--h-rest-file file,h_rest` in the CLI. Pooled fits still share one
  `H_rest`; a per-run anchor in pooled mode is a later step.

### Data caveat

The current 67 runs are 12–75 min long (longest 75 min, next 66/63/61/58).
`tau_d` is therefore a modelling choice, not a measured quantity: the tab
will show saturation, but the data cannot pin it. Two or three steady runs
of 2–3 h at normal easy pace would make `tau_d` identifiable in the pooled
CLI fit. The deleted 8.9 h / 17.8 h activities were walking-heavy and are a
weaker substitute.

### Decisions

- Gated drift `b_slope * max(0, v - v0)` with `v0` on the slider; `v0 = 0`
  gives the proportional variant. The data slightly favours a threshold near
  9–10 km/h but cannot distinguish the forms strongly, so the slider carries
  the comparison.
- `tau_d = 30` min default; `v0 = 10` km/h default.
- Tab name **Slow component**.
- Keep Cardiac drift as the unbounded `beta * t` comparison.

### Later, not now

- Pooled estimation of `tau_d` and `v0` with long runs.
- Temperature as a drift covariate (`b` depends on heat as well as pace).
- Hierarchical fits with per-run intercepts: the quick check showed per-run
  intercepts cut pooled RMSE from 9.75 to 7.46 bpm, so between-run variation
  currently dominates the pooled error.
