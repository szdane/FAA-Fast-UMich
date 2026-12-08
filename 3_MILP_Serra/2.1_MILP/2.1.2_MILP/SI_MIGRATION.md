# Debug model: units and SI migration

Both `main_v15.py` here and `8_Deliverable_Kuang/main_v15.py` use local east/north
coordinates in metres from DTW (42.2125, -83.3534), altitude in metres MSL, and
time in seconds. Their geographic projection uses OpenAP distance and bearing.

| Quantity | Existing debug script | main_v15 / new SI script |
| --- | --- | --- |
| Horizontal positions | x = latitude degrees, y = longitude degrees | x = east metres, y = north metres |
| Altitude | feet | metres |
| Time step | 300 seconds | main_v15: 400 seconds; SI debug: 300 seconds |
| Horizontal separation | 500 / 6076.12 = 0.082289… **NM**, applied to degrees | 500 ft = **152.4 m** |
| Vertical separation | 100 ft | **30.48 m** |
| Vertical speed limit | 1000/60 ft/s | **5.08 m/s** |
| Horizontal speed limits | 0.14/60 deg latitude/s; 0.072/60 deg longitude/s | main_v15: 300 m/s per axis; SI debug: approximately 259.455 m/s north, 98.829 m/s east |
| Per-step displacement | degree differences / feet | metres (not m/s; divide by dt for speed) |

The SI debug version approximates the original component speed limits at DTW's
reference latitude. This preserves their intent; projection curvature means it
is not an exact transformation of the original latitude/longitude constraints.
It does not adopt main_v15's 300 m/s limit, timestep, or flight selection.

## What was wrong

1. A nautical-mile separation cannot be compared with latitude/longitude degree
   differences. Also, a degree of longitude and a degree of latitude have
   different physical lengths. The old 0.082289 degree threshold corresponds
   to roughly 9.15 km north/south or 6.78 km east/west near DTW, instead of 152.4 m.
2. The distance objective added degree changes to vertical changes in NM.
   The new objective measures all three axes in metres and divides by 1852,
   retaining the original CT/CF per-step cost. The horizontal/vertical tradeoff
   changes deliberately; old objective values and optimal paths are not directly
   comparable.
3. One BIG_M was used in linear coordinate inequalities and squared-distance
   inequalities. Those need different units (length versus length squared),
   independently derived valid bounds, and adequate scaling.
4. With M=100000 and default integrality tolerance 1e-5, the product M*tolerance
   is 1. That is a useful warning scale relative to a 0.082289 threshold,
   not evidence that a particular returned solution has that violation.
5. Explicit slopes can become very large near horizontal/vertical segments.
   Changing degrees to metres alone does not fix that.

The existing inputs indicate **500 ft horizontal and 100 ft vertical**, which
the migration retains. These are the code's configured values, not a claim
about operational separation requirements.

## Files and behavior

- `milp_multiple_Debug_SI.py`: runnable migration. Converts entry coordinates,
  STAR fixes, and CWAM weather bounds before applying SI constraints. Weather
  is enabled by default; `--no-weather` disables it. The existing inactive
  fuel calculations are omitted.
- `5_Weather/cwam_milp.py` (repository path):
  shared CWAM loading, segment exclusion, projection envelopes, and plots used
  by both debug scripts. Importing helpers never downloads weather or solves.
- `capsule_geometry_si.py`: bounded unit direction vectors replace scalar slopes;
  linear indicators gate distances/projections in metres. Quadratic equalities
  define nonlinear quantities before indicator constraints are applied. There
  is no explicit separation BIG_M; Gurobi may reformulate indicators internally.
- `test_capsule_geometry_si.py`: direction, strip, endpoint, stationary,
  disabled-branch, octagon diagonal, and projection round-trip checks.

The octagonal waypoint clearance is retained. Vertical separation is split
into two linear indicator branches instead of a squared-distance inequality.
Position bounds follow from entry position, elapsed time, and component speed
limits. Entry `is_end` flags are fixed to zero in both current debug scripts;
unconstrained flags could bypass aircraft separation at entry. Arrival still
bypasses aircraft separation as in the original. Weather constraints remain
active at the terminal positions through the horizon.

This is a **nonconvex MIQCP**, despite the MILP filename. Indicators can improve
numerical behavior but do not guarantee faster solving. A unit-consistent model
can still be slow or infeasible. No original numerical failure was reproduced.

The two directional capsule tests remain alternatives (OR), following the
original formulation. They do **not** establish continuous-time separation of
both moving aircraft between waypoints; neither would simply requiring both
capsule tests. That requires a separate relative-motion formulation/check.

## Run

From this directory, using Python with `gurobipy`, `numpy`, `pandas`, and `openap`:

```sh
python3 -m unittest test_capsule_geometry_si.py
python3 milp_multiple_Debug_SI.py --no-weather --build-only
python3 milp_multiple_Debug_SI.py --no-weather --time-limit 60
```

Input/output paths are anchored to the script directory. Output is
`../../2.3_Outputs_and_Results/test_si.csv`, leaving `test.csv` intact. It includes
the original lat/lon/alt_ft column convention plus x_m/y_m/z_m columns. Time is
seconds from the earliest selected entry; the epoch is printed.

The default first two flights and 48000-second horizon match the debug script.
For a shorter experiment, explicitly use `--horizon-seconds 1800`; the model
still extends through the latest selected recorded exit. Reducing the horizon
changes the feasible problem. A time limit may return a feasible incumbent
without proving optimality; inspect the solver status, gap, and quality report.

## Weather integration and feature parity

With the weather dependencies installed (see repository `requirements.txt`
in addition to `3_MILP_Serra/requirements_experiments.txt`), replay weather and
save the route overview and animation:

```sh
python3 milp_multiple_Debug_SI.py --shape square --horizon-minutes 60 \
  --weather-start 2026-09-03T19:00:00Z --time-limit 300 --plot
```

The CLI downloads CWAM through the actual rounded model horizon, across UTC
midnight when necessary. Naive flight timestamps are assumed UTC. The loader
unions blocked cells across evaluated flight levels, so aircraft cannot climb
over blocked cells. Missing snapshots or levels stop the run. Each trajectory
segment is split at snapshot boundaries and each portion must remain on one
exterior side of every blocked box, including terminal holding positions.

Geographic cells become conservative east/north bounding boxes in the same
OpenAP projection as the trajectories. All four curved edges are sampled with
surface spacing at most 20 m, then padded by half that spacing times an upper
bound on projection stretch. Coordinate extrema occur on the projected cell
boundary; the padding covers positions between edge samples. A further
`WEATHER_EPS_M = 10` metre clearance applies to each exclusion. This adds some
conservatism relative to geographic cells; corners alone would miss curved-edge
extrema. Cells outside the local projection hemisphere are rejected.

`--plot` writes metre-coordinate `trajectories.png` and
`weather_trajectories.gif`, showing the actual projected exclusion boxes and
the projected CWAM TRACON hull. `weather_frames.json` records the constrained
boxes and timestamps. Summaries and weather-enabled warm starts include a
scenario fingerprint, preventing a start from a different replay/configuration
from being accepted. Existing no-weather start metadata remains compatible.
`build_model` remains an offline builder for programmatic callers; call
`add_weather_to_model` explicitly to attach CWAM. `--build-only` includes weather
unless `--no-weather` is supplied. Experiment runners continue to pass
`--no-weather` explicitly.

| Feature | SI status compared with geographic debug |
| --- | --- |
| CWAM loading, replay, full-horizon segment exclusion, PNG/GIF | Supported |
| STAR selection and altitude windows, entry timing, component speed limits | Supported; coordinates, altitude and speed limits converted to SI |
| Capsule shapes, discrete square refinement, warm starts and fixed trajectories | Supported |
| Time and distance objective | Supported; all distance axes now use consistent physical units |
| Fuel/emissions and glide-ratio costs | Not implemented; these are also inactive/commented out in geographic debug |
| Continuous-time aircraft separation | Square modes provide numerical interval validation; capsule constraints alone do not guarantee it |
| Altitude-dependent weather avoidance | Neither debug version supports it; weather is excluded horizontally at every altitude |

The SI formulation intentionally replaces scalar slopes and explicit large-M
separation constraints with bounded direction vectors and indicators. Unused
fuel/speed auxiliaries and the original climb-sign bookkeeping are not copied;
they do not contribute an active fuel or glide objective in the original.

Offline SI weather and CLI regression checks (mock CWAM, working Gurobi license):

```sh
python3 -m unittest test_si_weather.py -v
```

## Initial migration verification (without weather)

- Five test methods passed, including 60 moving-direction/endpoint probes,
  nine stationary shape probes, two disabled branches, diagonal octagon checks,
  and geographic projection round trips.
- Default two-flight model construction passed: 12536 variables, 1920 quadratic
  constraints, 9298 general constraints. Reported linear matrix coefficients
  range from 1 to about 8e4; quadratic coefficients are 1 in magnitude.
- Small models solved: a stationary single flight at its STAR fix is feasible;
  two aircraft entering at the same position and altitude are infeasible.
- A 15-second solve of the default two-flight model returned a feasible incumbent
  with maximum reported constraint violation about **1.69e-9**, zero reported
  bound/integrality violation, and a **48.8% optimality gap**. CSV export to a
  temporary file passed. This demonstrates a feasible solve, not optimality
  or a performance improvement over the original. The 48000-second horizon
  gives broad reachable bounds.

Gurobi's guidance explains the interaction between large M and integrality
tolerance, and the tradeoffs of indicators:
https://docs.gurobi.com/projects/optimizer/en/current/concepts/numericguide/tolerances_scaling.html


## Automatic capsule warm starts

The SI CLI can create its own start without a path or a separate runner:

```sh
python3 milp_multiple_Debug_SI.py --shape square --warm-start --no-weather \
  --warm-start-time-limit 60 --time-limit 300
```

Omit `--no-weather` to use CWAM, optionally with `--weather-start`. The
preliminary discrete model uses the same flights, time grid, STAR choices,
limits, objective, and already loaded weather frames as the capsule model.
It refines aircraft conflicts and saves only an incumbent that passes full
interval validation. The capsule model then loads those shared variables.
Generating a valid start does not establish that Gurobi can complete the
capsule auxiliary variables; inspect the capsule solver log for start acceptance.

Bare `--warm-start` stores the result at
`<output directory>/warm_starts/<settings hash>/start.json`. Matching cached
starts are reused; changes to flight inputs, time grid, STAR configuration,
clearances or weather get a different cache entry. The resolved path is printed
and recorded in `summary.json`. The preliminary solve has its own
`--warm-start-time-limit` (60 s by default), additional to the capsule
`--time-limit`. Its log and validation summary are kept beside the start in
`start_generation/`; capsule solve timing excludes this preparation stage.

`--warm-start some/path/start.json` also generates the file if it is missing.
An existing incompatible file is rejected without overwriting it. Older
degree-based files cannot be used as SI starts. If the preliminary solve has no
validated incumbent, no start is saved and the CLI reports that it is continuing
the capsule solve without a start. `--fix-trajectory` instead stops, because it
requires a validated trajectory. `--build-only` never runs the preliminary solve.
Warm starts continue to require capsule mode and `--shape square`.

## SI comparison and warm-start runners

`run_square_experiments.py` and `run_capsule_warm_start.py` now both use this SI
model. The comparison supplies `--shape square`; both the capsule and discrete
methods use 152.4 m horizontal / 30.48 m vertical clearance, identical SI
bounds, speed limits, STAR choices and objective. Discrete models omit capsule
direction geometry and have no quadratic constraints. Full-interval numerical
validation and witness-time refinement operate on metre coordinates.

The SI CLI also accepts `--separation-mode`, `--shape`, `--horizon-minutes`,
`--output-dir`, `--seed`, `--threads`, `--export-warm-start`, `--warm-start`,
and `--fix-trajectory`. Existing `build_model` callers retain the original return
format; the experiment driver requests additional arrival/fix context explicitly.
SI JSON summaries identify the units and formulation, and warm starts validate
metadata to prevent loading degree-based trajectories. See
`SQUARE_EXPERIMENTS.md` for commands. Historical experiment reports are retained;
new default output folders are under `square_experiments/si/`.
