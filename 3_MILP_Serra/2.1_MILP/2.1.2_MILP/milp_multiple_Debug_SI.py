"""SI migration of milp_multiple_Debug.py; run with --help for options.

Coordinates: east/north metres from DTW, altitude metres MSL, time seconds.
Uses shared CWAM loading and time-dependent weather exclusion helpers.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from gurobipy import GRB, Model, quicksum

from capsule_geometry_si import build_segment, add_capsule, add_waypoint
from square_validation import add_square_sample

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "5_Weather"))
from cwam_milp import (utc_naive, load_weather_frames, project_weather_frames,
                       add_weather_constraints, plot_weather_results)

FT2M = 0.3048
NM2M = 1852.0
DTW_LAT0, DTW_LON0 = 42.2125, -83.3534
DT = 300.0
SEP_HOR_M = 500.0 * FT2M
SEP_VERT_M = 100.0 * FT2M
VMAX_Z_MPS = (1000.0 / 60.0) * FT2M
CT, CF = 1.0, 1.5
WAYPOINT_SHAPE = "octagon"
WEATHER_EPS_M = 10.0
WEATHER_STEP_MINUTES = 5
WEATHER_AIRPORT = "DTW"
CWAM_OPTIONS = {
    "radius_km": 300,
    "cell_size_km": 16,
    "mask_probability_threshold": 0.6,
    "missing_data_policy": "infeasible",
}

# Geographic STAR source data: degrees and feet, converted before modelling.
STAR_FIXES = {'BONZZ': (41.7483, -82.7972, (21000, 15000)),
 'CRAKN': (41.673, -82.9405, (26000, 12000)),
 'CUUGR': (42.3643, -83.0975, (11000, 10000)),
 'FERRL': (42.4165, -82.6093, (10000, 8000)),
 'GRAYT': (42.915, -83.602, (22000, 17000)),
 'HANBL': (41.7375, -84.1773, (21000, 17000)),
 'HAYLL': (41.9662, -84.2975, (11000, 11000)),
 'HTROD': (42.0278, -83.3442, (12000, 12000)),
 'KKISS': (42.5443, -83.762, (15000, 12000)),
 'KLYNK': (41.8793, -82.9888, (10000, 9000)),
 'LAYKS': (42.8532, -83.5498, (10000, 10000)),
 'LECTR': (41.9183, -84.0217, (10000, 8000)),
 'RKCTY': (42.6869, -83.9603, (13000, 11000)),
 'VCTRZ': (41.9878, -84.067, (15000, 12000))}


def latlon_to_xy(lat, lon):
    # Same projection as main_v15's Functions.utilities._latlon_to_xy.
    import openap
    bearing = np.radians(openap.aero.bearing(DTW_LAT0, DTW_LON0, lat, lon))
    distance = openap.aero.distance(DTW_LAT0, DTW_LON0, lat, lon)
    return distance * np.sin(bearing), distance * np.cos(bearing)


def xy_to_latlon(x, y):
    import openap
    return openap.aero.latlon(DTW_LAT0, DTW_LON0, np.hypot(x, y),
                             np.degrees(np.arctan2(x, y)))


def build_model(flights, dt=DT, horizon_seconds=48000.0, *,
                shape=WAYPOINT_SHAPE, separation_mode="capsule", return_context=False):
    if flights.empty:
        raise ValueError("No flights selected")
    if dt <= 0 or horizon_seconds <= 0:
        raise ValueError("Time step and horizon must be positive")
    if shape not in ("circle", "square", "octagon"):
        raise ValueError("Unknown separation shape")
    if separation_mode not in ("capsule", "discrete-validation"):
        raise ValueError("Unknown separation mode")
    if separation_mode == "discrete-validation" and shape != "square":
        raise ValueError("Discrete validation requires square separation")
    flights = flights.sort_values("entry_rectime").reset_index(drop=True).copy()
    entry = pd.to_datetime(flights.entry_rectime)
    exit_time = pd.to_datetime(flights.exit_rectime)
    epoch = entry.min()
    entry_k = ((entry - epoch).dt.total_seconds() / dt).astype(int).tolist()
    horizon = max(horizon_seconds, (exit_time.max() - epoch).total_seconds())
    steps = math.ceil(horizon / dt) + 1
    count = len(flights)
    entry_x, entry_y = latlon_to_xy(flights.entry_lat.to_numpy(), flights.entry_lon.to_numpy())
    entry_z = flights.entry_alt.to_numpy() * FT2M
    fix_names = list(STAR_FIXES)
    fix_x, fix_y = latlon_to_xy(np.array([STAR_FIXES[f][0] for f in fix_names]),
                               np.array([STAR_FIXES[f][1] for f in fix_names]))
    fix_min = [STAR_FIXES[f][2][1] * FT2M for f in fix_names]
    fix_max = [STAR_FIXES[f][2][0] * FT2M for f in fix_names]
    # Approximate the debug model's degree/s limits at the DTW reference
    # latitude. Axes swap: old x=latitude, new x=east (old longitude).
    origin_x, origin_y = latlon_to_xy(DTW_LAT0, DTW_LON0)
    east_x, _ = latlon_to_xy(DTW_LAT0, DTW_LON0 + 0.001)
    _, north_y = latlon_to_xy(DTW_LAT0 + 0.001, DTW_LON0)
    vx = (0.072 / 60.0) * abs(east_x - origin_x) / 0.001
    vy = (0.14 / 60.0) * abs(north_y - origin_y) / 0.001
    max_dx, max_dy, max_dz = vx * dt, vy * dt, VMAX_Z_MPS * dt
    print(f"Units: metres, seconds; separation: {SEP_HOR_M:g} m horizontal, {SEP_VERT_M:g} m vertical")
    print(f"Component speed limits: east={vx:.3f}, north={vy:.3f}, vertical={VMAX_Z_MPS:g} m/s")
    model = Model("debug_si")
    model.Params.NonConvex = 2
    x, y, z, end, selected = [], [], [], [], []
    geometry = [dict() for _ in range(count)]
    objective = 0
    for i in range(count):
        # Bounds follow from entry position, elapsed steps, and speed limits;
        # no arbitrary airspace box is imposed.
        elapsed = [max(0, k - entry_k[i]) for k in range(steps)]
        x.append(model.addVars(steps, lb={k: entry_x[i] - elapsed[k]*max_dx for k in range(steps)},
                               ub={k: entry_x[i] + elapsed[k]*max_dx for k in range(steps)}, name=f"f{i+1}_x_m"))
        y.append(model.addVars(steps, lb={k: entry_y[i] - elapsed[k]*max_dy for k in range(steps)},
                               ub={k: entry_y[i] + elapsed[k]*max_dy for k in range(steps)}, name=f"f{i+1}_y_m"))
        z.append(model.addVars(steps, lb={k: max(0, entry_z[i] - elapsed[k]*max_dz) for k in range(steps)},
                               ub={k: entry_z[i] + elapsed[k]*max_dz for k in range(steps)}, name=f"f{i+1}_z_m"))
        end.append(model.addVars(steps, vtype=GRB.BINARY, name=f"is_end_{i}"))
        selected.append(model.addVars(len(fix_names), vtype=GRB.BINARY, name=f"fix_{i}"))
        model.addConstr(selected[i].sum() == 1)
        model.addConstr(x[i][steps-1] == quicksum(fix_x[f]*selected[i][f] for f in range(len(fix_names))))
        model.addConstr(y[i][steps-1] == quicksum(fix_y[f]*selected[i][f] for f in range(len(fix_names))))
        model.addConstr(z[i][steps-1] >= quicksum(fix_min[f]*selected[i][f] for f in range(len(fix_names))))
        model.addConstr(z[i][steps-1] <= quicksum(fix_max[f]*selected[i][f] for f in range(len(fix_names))))
        for k in range(entry_k[i] + 1):
            model.addConstr(x[i][k] == entry_x[i])
            model.addConstr(y[i][k] == entry_y[i])
            model.addConstr(z[i][k] == entry_z[i])
            # Prevent the unconstrained entry flag from disabling separation.
            model.addConstr(end[i][k] == 0)
        for k in range(entry_k[i]+1, steps):
            changes = []
            for axis, limit, axis_name in ((x, max_dx, "x"), (y, max_dy, "y"), (z, max_dz, "z")):
                change = model.addVar(lb=-limit, ub=limit, name=f"d{axis_name}_{i}_{k}")
                absolute = model.addVar(ub=limit, name=f"abs_{axis_name}_{i}_{k}")
                model.addConstr(change == axis[i][k] - axis[i][k-1])
                model.addGenConstrAbs(absolute, change)
                changes.append(change)
                # All distances are now comparable. Divide by NM2M so the
                # distance objective and CT/CF retain an NM-based cost scale.
                objective += absolute / NM2M
                model.addConstr((end[i][k] == 1) >> (axis[i][k] == axis[i][steps-1]))
            if separation_mode == "capsule":
                geometry[i][k] = build_segment(model, changes[0], changes[1],
                                              math.hypot(max_dx, max_dy), f"{i}_{k}")
            objective += (CT / CF) * (1 - end[i][k])
    for k in range(steps):
        for i in range(count-1):
            for j in range(i+1, count):
                if k < max(entry_k[i], entry_k[j]):
                    continue
                tag = f"{i}_{j}_{k}"
                if separation_mode == "discrete-validation":
                    add_square_sample(model, (x, y, z), end, i, j, k, 1.0,
                                      SEP_HOR_M, SEP_VERT_M, f"waypoint_{tag}", point_only=True)
                    continue
                branches = model.addVars(4, vtype=GRB.BINARY, name=f"separation_{tag}")
                model.addConstr(branches.sum() + end[i][k] + end[j][k] >= 1)
                for a, b, branch in ((i, j, 0), (j, i, 1)):
                    point = (x[b][k], y[b][k])
                    far = (x[a][k], y[a][k])
                    if k > entry_k[a]:
                        add_capsule(model, geometry[a][k], (x[a][k-1], y[a][k-1]), far,
                                    point, SEP_HOR_M, branches[branch], f"{tag}_{branch}", shape)
                    else:
                        add_waypoint(model, far, point, SEP_HOR_M, branches[branch], f"{tag}_{branch}", shape)
                model.addConstr((branches[2] == 1) >> (z[i][k] - z[j][k] >= SEP_VERT_M))
                model.addConstr((branches[3] == 1) >> (z[j][k] - z[i][k] >= SEP_VERT_M))
    model.setObjective(objective, GRB.MINIMIZE)
    result = (flights, epoch, steps, x, y, z)
    if return_context:
        return model, result, dict(ends=end, fixes=selected, entry_indices=entry_k, dt=dt)
    return model, result


def add_weather_to_model(model, result, context, *, weather_start=None, runner=None,
                         reuse_existing=False):
    """Load CWAM through the full horizon and constrain projected SI segments.

    ``build_model`` itself remains an offline builder for existing callers.
    The CLI adds weather by default; experiment runners explicitly disable it.
    A runner can be injected for offline checks of the complete loading path.
    """
    _, epoch, steps, x, y, _ = result
    reference = utc_naive(pd.Timestamp(weather_start if weather_start is not None else epoch).to_pydatetime())
    dt = context['dt']
    times = np.arange(steps) * dt
    print(f"Weather scenario starts at {reference} UTC")
    geographic, tracon = load_weather_frames(
        reference, reference + timedelta(seconds=float(times[-1])),
        apt_code=WEATHER_AIRPORT, step_minutes=WEATHER_STEP_MINUTES,
        cwam_options=CWAM_OPTIONS, runner=runner, return_tracon=True,
        reuse_existing=reuse_existing)
    frames = project_weather_frames(geographic, latlon_to_xy, origin=(DTW_LAT0, DTW_LON0))
    count = add_weather_constraints(
        model, x, y, context['entry_indices'], times, reference, frames,
        step_minutes=WEATHER_STEP_MINUTES, epsilon=WEATHER_EPS_M)
    tracon_lon, tracon_lat = np.asarray(tracon).T
    tracon_x, tracon_y = latlon_to_xy(tracon_lat, tracon_lon)
    # Bind warm starts to the actual constrained scenario, including replays
    # at a different timestamp and changed/missing weather inputs.
    fingerprint = hashlib.sha256(json.dumps(
        [(stamp.isoformat(), boxes) for stamp, boxes in frames],
        separators=(',', ':')).encode()).hexdigest()
    metadata = dict(reference_utc=reference.isoformat(), airport=WEATHER_AIRPORT,
                    step_minutes=WEATHER_STEP_MINUTES, clearance_m=WEATHER_EPS_M,
                    projection="conservative_east_north_boxes_v1", frames_sha256=fingerprint,
                    frame_count=len(frames), constraint_groups=count, cwam_options=dict(CWAM_OPTIONS))
    print(f"Added {count} SI weather exclusion groups from CWAM")
    return dict(reference=reference, frames=frames,
                tracon_polygon=list(zip(tracon_x, tracon_y)), metadata=metadata)


def resolve_start_path(option, folder, metadata):
    """Use the requested path, or a cache keyed by the current SI settings."""
    if option != Path('auto'):
        return option.expanduser().resolve()
    settings = dict(version=1, metadata=metadata, star_fixes=STAR_FIXES,
                    vertical_speed_mps=VMAX_Z_MPS, costs=[CT, CF])
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return folder / 'warm_starts' / key / 'start.json'


def generate_warm_start(path, flights, dt, horizon, metadata, *, weather=None,
                        seed=0, threads=4, time_limit=60.0):
    """Solve and validate an identical discrete SI problem, then save its start.

    Weather uses the already loaded target frames, never a second download.
    Only a validated incumbent is saved. The precursor budget is separate
    from the later capsule solve budget.
    """
    from capsule_warm_start import save_start
    from square_validation import solve_and_validate

    started = time.perf_counter()
    diagnostics = path.parent / f'{path.stem}_generation'
    diagnostics.mkdir(parents=True, exist_ok=True)
    print(f"No warm-start file at {path}; generating a validated discrete SI start "
          f"(solve/validation limit {time_limit:g}s)", flush=True)
    model, result, context = build_model(flights, dt, horizon, shape='square',
                                         separation_mode='discrete-validation', return_context=True)
    try:
        model.Params.Seed = seed
        model.Params.Threads = threads
        model.Params.LogFile = str(diagnostics / 'gurobi.log')
        _, _, steps, x, y, z = result
        if steps != metadata['steps'] or context['entry_indices'] != metadata['entry_indices']:
            raise ValueError('Generated warm-start time grid does not match the capsule model')
        if weather is not None:
            add_weather_constraints(model, x, y, context['entry_indices'], np.arange(steps)*dt,
                                    weather['reference'], weather['frames'],
                                    step_minutes=WEATHER_STEP_MINUTES, epsilon=WEATHER_EPS_M)
        model.update()
        build_seconds = time.perf_counter() - started
        experiment = solve_and_validate(model, (x, y, z), context['ends'], context['entry_indices'],
                                        SEP_HOR_M, SEP_VERT_M, 'discrete-validation', time_limit)
        validation = experiment['validation']
        saved = bool(model.SolCount and validation and validation['passed'])
        info = dict(saved=saved, status=model.Status, solutions=model.SolCount,
                    time_limit_seconds=time_limit, build_seconds=build_seconds, **experiment)
        if saved:
            save_start(path, metadata, (x, y, z), context['ends'], context['fixes'], validation)
            info['objective'] = model.ObjVal
            print(f"Validated SI warm start generated at {path}", flush=True)
        else:
            info['reason'] = ('Discrete solve produced no incumbent' if not model.SolCount else
                              'Discrete trajectory did not pass interval validation')
        (diagnostics / 'summary.json').write_text(json.dumps(info, indent=2))
        return info
    finally:
        model.dispose()


def main():
    from capsule_warm_start import apply_start, save_start
    from square_validation import solve_and_validate

    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base.parent / "2.1.1_Input_Data/entry_exit_points.csv")
    output_options = parser.add_mutually_exclusive_group()
    output_options.add_argument("--output", type=Path, help="Trajectory CSV path")
    output_options.add_argument("--output-dir", type=Path, help="Experiment directory with solution.csv, summary and logs")
    parser.add_argument("--flights", type=int, default=2)
    parser.add_argument("--dt", type=float, default=DT)
    horizon_options = parser.add_mutually_exclusive_group()
    horizon_options.add_argument("--horizon-seconds", type=float, default=48000.0)
    horizon_options.add_argument("--horizon-minutes", type=float)
    parser.add_argument("--shape", choices=("circle", "square", "octagon"), default=WAYPOINT_SHAPE)
    parser.add_argument("--separation-mode", choices=("capsule", "discrete-validation"), default="capsule")
    parser.add_argument("--no-weather", action="store_true", help="Disable CWAM weather (enabled by default)")
    parser.add_argument("--reuse-weather", action="store_true",
                        help="Load matching saved CWAM CSVs; fail if unavailable; no downloads or recomputation")
    parser.add_argument("--weather-start", help="ISO UTC replay time at t=0; default: earliest flight entry")
    parser.add_argument("--plot", action="store_true", help="Save trajectory PNG and weather animation GIF")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float)
    parser.add_argument("--warm-start", type=Path, nargs='?', const=Path('auto'), metavar='PATH',
                        help="Load or generate a validated start; omit PATH to cache one for these settings")
    parser.add_argument("--warm-start-time-limit", type=float, default=60.0,
                        help="Discrete start solve/validation seconds, additional to --time-limit (default: 60)")
    parser.add_argument("--export-warm-start", type=Path)
    parser.add_argument("--fix-trajectory", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Report model statistics without solving")
    args = parser.parse_args()
    horizon = args.horizon_minutes*60 if args.horizon_minutes is not None else args.horizon_seconds
    if args.flights < 1 or args.threads < 0 or not 0 <= args.seed <= 2_000_000_000:
        parser.error("Flights must be positive; threads nonnegative; seed in [0, 2000000000]")
    if not all(math.isfinite(v) and v > 0 for v in (args.dt, horizon)):
        parser.error("Time step and horizon must be finite and positive")
    if args.time_limit is not None and (not math.isfinite(args.time_limit) or args.time_limit <= 0):
        parser.error("Time limit must be finite and positive")
    if not math.isfinite(args.warm_start_time_limit) or args.warm_start_time_limit <= 0:
        parser.error("Warm-start time limit must be finite and positive")
    if args.separation_mode == "discrete-validation" and args.shape != "square":
        parser.error("Discrete validation requires --shape square")
    if args.fix_trajectory and not args.warm_start:
        parser.error("--fix-trajectory requires --warm-start")
    if args.warm_start and (args.separation_mode != "capsule" or args.shape != "square"):
        parser.error("Warm starts require --separation-mode capsule --shape square")
    if args.export_warm_start and args.shape != "square":
        parser.error("Exporting a validated start requires --shape square")

    started = time.perf_counter()
    input_flights = pd.read_csv(args.input)
    if args.flights > len(input_flights):
        parser.error(f"Input contains only {len(input_flights)} flights")
    model, result, context = build_model(input_flights.iloc[:args.flights], args.dt, horizon,
                                         shape=args.shape, separation_mode=args.separation_mode,
                                         return_context=True)
    model.Params.Seed = args.seed
    model.Params.Threads = args.threads
    weather = (add_weather_to_model(model, result, context, weather_start=args.weather_start,
                                   reuse_existing=args.reuse_weather)
               if not args.no_weather else None)
    model.update()
    if args.build_only:
        if args.warm_start:
            print("Build-only: warm-start generation and loading skipped")
        model.printStats()
        return
    flights, epoch, steps, x, y, z = result
    ends, fixes, entries = context['ends'], context['fixes'], context['entry_indices']
    folder = (args.output_dir.expanduser().resolve() if args.output_dir else
              (args.output.expanduser().resolve().parent / f"{args.output.stem}_diagnostics"
               if args.output else base.parents[1] / "2.3_Outputs_and_Results/si_debug"))
    output_path = (folder / "solution.csv" if args.output_dir else
                   args.output.expanduser().resolve() if args.output else
                   base.parents[1] / "2.3_Outputs_and_Results/test_si.csv")
    folder.mkdir(parents=True, exist_ok=True)
    model.Params.LogFile = str(folder / "gurobi.log")
    metadata = dict(formulation="si-unit-vector-v1", units="metres_seconds",
                    flight_ids=flights.acId.tolist(), entry_indices=entries,
                    steps=steps, dt=args.dt, horizontal=SEP_HOR_M, vertical=SEP_VERT_M,
                    shape=args.shape, weather=weather is not None, projection_origin=[DTW_LAT0, DTW_LON0],
                    entry_positions=[[x[i][entries[i]].LB, y[i][entries[i]].LB, z[i][entries[i]].LB]
                                     for i in range(len(flights))])
    if weather is not None:
        metadata['weather_scenario'] = weather['metadata']
        (folder / "weather_frames.json").write_text(json.dumps(dict(
            metadata=weather['metadata'], units="m", bounds_order=["min_x", "max_x", "min_y", "max_y"],
            projection_origin=[DTW_LAT0, DTW_LON0],
            frames=[dict(time_utc=stamp.isoformat(), rectangles=boxes)
                    for stamp, boxes in weather['frames']]), indent=2))
    build_seconds = time.perf_counter() - started
    warm_start = None
    if args.warm_start:
        preparation_started = time.perf_counter()
        path = resolve_start_path(args.warm_start, folder, metadata)
        generation = None
        if not path.exists():
            generation = generate_warm_start(path, flights, args.dt, horizon, metadata, weather=weather,
                                             seed=args.seed, threads=args.threads,
                                             time_limit=args.warm_start_time_limit)
        if generation is not None and not generation['saved']:
            reason = generation['reason']
            if args.fix_trajectory:
                raise RuntimeError(f"Cannot fix a trajectory without a validated warm start: {reason}. "
                                   f"See {path.parent / (path.stem + '_generation') / 'summary.json'}")
            print(f"Warm-start generation failed: {reason}; continuing capsule solve without a start", flush=True)
            warm_start = dict(source=str(path), applied=False, generated=False, generation=generation)
        else:
            warm_start = apply_start(model, path, metadata, (x, y, z), ends, fixes,
                                     fixed_trajectory=args.fix_trajectory)
            warm_start.update(applied=True, generated=generation is not None, generation=generation)
            print(f"Using SI warm start: {path}", flush=True)
        warm_start['preparation_seconds'] = time.perf_counter() - preparation_started
    if args.shape == "square":
        experiment = solve_and_validate(model, (x, y, z), ends, entries, SEP_HOR_M, SEP_VERT_M,
                                        args.separation_mode,
                                        args.time_limit if args.time_limit is not None else float("inf"))
    else:
        if args.time_limit is not None:
            model.Params.TimeLimit = args.time_limit
        solve_started = time.perf_counter()
        model.optimize()
        experiment = dict(solve_wall_seconds=time.perf_counter()-solve_started, cuts=0,
                          rounds=[], validation=None)
    model.update()
    summary = dict(mode=args.separation_mode, formulation="si-unit-vector-v1", units="metres_seconds",
                   position_units="m", time_units="s", horizontal_separation_m=SEP_HOR_M,
                   vertical_separation_m=SEP_VERT_M, shape=args.shape, flights=len(flights),
                   steps=steps, horizon_minutes=(steps-1)*args.dt/60, dt=args.dt,
                   weather=weather is not None, weather_scenario=weather['metadata'] if weather else None,
                   seed=args.seed, threads=args.threads, build_seconds=build_seconds,
                   time_limit_seconds=args.time_limit, status=model.Status, solutions=model.SolCount,
                   variables=model.NumVars, binaries=model.NumBinVars,
                   quadratic_constraints=model.NumQConstrs, general_constraints=model.NumGenConstrs,
                   flight_ids=flights.acId.tolist(), entry_indices=entries, epoch=str(epoch),
                   warm_start=warm_start, fixed_trajectory=args.fix_trajectory, **experiment)
    if model.SolCount:
        summary.update(objective=model.ObjVal, bound=model.ObjBound, gap=model.MIPGap,
                       constraint_violation=model.ConstrVio, bound_violation=model.BoundVio,
                       integrality_violation=model.IntVio)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    if not model.SolCount:
        print(f"No solution available; solver status {model.Status}")
        return
    if model.Status != GRB.OPTIMAL:
        print(f"Using feasible incumbent; solver status {model.Status}; optimality not proven")
    if args.export_warm_start:
        if experiment['validation'] and experiment['validation']['passed']:
            save_start(args.export_warm_start, metadata, (x, y, z), ends, fixes, experiment['validation'])
            print(f"Validated SI warm start saved to {args.export_warm_start}")
        else:
            print("Warm start was not exported because interval validation did not pass")
    model.printQuality()
    output = {"t": np.arange(steps)*args.dt}
    for i in range(len(flights)):
        east = np.array([x[i][k].X for k in range(steps)])
        north = np.array([y[i][k].X for k in range(steps)])
        altitude = np.array([z[i][k].X for k in range(steps)])
        lat, lon = xy_to_latlon(east, north)
        output.update({f"f{i+1}_lat": lat, f"f{i+1}_lon": lon, f"f{i+1}_alt_ft": altitude/FT2M,
                       f"f{i+1}_x_m": east, f"f{i+1}_y_m": north, f"f{i+1}_z_m": altitude,
                       f"f{i+1}_is_end": [ends[i][k].X for k in range(steps)]})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    solution = pd.DataFrame(output)
    solution.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}; t=0 is {epoch}")
    if args.plot and weather is not None:
        plot_weather_results(solution, flights[['acId']].values.tolist(), entries,
                             weather['frames'], weather['reference'], folder, args.shape, SEP_HOR_M,
                             tracon_polygon=weather['tracon_polygon'], position_units="m")


if __name__ == "__main__":
    main()
