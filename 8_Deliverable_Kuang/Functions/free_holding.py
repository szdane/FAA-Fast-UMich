"""Free-location holding constraints and interval-aware reporting."""

import json
from itertools import combinations

import gurobipy as gp
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from openap import aero
import pandas as pd
from shapely.geometry import LineString, box
from shapely.ops import substring

from Functions.fuel_emission_analysis_main_holding import entry_hold_track, POLLUTANTS
from Functions.fuel_emission_analysis_computation import compute_fuel_and_emission


HOLD_ALTITUDE_KNOTS = 401


def hold_speed_at(scenario, altitude_m):
    """True hold speed in m/s; a hold flown at an indicated speed is faster higher up."""
    if scenario.get("hold_speed_kcas") is None:
        return scenario["hold_speed_mps"]
    return aero.cas2tas(scenario["hold_speed_kcas"] * aero.kts, altitude_m)


def add_hold_interval(model, selected, start, finish, fuel_table, speed_mps, duration, name):
    """speed_mps is a fixed true speed, or a function of altitude in metres."""
    for dimension, (previous, current) in enumerate(zip(start, finish)):
        model.addConstr((selected == 1) >> (current == previous), f'{name}_closed_{dimension}')
    altitudes = np.linspace(fuel_table.axes[1][0], fuel_table.axes[1][-1], HOLD_ALTITUDE_KNOTS)
    flows = fuel_table.exact(speed_mps(altitudes) if callable(speed_mps) else speed_mps, altitudes, 0.0)
    flow = model.addVar(lb=float(flows.min()), ub=float(flows.max()), name=f'{name}_flow')
    model.addGenConstrPWL(start[2], flow, altitudes.tolist(), flows.tolist(), name=f'{name}_altitude_pwl')
    fuel = model.addVar(lb=0.0, ub=float(duration * flows.max()), name=f'{name}_kg')
    model.addConstr((selected == 1) >> (fuel == duration * flow), f'{name}_active_fuel')
    model.addConstr((selected == 0) >> (fuel == 0), f'{name}_inactive_fuel')
    return fuel


def racetrack_bounds(speed_mps, duration):
    leg = speed_mps * duration / 4
    radius = leg / np.pi
    return np.array([-radius, 0.0]), np.array([leg + radius, 2 * radius])


NM_TO_M = 1852.0

# Basic holding area sizes, in NM, from FAA Order 8260.3G, Table 16-6-1 (page 16-18).
# Points as in its Figure 16-6-1 (right-hand pattern): L is the holding fix; A-L-M-G
# is the inbound course line, with A past the fix and G at the far outbound end;
# E is the area's farthest point on the holding side, I on the other side.
# To support another pattern, copy its row from the table.
HOLDING_PATTERNS_NM = {
    16: {"A-L": 11.1, "L-M": 9.9, "M-G": 13.7, "L-I": 8.2, "M-E": 12.8},
}


def faa_hold_bounds(pattern):
    """Box around a pattern's basic holding area, east/north metres from the fix.

    Assumes every hold is entered from the east: inbound course due west, right
    turns, so the holding side is north. The four segments bound the area tightly:
    rebuilding Figure 16-6-1's arcs for pattern 16, they cross the box by under
    0.01 NM, which is rounding in the table.

    add_separation still adds delta outside this box (one hold: a passing aircraft
    stays delta from the box; two holds: the boxes stay delta apart). The basic
    area is the worst case the order designs for: 25 deg of bank instead of 30,
    winds up to 120 kt, navigation and fix-reaction tolerances, and every entry
    type (8260.3G 16-1-2 to 16-1-4). An aircraft at those limits can reach the
    area's edge, and the order leaves no margin inside it. The 2 NM secondary
    area around it is for obstacle clearance only (16-2-1.b).
    """
    size = HOLDING_PATTERNS_NM[pattern]
    lower = -np.array([size["A-L"], size["L-I"]])
    upper = np.array([size["L-M"] + size["M-G"], size["M-E"]])
    return lower * NM_TO_M, upper * NM_TO_M


def rotated_bounds(lower, upper, rotation):
    """Smallest axis-aligned box around box [lower, upper] after rotation (row vectors)."""
    corners = np.array([[lower[0], lower[1]], [lower[0], upper[1]],
                        [upper[0], lower[1]], [upper[0], upper[1]]]) @ rotation
    return corners.min(axis=0), corners.max(axis=0)


def hold_bounds_uv(scenario):
    """Hold envelope in the weather (along/across route) frame.

    A scenario with "holding_pattern" uses that FAA pattern's box; others
    (v18.2-v18.5) keep the racetrack.
    """
    if "holding_pattern" in scenario:
        return rotated_bounds(*faa_hold_bounds(scenario["holding_pattern"]), np.asarray(scenario["basis"]))
    return racetrack_bounds(scenario["hold_speed_mps"], scenario["time_step_seconds"])


def weather_windows(scenario):
    """Per-cell shared-clock windows; older scenarios use one common window."""
    windows = scenario.get("weather_windows_s")
    if windows is None:
        windows = [(scenario["weather_start_s"], scenario["weather_end_s"])] * len(scenario["weather_boxes_uv_m"])
    if len(windows) != len(scenario["weather_boxes_uv_m"]):
        raise ValueError("Each weather region must have exactly one active time window.")
    for window in windows:
        if len(window) != 2 or not np.isfinite(window).all() or window[0] >= window[1]:
            raise ValueError(f"Invalid weather window: {window}; expected finite start < end.")
    return windows


def active_weather_cells(start_s, end_s, scenario):
    """Conservatively protect the whole flight interval for any positive overlap."""
    windows = weather_windows(scenario)
    return [
        (index, bounds)
        for index, (bounds, (start, end)) in enumerate(zip(scenario["weather_boxes_uv_m"], windows))
        if scenario["weather_enabled"] and start_s < end and end_s > start
    ]


def weather_active(start_s, end_s, scenario):
    return bool(active_weather_cells(start_s, end_s, scenario))


def weather_region_label(scenario, region, window):
    """Legend text for one region; a scenario "weather_label" gives all regions one shared entry."""
    if "weather_label" in scenario:
        return scenario["weather_label"] if region == 0 else None
    return (f"W{region + 1}: {window[0]:g}-{window[1]:g} s" if scenario["weather_enabled"]
            else f"W{region + 1}: disabled")


def hold_bounds_xy(scenario):
    """Hold envelope in east/north; see hold_bounds_uv for which one."""
    if "holding_pattern" in scenario:
        return faa_hold_bounds(scenario["holding_pattern"])
    racetrack = racetrack_bounds(scenario["hold_speed_mps"], scenario["time_step_seconds"])
    return rotated_bounds(*racetrack, np.asarray(scenario["basis"]).T)


def overlapping_intervals(first, second, scenario):
    dt, n = scenario["time_step_seconds"], scenario["horizon_intervals"]
    for k in range(1, n + 1):
        for j in range(1, n + 1):
            start = max(first["entry_seconds"] + (k - 1) * dt, second["entry_seconds"] + (j - 1) * dt)
            end = min(first["entry_seconds"] + k * dt, second["entry_seconds"] + j * dt)
            if start < end:
                yield k, j, start, end


def position_at(xyz, aircraft, step, time_s, dt):
    fraction = (time_s - aircraft["entry_seconds"] - (step - 1) * dt) / dt
    return [(1 - fraction) * axis[step - 1] + fraction * axis[step] for axis in xyz]


def add_separation(model, scenario, variables):
    """A common separating side over each overlap protects straight legs and hold envelopes."""
    lower, upper = hold_bounds_xy(scenario)
    for a, b in combinations(range(len(variables)), 2):
        first, second = scenario["aircraft"][a], scenario["aircraft"][b]
        xyz_a, arrived_a, hold_a, _, _ = variables[a]
        xyz_b, arrived_b, hold_b, _, _ = variables[b]
        for k, j, start, end in overlapping_intervals(first, second, scenario):
            sides = model.addVars(6, vtype=gp.GRB.BINARY, name=f"separation_{a}_{b}_{k}_{j}")
            model.addConstr(sides.sum() >= 1 - arrived_a[k - 1] - arrived_b[j - 1])
            for time_s in (start, end):
                pa = position_at(xyz_a, first, k, time_s, scenario["time_step_seconds"])
                pb = position_at(xyz_b, second, j, time_s, scenario["time_step_seconds"])
                for axis in range(3):
                    lo, hi = (lower[axis], upper[axis]) if axis < 2 else (0.0, 0.0)
                    clearance = scenario["horizontal_separation_m"] if axis < 2 else scenario["vertical_separation_m"]
                    model.addConstr((sides[2 * axis] == 1) >> (
                        pa[axis] + lo * hold_a[k] - pb[axis] - hi * hold_b[j] >= clearance))
                    model.addConstr((sides[2 * axis + 1] == 1) >> (
                        pb[axis] + lo * hold_b[j] - pa[axis] - hi * hold_a[k] >= clearance))


def seed_geometric_start(model, time_limit, log_path, forced=(), feasibility_only=False):
    """Seed the copied v16-style model without its named transit fuel constraints.

    Variables in forced are fixed at 1 for this search only. feasibility_only
    drops the objective and stops at the first complete route.
    """
    model.update()
    with model.copy() as initializer:
        initializer.Params.TimeLimit = time_limit
        initializer.Params.LogFile = str(log_path)
        initializer.Params.MIPFocus = 1
        initializer.NumStart = 0
        if feasibility_only:
            initializer.setObjective(0)
            initializer.Params.SolutionLimit = 1
        for variable in forced:
            initializer.getVarByName(variable.VarName).LB = 1
        initializer.remove([constraint for constraint in initializer.getConstrs()
                            if constraint.ConstrName.startswith("fuel_")])
        initializer.remove([constraint for constraint in initializer.getGenConstrs()
                            if constraint.GenConstrName.startswith("fuel_")])
        initializer.optimize()
        if initializer.SolCount == 0:
            raise RuntimeError(f"No feasible geometric start; status {initializer.Status}. See {log_path}.")
        model.NumStart = 1
        model.Params.StartNumber = 0
        for variable in model.getVars():
            # Let Gurobi complete the fuel interpolation at the hinted flight states.
            variable.Start = (gp.GRB.UNDEFINED if variable.VarName.startswith("fuel_")
                              else initializer.getVarByName(variable.VarName).X)
        return initializer.Runtime


def add_weather_interval(model, positions, selected, cells, origin, basis, speed_mps, duration, margin, name,
                         hold_bounds=None):
    """hold_bounds: (lower, upper) hold envelope in the weather frame; default is the racetrack."""
    lower, upper = hold_bounds if hold_bounds is not None else racetrack_bounds(speed_mps, duration)
    for cell_index, (low_u, low_v, high_u, high_v) in enumerate(cells):
        outside = model.addVars(4, vtype=gp.GRB.BINARY, name=f'{name}_{cell_index}_side')
        model.addConstr(outside.sum() == 1)
        for east, north in positions:
            along = basis[0, 0] * (east - origin[0]) + basis[1, 0] * (north - origin[1])
            across = basis[0, 1] * (east - origin[0]) + basis[1, 1] * (north - origin[1])
            model.addConstr((outside[0] == 1) >> (along + upper[0] * selected <= low_u - margin))
            model.addConstr((outside[1] == 1) >> (along + lower[0] * selected >= high_u + margin))
            model.addConstr((outside[2] == 1) >> (across + upper[1] * selected <= low_v - margin))
            model.addConstr((outside[3] == 1) >> (across + lower[1] * selected >= high_v + margin))


def cells_overlapping(frames, start, end, step_minutes):
    """Every cell blocked in a weather snapshot that overlaps [start, end).

    frames: [(naive UTC datetime, [(min_x, max_x, min_y, max_y), ...]), ...] in time
    order, as cwam_milp.project_weather_frames returns them; a snapshot holds until
    the next one, step_minutes later. Raises rather than allow a hold that the
    weather does not cover.
    """
    step = pd.Timedelta(minutes=step_minutes)
    if not frames or frames[0][0] > start or frames[-1][0] + step < end:
        raise ValueError(f"CWAM weather does not cover {start} to {end} UTC.")
    return sorted({cell for stamp, cells in frames if stamp < end and stamp + step > start for cell in cells})


def add_hold_cell_clearance(model, anchor, selected, cells, lower, upper, margin, name):
    """While selected is 1, the hold envelope anchor + [lower, upper] (east/north)
    must sit at least margin west, east, south or north of each cell.

    cells: (min_x, max_x, min_y, max_y) boxes in metres. Only the horizontal plane is
    checked: CWAM blocks a cell at every altitude.
    """
    east, north = anchor
    for index, (min_x, max_x, min_y, max_y) in enumerate(cells):
        side = model.addVars(4, vtype=gp.GRB.BINARY, name=f"{name}_{index}_side")
        model.addConstr(side.sum() >= selected, name=f"{name}_{index}_outside")
        model.addConstr((side[0] == 1) >> (east + upper[0] <= min_x - margin))
        model.addConstr((side[1] == 1) >> (east + lower[0] >= max_x + margin))
        model.addConstr((side[2] == 1) >> (north + upper[1] <= min_y - margin))
        model.addConstr((side[3] == 1) >> (north + lower[1] >= max_y + margin))


def interior_hold_track(data, endpoint, scenario):
    rows = data.iloc[[endpoint - 1, endpoint, endpoint]].copy().reset_index(drop=True)
    rows.loc[2, 't'] += rows.t.iloc[1] - rows.t.iloc[0]
    rows['f1_status'] = [1, 1, 2]
    rows['f1_hold'] = [0, 1, 0]
    direction = np.asarray(scenario['basis'])[:, 0]
    rows.loc[2, ['f1_x', 'f1_y']] += 1000 * direction
    return entry_hold_track(rows, 1, hold_speed_at(scenario, rows.f1_z.iloc[0]))


def report_free_holding(data, aircraft, scenario, output, mass_fraction=0.8):
    origin = np.asarray(scenario['origin_xy_m'])
    basis = np.asarray(scenario['basis'])
    cells = [box(*bounds) for bounds in scenario['weather_boxes_uv_m']]
    windows = weather_windows(scenario)
    tracks, states, checks = [], [], []
    for endpoint in range(1, len(data)):
        if data.f1_status.iloc[endpoint - 1] != 1:
            continue
        previous, current = data.iloc[endpoint - 1], data.iloc[endpoint]
        duration = current.t - previous.t
        holding = bool(round(current.f1_hold))
        if holding:
            if not np.allclose(current[['f1_x', 'f1_y', 'f1_z']].to_numpy(dtype=float),
                               previous[['f1_x', 'f1_y', 'f1_z']].to_numpy(dtype=float), rtol=0, atol=0.01):
                raise ValueError('A selected hold must return to its start position and altitude.')
            track = interior_hold_track(data, endpoint, scenario)
            track['end_step'] = endpoint
            tracks.append(track)
            line_xy = track[['x', 'y']].to_numpy()
            speed = hold_speed_at(scenario, previous.f1_z)
        else:
            line_xy = data[['f1_x', 'f1_y']].iloc[endpoint - 1:endpoint + 1].to_numpy()
            speed = np.linalg.norm(line_xy[1] - line_xy[0]) / duration
        active_cells = active_weather_cells(previous.t, current.t, scenario)
        active_weather = bool(active_cells)
        line = LineString((line_xy - origin) @ basis)
        # With no active weather, retain the historical distance-to-footprints diagnostic.
        checked_cells = [cells[index] for index, _ in active_cells] if active_weather else cells
        if active_weather and not holding and scenario.get('weather_split_at_windows'):
            # Check each region only against the part of the leg flown inside its window.
            clearance = min(
                substring(line, (max(windows[index][0], previous.t) - previous.t) / duration,
                          (min(windows[index][1], current.t) - previous.t) / duration,
                          normalized=True).distance(cells[index])
                for index, _ in active_cells)
        else:
            clearance = min(line.distance(cell) for cell in checked_cells)
        if active_weather and clearance < scenario['clearance_m'] - 0.01:
            raise ValueError(f"Weather clearance failed in interval ending at {current.t}: {clearance}")
        checks.append({'end_t': current.t, 'holding': holding, 'weather_active': active_weather,
                       'active_regions': ','.join(f'W{index + 1}' for index, _ in active_cells),
                       'clearance_m': clearance})
        states.append({'t': current.t, 'd_ts': duration, 'phase': 'hold' if holding else 'route',
                       'groundSpeed': speed / (1852 / 3600),
                       'alt': (previous.f1_z + current.f1_z) / (2 * 0.3048),
                       'rateOfClimb': (current.f1_z - previous.f1_z) / duration / (0.3048 / 60)})
    evaluated = compute_fuel_and_emission(pd.DataFrame(states), aircraft['acType'], mass_fraction)
    evaluated.to_csv(output / 'fuel_emissions_segments.csv', index=False)
    summary = {'acId': aircraft['acId'], 'route_source': 'same_schedule_openap'}
    for phase in ('route', 'hold', 'total'):
        selected = evaluated if phase == 'total' else evaluated[evaluated.phase == phase]
        summary[f'{phase}_seconds'] = float(selected.d_ts.sum())
        summary[f'{phase}_fuel_kg'] = float((selected.fuel_flow * selected.d_ts).sum())
        for pollutant in POLLUTANTS:
            summary[f'{phase}_{pollutant}_g'] = float((selected[f'{pollutant}_flow'] * selected.d_ts).sum())
    result = pd.DataFrame([summary])
    result.to_csv(output / 'fuel_emissions_summary.csv', index=False)
    pd.DataFrame(checks).to_csv(output / 'weather_checks.csv', index=False)
    track = pd.concat(tracks, ignore_index=True) if tracks else pd.DataFrame(columns=['t', 'x', 'y', 'z', 'end_step'])
    track.to_csv(output / 'hold_tracks.csv', index=False)
    scenario = dict(scenario, hold_seconds=summary['hold_seconds'], selected_hold_end_times=data.loc[data.f1_hold > 0.5, 't'].tolist())
    (output / 'free_holding_scenario.json').write_text(json.dumps(scenario, indent=2))

    figure, axis = plt.subplots(figsize=(10, 6))
    for cell_index, (cell, window) in enumerate(zip(cells, windows)):
        vertices = np.array(cell.exterior.coords) @ basis.T + origin
        axis.add_patch(Polygon(vertices / 1000, facecolor='mistyrose', edgecolor='firebrick', alpha=0.65,
                               label=weather_region_label(scenario, cell_index, window)))
    plotted_phases = set()
    for endpoint in range(1, len(data)):
        previous, current = data.iloc[endpoint - 1], data.iloc[endpoint]
        if previous.f1_status != 1 or current.f1_hold:
            continue
        if not scenario['weather_enabled']:
            phase, color = 'MILP route', 'teal'
        elif weather_active(previous.t, current.t, scenario):
            phase, color = 'While weather is active', 'crimson'
        elif current.t <= min(start for start, _ in windows):
            phase, color = 'Before weather forms', 'royalblue'
        elif previous.t >= max(end for _, end in windows):
            phase, color = 'After weather clears', 'teal'
        else:
            phase, color = 'Between weather windows', 'teal'
        axis.plot(data.f1_x.iloc[endpoint-1:endpoint+1] / 1000, data.f1_y.iloc[endpoint-1:endpoint+1] / 1000,
                  'o--', color=color, label=phase if phase not in plotted_phases else None)
        plotted_phases.add(phase)
    for track_index, circuit in enumerate(tracks):
        axis.plot(circuit.x / 1000, circuit.y / 1000, color='darkorange', linewidth=2.5,
                  label='Selected holding racetrack' if track_index == 0 else None)
        anchor = circuit[['x', 'y']].iloc[0].to_numpy() / 1000
        axis.annotate(f"{circuit.t.iloc[0]:g}-{circuit.t.iloc[-1]:g} s hold", anchor,
                      xytext=(-20, 20 + 14 * track_index), textcoords='offset points', color='saddlebrown')
    axis.set(xlabel='East of DTW (km)', ylabel='North of DTW (km)', aspect='equal',
             title=f"{aircraft['acId']} | free-location holding | {summary['hold_seconds']:g} s selected")
    axis.legend(loc='best')
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / 'free_holding_2d.png', dpi=160)
    plt.close(figure)
    return result