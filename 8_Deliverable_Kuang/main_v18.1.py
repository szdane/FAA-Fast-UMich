"""V16.2-style paired weather/airborne-holding experiment.

Defaults: three aircraft; W1 at 400-800 s, W2 at 800-1200 s, W3 at 1000-1500 s
since first entry; and a 1200-second solve limit per case.
--holding-cost-factor scales only the
holding time/distance/fuel objective terms: 1 is original, 0.75 discounts 25%.
Physical reporting is never discounted; holding ON remains optional.

Six local intervals per aircraft preserve exact entry-time offsets and leave
room for holding. STAR selection and the disabled smoothness term are retained.
Any positive overlap with a region's window protects the entire 400 s interval,
including the holding envelope. weather_start_s/weather_end_s bound all windows;
weather_windows_s supplies the authoritative per-region timing.
Use --w3-window 300 700 --w3-match-w1-size for an earlier, larger W3:
its center/orientation stay fixed while its dimensions match W1.
Functions.holding_output writes v18-style results into a new timestamped folder
under Output/v18_holding_comparison; existing results are never deleted.

Holds are protected by the box around FAA holding pattern HOLDING_PATTERN's basic
area (Order 8260.3G, Table 16-6-1), anchored at the holding fix (waypoint k-1).
Every hold is assumed entered from the east: inbound due west, right turns, so the
area lies north of the inbound course. A passing aircraft stays delta from the box,
two holds' boxes stay delta apart (why delta: Functions/free_holding.faa_hold_bounds).
--weather-source cwam keeps holds out of CWAM's blocked cells instead of the
synthetic regions. Transit legs then have no weather constraint (CWAM for legs
lives in 5_Weather/cwam_milp.add_weather_constraints, not wired in here yet).
"""

################################
# 0. IMPORTS AND RUN OPTIONS #
################################

from gurobipy import *                                                                                    # Import Gurobi model-building names.
import argparse                                                                                           # Read command-line options.
from copy import deepcopy                                                                                 # Copy the scenario for each case.
import json                                                                                               # Write scenario files as JSON.
import math                                                                                               # Check that numbers are finite.
import os                                                                                                 # Read the CPU count and set environment values.
import sys                                                                                                # Find the shared CWAM module in 5_Weather.
import numpy as np                                                                                        # Do array and geometry calculations.
import pandas as pd                                                                                       # Handle tables and timestamps.
from pathlib import Path                                                                                  # Build file and folder paths.
os.environ.setdefault("MPLBACKEND", "Agg")                                                                # Default to saving plots without opening windows.
from Functions.fuel_pwl_v1 import (                                                                       # Use the preserved fuel warm-start support.
    FuelFlowTable, add_horizontal_speed, horizontal_speed_pwl, NORM_COSINE,                               # Fuel table, speed helpers, and speed correction factor.
)                                                                                                         # Finish the PWL imports.
from Functions.utilities import (                                                                         # Import input-loading helpers.
    load_flights_utc_xyz, load_star_fixes_xyz, compute_time_grid, select_cluster,                         # Flight loader, STAR loader, time grid, and cluster picker.
)                                                                                                         # Finish the utility imports.
from Functions.free_holding import (                                                                      # Import holding, weather, and separation helpers.
    add_hold_interval, add_weather_interval, add_separation, seed_geometric_start, active_weather_cells,  # Hold, weather, separation, starting-route, and weather-timing helpers.
    hold_bounds_uv, hold_bounds_xy, cells_overlapping, add_hold_cell_clearance,                           # Hold-envelope and CWAM hold-vs-weather helpers.
)                                                                                                         # Finish the holding imports.
from Functions.holding_output import write_case_output, write_comparison_output                           # Import the result writers.

## 0.1. Define command-line options
parser = argparse.ArgumentParser(description="V16.2-style model with shared weather and optional airborne holding.")  # Create the command-line parser.
parser.add_argument("--flight-count", type=int, choices=(1, 3, 6), default=3)                                         # Number of flights: 1, 3, or 6.
parser.add_argument("--weather-regions", type=int, choices=(1, 3), default=None,                                      # Number of weather regions: 1 or 3.
                    help="Default: three regions for multiple aircraft, one for a single aircraft.")                 
parser.add_argument("--time-limit", type=float, default=1200.0)                                                       # Solver time limit per case, in seconds.
parser.add_argument("--holding-cost-factor", type=float, default=1.0,                                                 # Multiplier for holding costs in the objective.
                    help="Holding objective multiplier: 1=original, 0.75=25%% discount, 0.5=50%% discount.")          
parser.add_argument("--w3-window", type=float, nargs=2, metavar=("START", "END"),                                     # Optional active time window for weather region W3.
                    help="W3 active seconds since first entry; default: 1000 1500.")                                  
parser.add_argument("--w3-match-w1-size", action="store_true",                                                        # Optional flag to give W3 the size of W1.
                    help="Give W3 W1's width and height without moving its center.")                                
parser.add_argument("--output-dir", type=Path)                                                                        # Optional folder for the results.
parser.add_argument("--weather-source", choices=("synthetic", "cwam"), default="synthetic",                           # Which weather the model avoids.
                    help="synthetic: W1-W3 boxes for legs and holds (default); cwam: CWAM cells for holds only.")
parser.add_argument("--reuse-weather", action="store_true",                                                           # Reuse saved CWAM output instead of running CWAM.
                    help="With --weather-source cwam: load matching saved CWAM CSVs; no downloads.")

## 0.2. Parse and validate command-line options
args = parser.parse_args()                                                               # Read the options given on the command line.
if args.weather_source == "cwam" and args.weather_regions is not None:                   # Region count only shapes synthetic weather;
    parser.error("--weather-regions needs --weather-source synthetic.")                  # reject it rather than ignore it.
if args.weather_source == "cwam" and (args.w3_window or args.w3_match_w1_size):          # W3 options only shape synthetic weather too.
    parser.error("W3 options need --weather-source synthetic.")                          # Stop with a clear error message.
if args.reuse_weather and args.weather_source != "cwam":                                 # Saved weather is CWAM output.
    parser.error("--reuse-weather requires --weather-source cwam.")                      # Stop with a clear error message.
if args.weather_regions is None:                                                         # Fill in the weather-region count if it was not given.
    args.weather_regions = 3 if args.flight_count >= 3 else 1                            # Use 3 for three or more flights, otherwise 1.
if not math.isfinite(args.time_limit) or args.time_limit <= 0:                           # Reject a non-finite or non-positive time limit.
    parser.error("--time-limit must be finite and positive.")                            # Stop with a clear error message.
if not math.isfinite(args.holding_cost_factor) or args.holding_cost_factor < 0:          # Reject a non-finite or negative holding factor.
    parser.error("--holding-cost-factor must be finite and nonnegative.")                # Stop with a clear error message.
if args.weather_regions > args.flight_count:                                             # Reject more weather regions than flights.
    parser.error("Three weather regions require at least three aircraft.")               # Stop with a clear error message.
if (args.w3_window is not None or args.w3_match_w1_size) and args.weather_regions != 3:  # Reject W3 options unless three regions are used.
    parser.error("W3 options require three weather regions.")                            # Stop with a clear error message.
if args.w3_window is not None:                                                           # Check the W3 window if one was given.
    start, end = args.w3_window                                                          # Read its start and end times.
    if not all(math.isfinite(value) for value in (start, end)) or not 0 <= start < end:  # Reject non-finite, negative, or reversed times.
        parser.error("--w3-window requires finite seconds with 0 <= START < END.")       # Stop with a clear error message.

############
# 1. SETUP #
############
## 1.1 Set parameters
# Global parameters
DTW_LAT0, DTW_LON0 = 42.2125, -83.3534  # Projection origin (DTW airport) (Degrees)
FT2M               = 0.3048             # Feet → metres
NM2M               = 1852.0             # Nautical miles → metres

# Model parameters
TIMESTEP_DT     = 400.0                                                                         # Time step (s) — 400 s ≈ 6.7 min → gives 2-3 waypoints for typical ~15 min TRACON approach
N_STEPS_HORIZON = 6                                                                             # Leave time to hold and transit after the storm.
TIME_LIMIT = args.time_limit                                                                    # Preserve the copied 1200-second default.
MIP_GAP = 0.01                                                                                  # Accept a solution within a 1% gap.
HOLD_SPEED_MPS = 210.0 * NM2M / 3600.0                                                          # Holding speed: 210 kt converted to m/s.
HOLDING_PATTERN = 16                                                                            # FAA holding pattern whose basic area protects each hold.
HOLD_COST_FACTOR = args.holding_cost_factor                                                     # Multiplier for holding costs in the objective.
WEATHER_WINDOWS_S = [(400.0, 800.0), (800.0, 1200.0), (1000.0, 1500.0)][:args.weather_regions]  # Active time window (s) for each weather region.
if args.w3_window is not None:                                                                  # Apply a custom W3 window if one was given.
    WEATHER_WINDOWS_S[2] = tuple(args.w3_window)                                                # Replace W3's default window.
CWAM_AIRPORT, CWAM_STEP_MINUTES = "DTW", 5                                                      # CWAM airport and snapshot spacing (minutes).
CWAM_OPTIONS = {                                                                                # Same CWAM settings as 3_MILP_Serra's milp_multiple_Debug_SI.py.
    "radius_km": 300, "cell_size_km": 16,                                                       # Weather radius around DTW and grid cell size.
    "mask_probability_threshold": 0.6, "missing_data_policy": "infeasible",                     # Blocking threshold; treat missing data as blocked.
}                                                                                               # Finish the CWAM settings.

# Cost parameters
w_time      = 1.0   # Time cost weight (per active step × dt)
w_smooth    = 5e-7  # L1 displacement smoothness weight (m⁻¹)
w_accel     = 2e-3  # L1 heading-rate weight (second difference, m⁻¹) — high to keep MILP path smooth
w_dist      = 0.1   # Euclidean distance cost weight (m⁻¹ per step) — penalizes longer paths # NOTE: change to 0.2 for better performance
w_z         = 0.1   # Relative vertical vs horizontal penalty
w_descent   = 0     # Descent reward per metre (0 = disabled)
w_alt_final = 0     # Final-altitude penalty per metre (0 = disabled)
w_fuel = 25.0       # Set the fuel cost weight.

# Constraint parameters
BIG_M      = 1e7                                    # Large-M bound for conditional constraints.
SEP_HOR_M  = 500.0 * FT2M                           # Required horizontal separation, in metres.
SEP_VERT_M = 100.0 * FT2M                           # Required vertical separation, in metres.
VMAX_XY    = 300.0 * TIMESTEP_DT                    # Per-axis displacement cap per step, based on 300 m/s.
VMAX_Z     = (1000.0 / 60.0) * FT2M * TIMESTEP_DT   # Vertical displacement cap per step, based on 1000 ft/min.
VMIN_2D    = 120.0 * (NM2M / 3600.0) * TIMESTEP_DT  # Minimum horizontal travel per active step, based on 120 kt.
MAX_ACCEL_XY = 0.25 * 300.0 * TIMESTEP_DT           # Limit on horizontal displacement change between steps.

# Simplified flight physics parameters
GAMMA_MAX_TAN   = float(np.tan(5 * np.pi / 180))                                     # tan(5°) ≈ 0.0875 — max flight path angle
DELTA_SPEED_MAX = 0.5 * (300.0 * TIMESTEP_DT - 120.0 * (NM2M/3600.0) * TIMESTEP_DT)  # max speed Δ/step

# Aircraft parameters (used by downstream fuel analysis only)
S    = 122.6                                                   # Wing area (m²)
mtow = 70000                                                   # Max takeoff weight (kg)
tsfc = 0.00003                                                 # Thrust specific fuel consumption
cd0  = 0.02                                                    # Zero-lift drag coefficient
FUEL_AIRCRAFT = "B737"                                         # Use B737 fuel data for every flight.
FUEL_MASS_FRACTION = 0.8                                       # Use 80% of maximum takeoff mass.
fuel_table = FuelFlowTable(FUEL_AIRCRAFT, FUEL_MASS_FRACTION)  # Build the PWL fuel table.

## 1.2. Define STAR fixes — projected to (x, y) metres from DTW, altitude in metres
script_dir = Path(__file__).parent                                             # Folder containing this script.
star_fixes_xyz, x_vals, y_vals, z_vals_max, z_vals_min = load_star_fixes_xyz(  # Load STAR fix positions and altitude limits.
    script_dir / "Input" / "star_fixes.csv", DTW_LAT0, DTW_LON0)               # Read the STAR file and project it around DTW.

## 1.3. Cluster-based flight selection
QUERY_TIME         = "08:11"                                           # Set QUERY_TIME ("HH:MM" UTC) to automatically select all flights entering
CLUSTER_WINDOW_MIN = 15                                                # within CLUSTER_WINDOW_MIN of that time from entry_exit_points.csv.
_eep_csv  = Path(__file__).parent / "Input" / "entry_exit_points.csv"  # Path to the flight entry/exit data.

flights_to_optimize, _cluster, _t_start, _t_end, _span = select_cluster(  # Pick the flights entering near the query time.
    _eep_csv, QUERY_TIME, CLUSTER_WINDOW_MIN)                             # Use the data file, query time, and window.

# Override: restrict to a manual subset (set to None to use the full cluster)
FLIGHTS_SUBSET = ["DAL1120_KMSNtoKDTW", "DAL1655_KPHLtoKDTW", "EDV5018_CYULtoKDTW", "EDV5043_KOMAtoKDTW", "EDV5455_KGRBtoKDTW", "NKS1449_KFLLtoKDTW"]  # Fixed list of flights used in this experiment.
FLIGHTS_SUBSET = FLIGHTS_SUBSET[:args.flight_count]                                                                                                    # Keep only the requested number of flights.
if FLIGHTS_SUBSET:                                                                                                                                     # Filter the cluster if a subset is set.
    _cluster           = [(ac, t) for ac, t in _cluster if ac in FLIGHTS_SUBSET]                                                                       # Keep cluster entries that are in the subset.
    flights_to_optimize = [ac for ac in flights_to_optimize if ac in FLIGHTS_SUBSET]                                                                   # Keep flight IDs that are in the subset.
    if len(flights_to_optimize) != args.flight_count:                                                                                                  # Check that every requested flight was found.
        raise ValueError("The requested flight subset is not present in the selected cluster.")                                                        # Stop if any flight is missing.
    _t_start, _t_end   = _cluster[0][1], _cluster[-1][1]                                                                                               # Recompute the first and last entry times.
    _span              = (_t_end - _t_start).total_seconds() / 60                                                                                      # Recompute the time span in minutes.

## 1.4. Load flight data — positions converted to metres, altitude to metres
csv_path = script_dir / "Input" / "entry_exit_points.csv"                                   # Path to the flight entry/exit data.
grid_start = _t_start                                                                       # Start the shared clock at the first entry.
flights, GRID_EPOCH_UTC = load_flights_utc_xyz(                                             # Load the flights with positions in metres.
    csv_path, flights_to_optimize, TIMESTEP_DT, DTW_LAT0, DTW_LON0, grid_epoch=grid_start)  # Pass the file, flight list, step length, and map origin.
# Indices are local to each flight; entry_epoch_s retains its exact shared-clock offset.
flights["flight_entry_timestep"] = 0  # Every flight starts at its own step 0.

## 1.5. Determine time steps
N_steps, max_entry_k = compute_time_grid(flights, N_STEPS_HORIZON)                                                 # Count steps per flight and find the latest entry step.
_epoch_end_utc = GRID_EPOCH_UTC + pd.Timedelta(seconds=flights.entry_epoch_s.max() + (N_steps - 1) * TIMESTEP_DT)  # Latest time (UTC) covered by any flight's horizon.
N_flights = len(flights)                                                                                           # Number of flights in the model.

## 1.6. Build the shared weather scenario
aircraft = []                                                                                                         # Collect one record per flight.
for _, flight in flights.iterrows():                                                                                  # Visit each flight.
    nearest = int(np.argmin(np.hypot(np.asarray(x_vals) - flight.entry_x, np.asarray(y_vals) - flight.entry_y)))      # Find the STAR fix nearest to the entry point.
    aircraft.append({                                                                                                 # Add this flight's record.
        "acId": flight.acId, "acType": FUEL_AIRCRAFT, "entry_seconds": float(flight.entry_epoch_s),                   # Flight ID, aircraft type, and entry time offset.
        "entry_xyz_m": [float(flight.entry_x), float(flight.entry_y), float(flight.entry_z)],                         # Entry position (east, north, altitude) in metres.
        "star_fix": list(star_fixes_xyz)[nearest], "star_xy_m": [x_vals[nearest], y_vals[nearest]],                   # Nearest STAR fix name and its position.
        "star_altitude_bounds_m": [z_vals_min[nearest], z_vals_max[nearest]],                                         # Altitude limits of that STAR fix.
    })                                                                                                                # Finish this flight's record.
weather_origin = np.asarray(aircraft[0]["entry_xyz_m"][:2])                                                           # Weather reference origin: the first flight's entry point.
weather_direction = np.asarray(aircraft[0]["star_xy_m"]) - weather_origin                                             # Vector from that entry point to its nearest STAR.
route_length = float(np.linalg.norm(weather_direction))                                                               # Length of the reference route.
if route_length <= 0:                                                                                                 # Reject a zero-length reference route.
    raise ValueError("The weather reference route must have nonzero length.")                                         # Stop with a clear error message.
along = weather_direction / route_length                                                                              # Unit vector along the reference route.
weather_basis = np.column_stack([along, [-along[1], along[0]]])                                                       # Axes along and across the reference route.
weather_boxes = [[0.25 * route_length, -70000.0, 0.85 * route_length, 70000.0]]                                       # W1 box: 25%-85% along the route, 70 km to each side.
for flight in aircraft[1:args.weather_regions]:                                                                       # Add one box for each extra weather region.
    center = (0.5 * (np.asarray(flight["entry_xyz_m"][:2]) + np.asarray(flight["star_xy_m"]))                         # Midpoint of this flight's entry-to-STAR line,
              - weather_origin) @ weather_basis                                                                       # shifted and rotated into the weather axes.
    weather_boxes.append([float(center[0] - 25000), float(center[1] - 20000),                                         # Add a 50 km by 40 km box around it (lower corner).
                          float(center[0] + 25000), float(center[1] + 20000)])                                        # Upper corner of the same box.
if args.w3_match_w1_size:                                                                                             # Optionally resize W3 to match W1.
    w1, w3 = np.asarray(weather_boxes[0]), np.asarray(weather_boxes[2])                                               # Read the W1 and W3 boxes.
    center = (w3[:2] + w3[2:]) / 2                                                                                    # Keep W3's centre.
    half_size = (w1[2:] - w1[:2]) / 2                                                                                 # Take half of W1's width and height.
    weather_boxes[2] = np.r_[center - half_size, center + half_size].tolist()                                         # Rebuild W3 with W1's size around its own centre.
scenario = {                                                                                                          # Collect all shared scenario settings.
    "script": Path(__file__).name, "aircraft": aircraft, "acType": FUEL_AIRCRAFT,                                     # Script name, flight records, and aircraft type.
    "mass_fraction": FUEL_MASS_FRACTION, "entry_utc": GRID_EPOCH_UTC.isoformat(),                                     # Mass fraction and shared clock start (UTC).
    "time_step_seconds": TIMESTEP_DT, "horizon_intervals": N_steps - 1,                                               # Step length and number of intervals.
    "weather_enabled": args.weather_source == "synthetic", "weather_windows_s": WEATHER_WINDOWS_S,                    # Synthetic-weather switch and per-region time windows.
    "weather_source": args.weather_source, "holding_pattern": HOLDING_PATTERN,                                        # Weather the model avoids, and the FAA hold pattern.
    "weather_start_s": min(start for start, _ in WEATHER_WINDOWS_S),                                                  # Earliest weather start time.
    "weather_end_s": max(end for _, end in WEATHER_WINDOWS_S),                                                        # Latest weather end time.
    "weather_boxes_uv_m": weather_boxes, "origin_xy_m": weather_origin.tolist(),                                      # Weather boxes and their reference origin.
    "basis": weather_basis.tolist(), "clearance_m": 1000.0, "hold_speed_mps": HOLD_SPEED_MPS,                         # Weather axes, clearance, and holding speed.
    "hold_location_free": True, "hold_altitude_free": True, "entry_holding_allowed": True,                            # Holding may happen anywhere, at any altitude, including at entry.
    "holding_forced": False, "holding_cost_factor": HOLD_COST_FACTOR,                                                 # Holding is optional; record its cost factor.
    "horizontal_separation_m": SEP_HOR_M, "vertical_separation_m": SEP_VERT_M,                                        # Separation distances in metres.
    "objective_weights": {"time": w_time, "distance": w_dist, "fuel": w_fuel, "smoothness": 0.0,                      # Objective weights (smoothness is disabled).
                          "vertical": w_z, "heading": w_accel, "descent": w_descent, "final_altitude": w_alt_final},  # Remaining objective weights.
    "destination_policy": "Optimizer selects any STAR; nearest STAR only defines weather and initial hints.",         # Note that the solver picks the STAR.
    "star_candidates": star_fixes_xyz,                                                                                # All STAR fixes the solver may choose.
    "timing": "Local grid per flight, with exact shared-clock entry offsets.",                                        # Note how each flight's clock is defined.
}                                                                                                                     # Finish the scenario settings.

## 1.6b. Load CWAM weather for holds
cwam_frames = []                                                                                                     # CWAM snapshots as east/north boxes; empty with synthetic weather.
if args.weather_source == "cwam":                                                                                    # Only load CWAM when it is the weather source.
    sys.path.insert(0, str(script_dir.parent / "5_Weather"))                                                         # 5_Weather is not a package; cwam_milp lives there.
    from cwam_milp import load_weather_frames, project_weather_frames, utc_naive                                     # Shared CWAM loader, also used by the SI model.
    from Functions.utilities import _latlon_to_xy                                                                    # The model's own east/north projection.
    weather_start_utc = utc_naive(GRID_EPOCH_UTC.to_pydatetime())                                                    # First entry, as naive UTC.
    cwam_frames = project_weather_frames(                                                                            # Turn each blocked lat/lon cell into an east/north box
        load_weather_frames(weather_start_utc, utc_naive(_epoch_end_utc.to_pydatetime()),                            # around CWAM snapshots from first entry to the latest horizon end,
                            apt_code=CWAM_AIRPORT, step_minutes=CWAM_STEP_MINUTES,                                   # for DTW every CWAM_STEP_MINUTES,
                            cwam_options=CWAM_OPTIONS, reuse_existing=args.reuse_weather),                           # with these settings, optionally from saved output.
        lambda lat, lon: _latlon_to_xy(lat, lon, DTW_LAT0, DTW_LON0), origin=(DTW_LAT0, DTW_LON0))                   # Projection about DTW, as for flights and STARs.
    scenario.update(cwam_airport=CWAM_AIRPORT, cwam_step_minutes=CWAM_STEP_MINUTES,                                  # Record the CWAM settings
                    cwam_options=CWAM_OPTIONS, cwam_snapshots=len(cwam_frames))                                      # and how many snapshots were used.

## 1.7. Prepare output directory and save scenario
output_dir = args.output_dir or script_dir / "Output" / "v18_holding_comparison" / (         # Use the given output folder, or a new timestamped one.
    "v18.1_" + pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f"))                              # Timestamped folder name.
output_dir.mkdir(parents=True, exist_ok=False)                                               # Create the folder; fail if it already exists.
(output_dir / "scenario.json").write_text(json.dumps(scenario, indent=2), encoding="utf-8")  # Save the scenario as JSON.

## 1.8. Print problem setup summary
print(" === PROBLEM SETUP ===")  # Print the setup heading.

print(f"\n{'='*52}")                                                                                                     # Print a divider line.
print(f"  CLUSTER SELECTION  (query: {QUERY_TIME} UTC, window: {CLUSTER_WINDOW_MIN} min)")                               # Print the query time and window.
print(f"{'='*52}")                                                                                                       # Print a divider line.
print(f"  Time span : {_t_start.strftime('%Y-%m-%d %H:%M:%S')} → {_t_end.strftime('%H:%M:%S')} UTC  ({_span:.1f} min)")  # Print the first and last entry times.
print(f"  Flights   : {N_flights}")                                                                                      # Print the number of flights.

_utc_map = {ac: t.strftime('%H:%M:%S UTC') for ac, t in _cluster}                # Map acId → entry time for display
_flights_display = flights.copy()                                                # Add entry_utc column for display
_flights_display.insert(0, 'entry_utc', _flights_display['acId'].map(_utc_map))  # Add entry_utc column for display
print(f"{_flights_display.to_string(index=False)}")                              # Print the flight table.

print(f"{'='*52}\n")  # Print a divider line.

print(f"Shared UTC epoch: {GRID_EPOCH_UTC.strftime('%Y-%m-%d %H:%M:%S')} UTC (first entry)")                            # Print the shared clock start.
print(f"Grid step size  : {int(TIMESTEP_DT)}s  ({TIMESTEP_DT / 60:.0f} min per step)")                                  # Print the step length.
print(f"Time steps      : {N_steps} per flight; k=0 is each flight's own entry. Latest horizon end: {_epoch_end_utc}")  # Print the step count and horizon end.
print(f"max_entry_k={max_entry_k}, horizon={N_STEPS_HORIZON} extra steps...\n")                                         # Print the latest entry step and horizon length.
print(f"Hold envelope   : FAA pattern {HOLDING_PATTERN}, entered from the east; weather: {args.weather_source}"       # Print the hold envelope and weather source,
      + (" (holds only; transit legs have no weather constraint)\n" if args.weather_source == "cwam" else "\n"))        # and say that CWAM does not cover legs yet.


########################
# 2. MILP Optimization #
########################
print(" === MILP OPTIMIZATION ===")  # Print the optimization heading.
## 2.1. Create model
env = Env(empty=True)          # Create an unstarted Gurobi environment.
env.setParam("OutputFlag", 0)  # disable all output from Gurobi
env.start()                    # Start the Gurobi environment.

m = Model("mip1", env=env)                      # Create the optimization model.
m.Params.OutputFlag = 1                         # Turn on solver output for this model.
m.Params.NonConvex = 0                          # Require a linear MILP model.
m.Params.TimeLimit = TIME_LIMIT                 # Apply the solver time limit.
m.Params.MIPGap = MIP_GAP                       # Apply the target optimality gap.
m.Params.Threads = min(4, os.cpu_count() or 1)  # Use at most four CPU threads.
m.Params.OutputFlag = 1                         # Enable Gurobi logging.
m.Params.LogToConsole = 1                       # Print the solver log in the terminal.
#print("Model created...")

## 2.2. Create decision variables
## 2.2.1. Position and absolute-change variables
f_x = [m.addVars(range(N_steps), lb=-GRB.INFINITY, name=f"f{i}_x") for i in range(1, N_flights+1)]           # East  position (m)
f_y = [m.addVars(range(N_steps), lb=-GRB.INFINITY, name=f"f{i}_y") for i in range(1, N_flights+1)]           # North position (m)
f_z = [m.addVars(range(N_steps), ub=fuel_table.axes[1][-1], name=f"f{i}_z") for i in range(1, N_flights+1)]  # Keep altitude inside the fuel table.
u_x = [m.addVars(range(N_steps),                   name=f"uf{i}_x") for i in range(1, N_flights+1)]          # |Δeast|  per step (m)
u_y = [m.addVars(range(N_steps),                   name=f"uf{i}_y") for i in range(1, N_flights+1)]          # |Δnorth| per step (m)
u_z = [m.addVars(range(N_steps),                   name=f"uf{i}_z") for i in range(1, N_flights+1)]          # |Δalt|   per step (m)

## 2.2.2. STAR selection variables
fix_names = list(star_fixes_xyz)                                                            # Names of the STAR fixes.
n_fixes   = len(fix_names)                                                                  # Number of STAR fixes.
fix_sel = [m.addVars(n_fixes, vtype=GRB.BINARY, name=f"y{i+1}") for i in range(N_flights)]  # One yes/no choice per STAR fix for each flight.

## 2.2.3. Auxiliary, arrival, and holding variables
d_x, d_y, d_z   = [m.addVars(N_flights, N_steps, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=n) for n in ("dx",  "dy", "dz")]                      # Δx, Δy, Δz per step (m)
dd_x,   dd_y     = [m.addVars(N_flights, N_steps, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=n) for n in ("ddx", "ddy"     )]                     # Δ(Δx), Δ(Δy) — heading-rate proxy (m)
u_dd_x, u_dd_y   = [m.addVars(N_flights, N_steps, lb=0.0,           vtype=GRB.CONTINUOUS, name=n) for n in ("udx", "udy"     )]                     # |ddx|, |ddy| (m)
accel_cost, speed_2d = [m.addVars(N_flights, N_steps, lb=0.0,       vtype=GRB.CONTINUOUS, name=n) for n in ("accel_xy", "speed")]                   # heading-rate cost, 2D speed (m/step)
fix_reached, sep_bypass, fix_enters = [m.addVars(N_flights, N_steps, lb=0.0, vtype=GRB.BINARY, name=n) for n in ("is_end", "landed", "delta_end")]  # Arrival, separation-bypass, and arrival-transition flags.
    # Binary flags: fix_reached=1 if flight has reached its STAR fix, sep_bypass=1 if separation constraint is bypassed, fix_enters=1 if flight enters fix at that step
k_arrive = m.addVars(N_flights, lb=0, vtype=GRB.INTEGER, name="exit_k", ub=N_steps-1)    # Integer variable for the timestep at which each flight reaches its STAR fix (k_arrive)
hold = m.addVars(N_flights, N_steps, vtype=GRB.BINARY, name="hold_interval")             # 1 if an interval is a holding circuit.
route_inactive = m.addVars(N_flights, N_steps, vtype=GRB.BINARY, name="route_inactive")  # 1 if transit fuel is switched off for an interval.
hold_step_kg, hold_budgets = {}, []                                                      # Holding fuel per interval, and holding budget constraints.
for i in range(N_flights):                                                               # Visit each flight.
    m.addConstr(hold[i, 0] == 0)                                                         # No holding at step 0.
    m.addConstr(route_inactive[i, 0] == 1)                                               # No transit fuel at step 0.
    hold_budgets.append(m.addConstr(quicksum(hold[i, k] for k in range(N_steps)) <= 0,   # Cap this flight's number of holds (0 for now).
                                   name=f"holding_budget_{i}"))                          # Name of the budget constraint.
    for k in range(1, N_steps):                                                          # Visit each interval.
        hold[i, k].Start = 0                                                             # Starting guess: no holding.
        m.addConstr(hold[i, k] + fix_reached[i, k] <= 1)                                 # No holding once the flight has arrived.
        m.addConstr(route_inactive[i, k] == fix_reached[i, k-1] + hold[i, k])            # Transit is off when holding or already arrived.
        hold_step_kg[i, k] = add_hold_interval(                                          # Add the holding rules and fuel for this interval.
            m, hold[i, k], (f_x[i][k-1], f_y[i][k-1], f_z[i][k-1]),                      # Model, hold flag, and interval start position.
            (f_x[i][k], f_y[i][k], f_z[i][k]), fuel_table,                               # Interval end position and fuel table.
            HOLD_SPEED_MPS, TIMESTEP_DT, f"hold_{i}_{k}")                                # Holding speed, duration, and constraint name.
#print("Decision variables created...")

## 2.3. Initialize Gurobi with starting guesses
start_routes = {}                                                                                                           # Store simple routes used as solver hints.
for flight_index, flight in flights.iterrows():                                                                             # Create one hint for each flight.
    entry_step = int(flight['flight_entry_timestep'])                                                                       # Read when the flight enters.
    start = np.array([flight['entry_x'], flight['entry_y'], flight['entry_z']])                                             # Build the entry point.
    chosen = int(np.argmin(np.hypot(np.asarray(x_vals) - start[0], np.asarray(y_vals) - start[1])))                         # Pick the nearest STAR fix.
    start_altitude = z_vals_min[chosen] + (z_vals_max[chosen] - z_vals_min[chosen]) * (flight_index + 1) / (N_flights + 1)  # Give flights different final altitudes.
    finish = np.array([x_vals[chosen], y_vals[chosen], start_altitude])                                                     # Build the hinted final point.
    route = np.array([start + np.clip((step - entry_step) / (N_steps - 1 - entry_step), 0, 1) * (finish - start)            # Interpolate a straight route.
                      for step in range(N_steps)])                                                                          # Create a point at every time step.
    start_routes[flight_index] = route                                                                                      # Save the route for fuel hints.
    for step, point in enumerate(route):                                                                                    # Assign every hinted point.
        f_x[flight_index][step].Start, f_y[flight_index][step].Start, f_z[flight_index][step].Start = point                 # Hint the position.
        fix_reached[flight_index, step].Start = float(step == N_steps - 1)                                                  # Hint arrival at the final step.
        fix_enters[flight_index, step].Start = float(step == N_steps - 1)                                                   # Hint the arrival transition.
    for fix_index in range(n_fixes):                                                                                        # Hint the selected STAR fix.
        fix_sel[flight_index][fix_index].Start = float(fix_index == chosen)                                                 # Select only the nearest fix.
    k_arrive[flight_index].Start = N_steps - 1                                                                              # Hint the final arrival step.

## 2.4. Define objective function
obj = LinExpr()    # Start with an empty objective.
fuel_step_kg = {}  # Store fuel used by each flight segment.

for i in range(N_flights):                                   # Visit each flight.
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])  # Read this flight's entry step.
    
    for k in range(k_entry + 1, N_steps):                                                      # Visit each interval after entry.
        active = 1 - fix_reached[i, k-1]                                                       # Count the interval that reaches the fix.
        obj += w_time * TIMESTEP_DT * (active - (1 - HOLD_COST_FACTOR) * hold[i, k])           # Add time cost, scaled by the holding factor when holding.
        obj += HOLD_COST_FACTOR * (                                                            # Add holding costs, scaled by the holding factor.
            w_dist * HOLD_SPEED_MPS * TIMESTEP_DT * hold[i, k] + w_fuel * hold_step_kg[i, k])  # Holding circuit distance cost plus holding fuel cost.

        # Step differences and L1 absolutes — all in metres
        for diff, u, cur, prv in zip(                     # Loop over east, north, and altitude together.
            (d_x[i,k],      d_y[i,k],      d_z[i,k]   ),  # Position changes.
            (u_x[i][k-1],   u_y[i][k-1],   u_z[i][k-1]),  # Absolute position changes.
            (f_x[i][k],     f_y[i][k],     f_z[i][k]  ),  # Current positions.
            (f_x[i][k-1],   f_y[i][k-1],   f_z[i][k-1]),  # Previous positions.
        ):                                                # Finish the grouped inputs.
            m.addConstr(diff == cur - prv)                # Change = current minus previous position.
            m.addConstr(u    == abs_(diff))               # Absolute value of the change.

        segment_speed = add_horizontal_speed(m, d_x[i,k] / TIMESTEP_DT, d_y[i,k] / TIMESTEP_DT, f"speed_{i}_{k}")  # Approximate horizontal speed linearly.
        m.addConstr(speed_2d[i,k] == TIMESTEP_DT * segment_speed)                                                  # Convert speed back to distance per step.
        # obj += w_smooth * (u_x[i][k-1] + u_y[i][k-1] + w_z * u_z[i][k-1])    # Smoothness penalty (L1, m)
        obj += w_dist  * speed_2d[i,k]  # Distance penalty (Euclidean m/step)
        obj += w_descent * d_z[i, k]    # descent reward (d_z < 0 descending → reduces objective)

        reachable_change = (k - k_entry - 0.5) * VMAX_Z                                  # Find the reachable altitude change.
        altitude_bounds = (                                                              # Limit this segment's fuel-table altitude.
            max(0.0, flights.iloc[i]['entry_z'] - reachable_change),                     # Set its lowest reachable altitude.
            min(fuel_table.axes[1][-1], flights.iloc[i]['entry_z'] + reachable_change),  # Set its highest reachable altitude.
        )                                                                                # Finish the altitude bounds.
        before_start, after_start = start_routes[i][k-1], start_routes[i][k]             # Starting-guess points before and after this interval.
        start_velocity = (after_start - before_start) / TIMESTEP_DT                      # Starting-guess velocity.
        start_point = (                                                                  # Starting-guess fuel conditions.
            horizontal_speed_pwl(*start_velocity[:2]),                                   # Approximate horizontal speed.
            (before_start[2] + after_start[2]) / 2,                                      # Average altitude.
            start_velocity[2],                                                           # Vertical speed.
        )                                                                                # Finish the starting-guess conditions.
        fuel_step_kg[i, k] = fuel_table.add_segment(                                     # Add the PWL fuel constraints.
            m, speed_2d[i,k] / TIMESTEP_DT, (f_z[i][k-1] + f_z[i][k]) / 2,               # Pass speed and average altitude.
            d_z[i,k] / TIMESTEP_DT, route_inactive[i,k], TIMESTEP_DT,                    # Pass vertical speed, the inactive flag, and duration.
            f"fuel_{i}_{k}", altitude_bounds, start_point=start_point,                   # Pass the name, altitude bounds, and starting guess.
        )                                                                                # Finish this segment's fuel model.
        obj += w_fuel * fuel_step_kg[i, k]                                               # Add fuel cost to the objective.

        # Heading-rate penalty (k_entry+2 onward)
        if k >= k_entry + 2:                                                                           # Only from the second interval after entry.
            for dd, ud, df, dfp in zip(                                                                # Loop over east and north together.
                (dd_x[i,k],    dd_y[i,k]  ),                                                           # Changes in displacement.
                (u_dd_x[i,k],  u_dd_y[i,k]),                                                           # Absolute changes in displacement.
                (d_x[i,k],     d_y[i,k]   ),                                                           # Current displacements.
                (d_x[i,k-1],   d_y[i,k-1] ),                                                           # Previous displacements.
            ):                                                                                         # Finish the grouped inputs.
                m.addConstr(dd == df - dfp)                                                            # dd = Δ(Δx) = Δx[k] - Δx[k-1]
                m.addConstr(ud == abs_(dd))                                                            # ud = |dd| = |Δ(Δx)| = |Δx[k] - Δx[k-1]|
            hold_transition = m.addVar(vtype=GRB.BINARY, name=f"hold_transition_{i}_{k}")              # 1 if this or the previous interval is a hold.
            m.addGenConstrOr(hold_transition, [hold[i,k], hold[i,k-1]])                                # Define that flag as hold[k] OR hold[k-1].
            m.addGenConstrIndicator(hold_transition, 0, accel_cost[i,k] == u_dd_x[i,k] + u_dd_y[i,k])  # Away from holds: cost equals the displacement change.
            m.addGenConstrIndicator(hold_transition, 1, accel_cost[i,k] == 0)                          # Next to a hold: no heading cost.
            obj += w_accel * accel_cost[i,k]                                                           # Heading-rate penalty (m/step)

#print("Objective function created...")

## 2.5. Add model constraints
## 2.5.1. Keep each flight at its entry point until it enters
for i in range(N_flights):                                                               # Visit each flight.
    k_entry = flights.iloc[i]['flight_entry_timestep']                                   # Read this flight's entry step.
    for k in range(k_entry + 1):                                                         # Visit steps up to entry.
        m.addConstr(f_x[i][k] == flights.iloc[i]['entry_x'], f"c_pre_entry_x_{i}_t{k}")  # Fix east position at the entry point.
        m.addConstr(f_y[i][k] == flights.iloc[i]['entry_y'], f"c_pre_entry_y_{i}_t{k}")  # Fix north position at the entry point.
        m.addConstr(f_z[i][k] == flights.iloc[i]['entry_z'], f"c_pre_entry_z_{i}_t{k}")  # Fix altitude at the entry point.

## 2.5.2. Select a STAR fix and constrain the final position
for j in range(N_flights):                                                                            # Visit each flight.
    m.addConstr(quicksum(fix_sel[j][i] for i in range(n_fixes)) == 1, f"one_fix{j+1}")                # Choose exactly one STAR fix.
    m.addConstr(f_x[j][N_steps-1] == LinExpr(x_vals,     fix_sel[j].values()), f"x_choice{j+1}")      # Final east position equals the chosen fix.
    m.addConstr(f_y[j][N_steps-1] == LinExpr(y_vals,     fix_sel[j].values()), f"y_choice{j+1}")      # Final north position equals the chosen fix.
    m.addConstr(f_z[j][N_steps-1] <= LinExpr(z_vals_max, fix_sel[j].values()), f"z_choice_max{j+1}")  # Final altitude at or below the fix's upper limit.
    m.addConstr(f_z[j][N_steps-1] >= LinExpr(z_vals_min, fix_sel[j].values()), f"z_choice_min{j+1}")  # Final altitude at or above the fix's lower limit.
    obj += w_alt_final * f_z[j][N_steps-1]                                                            # penalize high final altitude (m)

## 2.5.3. Define arrival and post-arrival behavior
for i in range(N_flights):                              # Visit each flight.
    k_entry = flights.iloc[i]['flight_entry_timestep']  # Read this flight's entry step.

    # (1) Before entry: fix_reached must be 0
    for k in range(k_entry + 1):                                               # Visit steps up to entry.
        m.addConstr(fix_reached[i, k] == 0, f"fix_reached_pre_entry_{i}_{k}")  # Not arrived at entry.
        m.addConstr(fix_enters[i, k] == 0, f"fix_enters_pre_entry_{i}_{k}")    # No arrival transition at entry.
        m.addConstr(sep_bypass[i, k] == 0, f"separation_at_entry_{i}_{k}")     # Keep separation active before entry.

    # (2) After entry: fix_reached is monotone (0→1); position freezes once reached
    for k in range(k_entry + 1, N_steps):                                                          # Start arrival rules at the first route point.
        m.addConstr(sep_bypass[i, k] == fix_reached[i, k-1], f"separation_after_arrival_{i}_{k}")  # Bypass separation only after arrival.
        m.addConstr(fix_reached[i, k] >= fix_reached[i, k-1], f"fix_reached_monotone_{i}_{k}")     # Once arrived, stay arrived.
        m.addConstr((fix_reached[i, k] == 1) >> (f_x[i][k] == f_x[i][N_steps-1]))                  # After arrival, keep east position at the final point.
        m.addConstr((fix_reached[i, k] == 1) >> (f_y[i][k] == f_y[i][N_steps-1]))                  # After arrival, keep north position at the final point.
        m.addConstr((fix_reached[i, k] == 1) >> (f_z[i][k] == f_z[i][N_steps-1]))                  # After arrival, keep altitude at the final point.

    # (3) Encode 0→1 transition for k_arrive computation
    for k in range(k_entry + 1, N_steps):                                                                         # Visit each interval after entry.
        m.addConstr(fix_enters[i, k] >= fix_reached[i, k] - fix_reached[i, k-1], f"fix_enters_lb_{i}_{k}")        # Flag is 1 when arrival switches from 0 to 1.
        m.addConstr(fix_enters[i, k] <= fix_reached[i, k],                        f"fix_enters_ub_{i}_{k}")       # Flag can be 1 only if arrived now.
        m.addConstr(fix_enters[i, k] <= 1 - fix_reached[i, k-1],                  f"fix_enters_ub_prev_{i}_{k}")  # Flag can be 1 only if not arrived before.

    m.addConstr(                                                                             # Define the arrival step.
        k_arrive[i] == quicksum(k * fix_enters[i, k] for k in range(k_entry + 1, N_steps)),  # Arrival step = step where the transition happens.
        f"k_arrive_def_{i}"                                                                  # Name of this constraint.
    )                                                                                        # Finish the arrival-step constraint.

# (4) Every flight must arrive by final step
for i in range(N_flights):                                                    # Visit each flight.
    m.addConstr(fix_reached[i, N_steps-1] == 1, f"fix_reached_at_final_{i}")  # Require arrival by the last step.

## 2.5.4. Bound speed and per-step displacement
for i in range(N_flights):                                # Visit each flight.
    k_entry = flights.iloc[i]['flight_entry_timestep']    # Read this flight's entry step.
    for k in range(k_entry + 1, N_steps):                 # Visit each interval after entry.
        m.addConstr(f_x[i][k] - f_x[i][k-1] <=  VMAX_XY)  # Cap eastward movement per step.
        m.addConstr(f_y[i][k] - f_y[i][k-1] <=  VMAX_XY)  # Cap northward movement per step.
        m.addConstr(f_z[i][k] - f_z[i][k-1] <=  VMAX_Z)   # Cap climb per step.

        m.addConstr(f_x[i][k-1] - f_x[i][k] <=  VMAX_XY)  # Cap westward movement per step.
        m.addConstr(f_y[i][k-1] - f_y[i][k] <=  VMAX_XY)  # Cap southward movement per step.
        m.addConstr(f_z[i][k-1] - f_z[i][k] <=  VMAX_Z)   # Cap descent per step.
        # Minimum 2D speed while airborne (m/step)
        m.addConstr(speed_2d[i,k] >= VMIN_2D / NORM_COSINE * (1 - route_inactive[i,k]), f"min_speed_{i}_{k}")  # Require a minimum speed on active transit intervals.

## 2.5.5. Apply simplified flight-physics constraints
    # These ensure MILP waypoints are physically achievable by the NLP aerodynamic model. 
for i in range(N_flights):                                   # Visit each flight.
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])  # Read this flight's entry step.
    for k in range(k_entry + 1, N_steps):                    # Visit each interval after entry.
        # 1. Flight path angle coupling Prevents unrealistically steep climb / descent
        m.addConstr(                                                                  # Limit the climb angle.
            f_z[i][k] - f_z[i][k-1] <=  GAMMA_MAX_TAN * speed_2d[i,k] * NORM_COSINE,  # Correct for the PWL speed overestimate.
            f"fpa_up_{i}_{k}")                                                        # Climb flight path angle: |Δz| ≤ tan(5°) × speed_2d
        m.addConstr(                                                                  # Limit the descent angle.
            f_z[i][k-1] - f_z[i][k] <=  GAMMA_MAX_TAN * speed_2d[i,k] * NORM_COSINE,  # Correct for the PWL speed overestimate.
            f"fpa_down_{i}_{k}")                                                      # Descent flight path angle: |Δz| ≤ tan(5°) × speed_2d

        # 2. Speed consistency |speed_2d[k] - speed_2d[k-1]| ≤ DELTA_SPEED_MAX
            # Prevents step-to-step speed jumps the NLP aerodynamics cannot match.
        if k >= k_entry + 2:                                                                    # Only from the second interval after entry.
            bypass = BIG_M * (fix_reached[i,k] + fix_reached[i,k-1] + hold[i,k] + hold[i,k-1])  # Switch the limit off around arrival or next to a hold.
            m.addConstr(                                                                        # Limit speed increase between intervals.
                speed_2d[i,k] - speed_2d[i,k-1] <=  DELTA_SPEED_MAX + bypass,                   # Speed increase stays within the allowed change.
                f"speed_cons_up_{i}_{k}")                                                       # Name of this constraint.
            m.addConstr(                                                                        # Limit speed decrease between intervals.
                speed_2d[i,k-1] - speed_2d[i,k] <=  DELTA_SPEED_MAX + bypass,                   # Speed decrease stays within the allowed change.
                f"speed_cons_dn_{i}_{k}")                                                       # Name of this constraint.

## 2.5.6. Limit heading changes
for i in range(N_flights):                                                # Visit each flight.
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])               # Read this flight's entry step.
    for k in range(k_entry + 2, N_steps):                                 # Visit intervals from the second one after entry.
        heading_bound = MAX_ACCEL_XY + BIG_M * (hold[i,k] + hold[i,k-1])  # Turn limit, switched off next to a hold.
        m.addConstr(dd_x[i,k] <=  heading_bound, f"accel_x_ub_{i}_{k}")   # Upper limit on east displacement change.
        m.addConstr(dd_x[i,k] >= -heading_bound, f"accel_x_lb_{i}_{k}")   # Lower limit on east displacement change.
        m.addConstr(dd_y[i,k] <=  heading_bound, f"accel_y_ub_{i}_{k}")   # Upper limit on north displacement change.
        m.addConstr(dd_y[i,k] >= -heading_bound, f"accel_y_lb_{i}_{k}")   # Lower limit on north displacement change.

## 2.5.7. Enforce aircraft separation
# Use exact entry offsets and full holding envelopes rather than waypoint-only checks.
flight_variables = [                                                                               # Bundle each flight's variables for the helpers.
    ([f_x[i], f_y[i], f_z[i]], {k: fix_reached[i, k] for k in range(N_steps)},                     # Positions and arrival flags.
     {k: hold[i, k] for k in range(N_steps)}, {k: fuel_step_kg[i, k] for k in range(1, N_steps)},  # Hold flags and transit fuel.
     {k: hold_step_kg[i, k] for k in range(1, N_steps)})                                           # Holding fuel.
    for i in range(N_flights)                                                                      # Repeat for each flight.
]                                                                                                  # Finish the bundle.
add_separation(m, scenario, flight_variables)                                                      # Add separation rules between all flights.

## 2.5.8. Enforce weather protection during active intervals
for i, flight in flights.iterrows():                                                     # Visit each flight.
    for k in range(1, N_steps):                                                          # Visit each interval.
        for region, bounds in active_weather_cells(                                      # Find weather regions active during this interval.
                flight.entry_epoch_s + (k - 1) * TIMESTEP_DT,                            # Interval start on the shared clock.
                flight.entry_epoch_s + k * TIMESTEP_DT, scenario):                       # Interval end on the shared clock, and the scenario.
            add_weather_interval(                                                        # Keep this interval clear of the region.
                m, [(f_x[i][j], f_y[i][j]) for j in (k - 1, k)], hold[i, k],             # Model, interval end points, and hold flag.
                [bounds], weather_origin, weather_basis, HOLD_SPEED_MPS,                 # Region box, weather axes, and holding speed.
                TIMESTEP_DT, scenario["clearance_m"], f"weather_{i}_{k}_w{region + 1}",  # Duration, clearance, and constraint name,
                hold_bounds=hold_bounds_uv(scenario))                                    # and the FAA hold box.

## 2.5.9. Keep holds out of CWAM weather
if args.weather_source == "cwam":                                                                              # Only with CWAM as the weather source.
    for i, flight in flights.iterrows():                                                                       # Visit each flight.
        for k in range(1, N_steps):                                                                            # Visit each interval (a hold flies k-1 -> k).
            start = weather_start_utc + pd.Timedelta(seconds=flight.entry_epoch_s + (k - 1) * TIMESTEP_DT)     # Interval start, UTC.
            add_hold_cell_clearance(                                                                           # While holding, keep the hold envelope
                m, (f_x[i][k - 1], f_y[i][k - 1]), hold[i, k],                                                 # around the anchor (waypoint k-1)
                cells_overlapping(cwam_frames, start, start + pd.Timedelta(seconds=TIMESTEP_DT),               # out of every cell blocked during the interval,
                                  CWAM_STEP_MINUTES),                                                          # using each snapshot until the next one,
                *hold_bounds_xy(scenario), scenario["clearance_m"], f"cwam_hold_{i}_{k}")                      # with the weather clearance.

#print("Constraints created...")

###############
# 3. Run MILP #
###############
## 3.1. Solve holding-OFF and holding-ON cases
m.setObjective(obj, GRB.MINIMIZE)                                                                                     # Set the completed fuel-aware objective.
case_results, case_schedules = [], {}                                                                                 # Store results and schedules for both cases.
try:                                                                                                                  # Make sure Gurobi is released even after an error.
    for holding_enabled in (False, True):                                                                             # Solve holding OFF first, then holding ON.
        case_name = "holding_on" if holding_enabled else "holding_off"                                                # Name of this case.
        case_dir = output_dir / case_name                                                                             # Folder for this case.
        case_dir.mkdir()                                                                                              # Create the case folder.
        for budget in hold_budgets:                                                                                   # Visit each flight's holding budget.
            budget.RHS = N_steps - 1 if holding_enabled else 0                                                        # Allow holds when ON; forbid them when OFF.
        initialization_seconds = 0.0                                                                                  # Time spent finding a starting route.
        if not holding_enabled:                                                                                       # Only for the holding-OFF case.
            initialization_seconds = seed_geometric_start(m, min(30.0, TIME_LIMIT), case_dir / "initialization.log")  # Find a starting route (at most 30 s) and log it.
        m.Params.LogFile = str(case_dir / "solver.log")                                                               # Save the solver log in the case folder.
        weather_label = ", ".join(f"W{j + 1}: {start:g}-{end:g}s"                                                     # Describe the weather windows for printing.
                                  for j, (start, end) in enumerate(WEATHER_WINDOWS_S))                                # One label per weather region.
        print(f"\n=== {case_name.upper()} | same weather: {weather_label} since first entry ===")                     # Print the case heading.
        m.optimize()                                                                                                  # Solve the model.

        ### 3.2. Extract, validate, and save each case's results
        case_scenario = deepcopy(scenario)                                                                # Copy the scenario for this case.
        if m.SolCount > 0:                                                                                # Only if a solution was found.
            for i, flight in enumerate(case_scenario["aircraft"]):                                        # Visit each flight record.
                chosen = next(j for j in range(n_fixes) if fix_sel[i][j].X > 0.5)                         # Find the STAR fix the solver chose.
                flight.update(star_fix=fix_names[chosen], star_xy_m=[x_vals[chosen], y_vals[chosen]],     # Record the chosen fix and its position.
                              star_altitude_bounds_m=[z_vals_min[chosen], z_vals_max[chosen]])            # Record the chosen fix's altitude limits.
        result, schedules = write_case_output(                                                            # Check, summarize, and save this case's results.
            m, case_scenario, flight_variables, fuel_table, case_dir, holding_enabled,                    # Model, scenario, variables, fuel table, folder, and case flag.
            initialization_seconds=initialization_seconds,                                                # Time spent on the starting route.
            warm_start_labels=["holding_off_incumbent"] if holding_enabled else ["geometric_incumbent"])  # Label for the starting guess that was used.
        case_results.append(result)                                                                       # Keep this case's summary.
        case_schedules[case_name] = schedules                                                             # Keep this case's schedules.
        if not holding_enabled:                                                                           # After the holding-OFF solve only.
            for variable in m.getVars():                                                                  # Visit every model variable.
                variable.Start = variable.X                                                               # Reuse the OFF solution as the ON starting guess.

    ### 3.3. Write the holding-OFF/ON comparison
    write_comparison_output(scenario, case_results, case_schedules, output_dir)  # Write the OFF/ON comparison tables and plots.
finally:                                                                         # Always run the cleanup below.
    m.dispose()                                                                  # Release the model.
    env.dispose()                                                                # Release the Gurobi environment.