# Need to add separation constraint at the final step (which is the star fix)
"""
main_v15_holding.py - main_v15.py plus holding patterns, with collision
avoidance around each hold.

WHAT CHANGED VS main_v15.py (search for "HOLDING" to find each change):
  1. New yes/no variable hold[i,k]: aircraft i flies one holding lap during
     step (k-1 -> k) and ends where it started, so waypoint k = waypoint k-1.
  2. Rules that assume straight flight (min speed, speed change, turn limit,
     turn penalty) are switched off next to a hold. The lap's distance is
     added to the cost, since the waypoint itself doesn't move.
  3. Holding cube: while i holds, every other flying aircraft's leg over the
     same step must stay outside a box around i's anchor. The box fits the
     lap pointing any direction, plus the normal separation.
  4. Double cube: if two aircraft hold during the same step, their anchors
     must be far enough apart that the two laps can't touch.
  Both boxes reach only 100 ft above and below the anchor (laps are level),
  so holds can stack 100 ft apart. The box sizes are worked out in
  capsule_geometry_slope_holding.py.
  5. m.Params.NumericFocus = 3: without it Gurobi wrongly says the model is
     infeasible. See the comment where it is set.
  6. Hold boxes must not overlap CWAM's infeasible weather cells, checked
     against every 5-min weather snapshot during the hold (weather_cells.py,
     uses 5_Weather/cwam_weather.py and downloads radar data).

UNITS: metres, seconds, and metres per step throughout. Feet, knots and
nautical miles only appear in the conversion constants in 1.1.

PATHS: Functions/ and Input/ come from 8_Deliverable_Kuang (see KUANG_DIR).
Input/ needs entry_exit_points.csv and star_fixes.csv. To read them from a
different folder, set the FAA_INPUT_DIR environment variable.
"""
import sys
import os
from gurobipy import *
import numpy as np
import pandas as pd
from pathlib import Path

# HOLDING: use the shared Functions/ package and Input/ data from the Kuang
# deliverable, so there is no second copy here to go out of date.
KUANG_DIR = Path(__file__).resolve().parents[3] / "8_Deliverable_Kuang"
if not (KUANG_DIR / "Functions").is_dir():
    raise FileNotFoundError(f"Expected the shared Functions/ package at {KUANG_DIR / 'Functions'}")
sys.path.insert(0, str(KUANG_DIR))
INPUT_DIR = Path(os.environ.get("FAA_INPUT_DIR", KUANG_DIR / "Input"))

from capsule_geometry_slope_holding import (
    racetrack_dimensions, holding_cube_half_extents, add_holding_cube_clearance)
from weather_cells import (
    load_weather_frames, cell_to_xy_box, cells_during, add_hold_weather_clearance)
from Functions.fuel_model import *
from Functions.fuel_emission_analysis_main import analyze_optimized_trajectory_xyz
from Functions.utilities import (
    load_flights_utc_xyz, load_star_fixes_xyz, compute_time_grid,
    print_chosen_star_fixes_xyz, print_exit_times, print_flight_results,
    save_trajectory_csv_xyz, print_waypoint_table_xyz,
    print_separation_check_xyz, _cluster_flights_by_time, _find_cluster_for_query,
    select_cluster
)
# Clear terminal
os.system('cls' if os.name == 'nt' else 'clear')

############
# 1. SETUP #
############
## 1.1 Set parameters
# Global parameters
DTW_LAT0, DTW_LON0 = 42.2125, -83.3534     # Projection origin (DTW airport) (Degrees)
FT2M               = 0.3048                 # Feet → metres
NM2M               = 1852.0                 # Nautical miles → metres

# Model parameters
TIMESTEP_DT     = 400.0   # Time step (s) — 400 s ≈ 6.7 min → gives 2-3 waypoints for typical ~15 min TRACON approach
N_STEPS_HORIZON = 3       # Extra steps beyond last entry step

# Cost parameters
w_time      = 1.0         # Time cost weight (per active step × dt)
w_smooth    = 5e-7        # L1 displacement smoothness weight (m⁻¹)
w_accel     = 2e-3        # L1 heading-rate weight (second difference, m⁻¹) — high to keep MILP path smooth
w_dist      = 0.1         # Euclidean distance cost weight (m⁻¹ per step) — penalizes longer paths # NOTE: change to 0.2 for better performance
w_z         = 0.1         # Relative vertical vs horizontal penalty
w_descent   = 0           # Descent reward per metre (0 = disabled)
w_alt_final = 0           # Final-altitude penalty per metre (0 = disabled)

# Constraint parameters
BIG_M      = 1e7                                   # Disjunction constant (≫ max pos diff ~5×10⁵ m)
SEP_HOR_M  = 500.0 * FT2M                          # Horizontal separation (500 ft → 152.4 m)
SEP_VERT_M = 100.0 * FT2M                          # Vertical separation   (100 ft →  30.5 m)
VMAX_XY    = 300.0 * TIMESTEP_DT                   # Max horiz speed/step (300 m/s → 120 000 m/step)
VMAX_Z     = (1000.0 / 60.0) * FT2M * TIMESTEP_DT  # Max vert speed/step (1000 ft/min → 5.08 m/s → ~2032 m/step)
VMIN_2D    = 120.0 * (NM2M / 3600.0) * TIMESTEP_DT # Min 2D speed/step  (120 kts  → ~18 520 m/step)
MAX_ACCEL_XY = 0.25 * 300.0 * TIMESTEP_DT          # Max heading-change per step (m/step) (scales with timestep)

# Simplified flight physics parameters
GAMMA_MAX_TAN   = float(np.tan(5 * np.pi / 180))    # tan(5°) ≈ 0.0875 — max flight path angle
DELTA_SPEED_MAX = 0.5 * (300.0 * TIMESTEP_DT - 120.0 * (NM2M/3600.0) * TIMESTEP_DT)  # max speed Δ/step

# HOLDING parameters ---------------------------------------------------------
# The optimizer decides when each aircraft holds (hold[i,k] below).
# Set HOLDING_ENABLED = False to turn holding off and get main_v15.py back.
HOLDING_ENABLED = True
HOLD_SPEED_MPS  = 210.0 * NM2M / 3600.0    # Holding speed: 210 kt = 108.03 m/s (same as v18.1)

# One hold = one lap per time step, so the lap is 210 kt x 400 s = 43,213 m
# long, which makes a 17,681 m x 6,878 m racetrack. Note: changing
# TIMESTEP_DT changes the racetrack size too.
HOLD_LENGTH_M, HOLD_WIDTH_M, HOLD_LEG_M, HOLD_TURN_RADIUS_M = racetrack_dimensions(
    HOLD_SPEED_MPS, TIMESTEP_DT)

# Box sizes (computed further down, once the SEP_* constants exist):
#   Holding cube - one aircraft holds:
#     width  = 2 x (17,681 m + 500 ft) = 35.67 km
#     height = 2 x 100 ft = 200 ft   -> others may pass 100 ft above or below
#   Double cube - two aircraft hold during the same step (between anchors):
#     width  = 2 x (2 x 17,681 m + 500 ft) = 71.03 km
#     height = 200 ft                -> two holds may stack 100 ft apart
# "Cube" is just the name; both are wide, flat boxes.

# Aircraft parameters (used by downstream fuel analysis only)
S    = 122.6    # Wing area (m²)
mtow = 70000    # Max takeoff weight (kg)
tsfc = 0.00003  # Thrust specific fuel consumption
cd0  = 0.02     # Zero-lift drag coefficient

# HOLDING box sizes (metres), see the block above.
HOLD_CUBE_HALF_XY_M, HOLD_CUBE_HALF_Z_M = holding_cube_half_extents(
    HOLD_LENGTH_M, SEP_HOR_M, SEP_VERT_M, num_holding_aircraft=1)  # one aircraft holds
HOLD_PAIR_HALF_XY_M, HOLD_PAIR_HALF_Z_M = holding_cube_half_extents(
    HOLD_LENGTH_M, SEP_HOR_M, SEP_VERT_M, num_holding_aircraft=2)  # both aircraft hold

# HOLDING + WEATHER: hold boxes must not overlap CWAM's infeasible weather
# cells. Same CWAM settings as milp_multiple_Debug.py. Loading downloads radar
# data, so set HOLD_WEATHER_ENABLED = False to run without it.
HOLD_WEATHER_ENABLED = True
WEATHER_STEP_MINUTES = 5
CWAM_OPTIONS = {
    "radius_km": 300,
    "cell_size_km": 16,
    "mask_probability_threshold": 0.6,
    "missing_data_policy": "infeasible",
}

## 1.2. Define STAR fixes — projected to (x, y) metres from DTW, altitude in metres
script_dir = Path(__file__).parent
star_fixes_xyz, x_vals, y_vals, z_vals_max, z_vals_min = load_star_fixes_xyz(
    INPUT_DIR / "star_fixes.csv", DTW_LAT0, DTW_LON0)

## 1.3. Cluster-based flight selection
QUERY_TIME         = "08:11"   # Set QUERY_TIME ("HH:MM" UTC) to automatically select all flights entering
CLUSTER_WINDOW_MIN = 15        # within CLUSTER_WINDOW_MIN of that time from entry_exit_points.csv.
_eep_csv  = INPUT_DIR / "entry_exit_points.csv"

flights_to_optimize, _cluster, _t_start, _t_end, _span = select_cluster(
    _eep_csv, QUERY_TIME, CLUSTER_WINDOW_MIN)

# Override: restrict to a manual subset (set to None to use the full cluster)
FLIGHTS_SUBSET = ["DAL1120_KMSNtoKDTW", "DAL1655_KPHLtoKDTW", "EDV5018_CYULtoKDTW", "EDV5043_KOMAtoKDTW", "EDV5455_KGRBtoKDTW", "NKS1449_KFLLtoKDTW"]
if FLIGHTS_SUBSET:
    _cluster           = [(ac, t) for ac, t in _cluster if ac in FLIGHTS_SUBSET]
    flights_to_optimize = [ac for ac in flights_to_optimize if ac in FLIGHTS_SUBSET]
    _t_start, _t_end   = _cluster[0][1], _cluster[-1][1]
    _span              = (_t_end - _t_start).total_seconds() / 60

## 1.4. Load flight data — positions converted to metres, altitude to metres
csv_path = INPUT_DIR / "entry_exit_points.csv"
flights, GRID_EPOCH_UTC = load_flights_utc_xyz(
    csv_path, flights_to_optimize, TIMESTEP_DT, DTW_LAT0, DTW_LON0)

## 1.5. Determine time steps
N_steps, max_entry_k = compute_time_grid(flights, N_STEPS_HORIZON)
_epoch_end_utc = GRID_EPOCH_UTC + pd.Timedelta(seconds=(N_steps - 1) * TIMESTEP_DT)
N_flights = len(flights)

## 1.5b. HOLDING + WEATHER: load CWAM's infeasible cells for the whole time
## grid and convert each one to an x/y box in metres.
weather_frames_xy = []
if HOLDING_ENABLED and HOLD_WEATHER_ENABLED:
    weather_frames_xy = [
        (stamp, tuple(cell_to_xy_box(cell, DTW_LAT0, DTW_LON0) for cell in cells))
        for stamp, cells in load_weather_frames(
            GRID_EPOCH_UTC.to_pydatetime(), _epoch_end_utc.to_pydatetime(), apt_code="DTW",
            step_minutes=WEATHER_STEP_MINUTES, cwam_options=CWAM_OPTIONS)]

## 1.6. Print problem setup summary
print(" === PROBLEM SETUP ===")

print(f"\n{'='*52}")
print(f"  CLUSTER SELECTION  (query: {QUERY_TIME} UTC, window: {CLUSTER_WINDOW_MIN} min)")
print(f"{'='*52}")
print(f"  Time span : {_t_start.strftime('%Y-%m-%d %H:%M:%S')} → {_t_end.strftime('%H:%M:%S')} UTC  ({_span:.1f} min)")
print(f"  Flights   : {N_flights}")

_utc_map = {ac: t.strftime('%H:%M:%S UTC') for ac, t in _cluster} # Map acId → entry time for display
_flights_display = flights.copy() # Add entry_utc column for display
_flights_display.insert(0, 'entry_utc', _flights_display['acId'].map(_utc_map)) # Add entry_utc column for display
print(f"{_flights_display.to_string(index=False)}")

print(f"{'='*52}\n")

print(f"UTC grid epoch  : {GRID_EPOCH_UTC.strftime('%Y-%m-%d %H:%M:%S')} UTC (k=0)")
print(f"Grid step size  : {int(TIMESTEP_DT)}s  ({TIMESTEP_DT / 60:.0f} min per step)")
print(f"Time steps      : {N_steps}  (k=0 → {GRID_EPOCH_UTC.strftime('%H:%M')} UTC, k={N_steps-1} → {_epoch_end_utc.strftime('%H:%M')} UTC)")
print(f"max_entry_k={max_entry_k}, horizon={N_STEPS_HORIZON} extra steps...\n")
print(f"Holding         : {'ENABLED' if HOLDING_ENABLED else 'disabled'} at {HOLD_SPEED_MPS:.2f} m/s")
print(f"Racetrack       : {HOLD_LENGTH_M:,.0f} m x {HOLD_WIDTH_M:,.0f} m "
      f"(leg {HOLD_LEG_M:,.0f} m, turn radius {HOLD_TURN_RADIUS_M:,.0f} m)")
print(f"Holding cube    : {2*HOLD_CUBE_HALF_XY_M:,.0f} m (x) x {2*HOLD_CUBE_HALF_XY_M:,.0f} m (y) "
      f"x {2*HOLD_CUBE_HALF_Z_M:,.0f} m (z), centered on the hold anchor")
print(f"Double cube     : {2*HOLD_PAIR_HALF_XY_M:,.0f} m (x) x {2*HOLD_PAIR_HALF_XY_M:,.0f} m (y) "
      f"x {2*HOLD_PAIR_HALF_Z_M:,.0f} m (z), between anchors of simultaneous holds\n")


########################
# 2. MILP Optimization #
########################
print(" === MILP OPTIMIZATION ===")
# 2.1. Create model
env = Env(empty=True)
env.setParam("OutputFlag", 0)   # disable all output from Gurobi
env.start()

m = Model("mip1", env=env)

# HOLDING: NumericFocus = 3 tells Gurobi to be extra careful with numbers.
# It's needed for correct answers, not speed: with the default setting,
# Gurobi called the holding model infeasible even though valid solutions
# existed (the same model with holding turned off solved fine).
#   - Cause: not pinned down. Smaller big-M values, tighter variable bounds,
#     and rewriting the hold rules without indicators did not fix it. Main
#     suspect: the speed equation (speed^2 = dx^2 + dy^2) combined with the
#     hold rules.
#   - Cost: slower solves. In a 180 s test the best solution was about as
#     good, but took ~3x longer to find.
# If the model is reformulated later, try removing this line and re-test.
m.Params.NumericFocus = 3
#print("Model created...")

# 2.2. Create decision variables
# i) Position variables: x = east (m), y = north (m) from DTW; z = altitude (m MSL)
f_x = [m.addVars(range(N_steps), lb=-GRB.INFINITY, name=f"f{i}_x") for i in range(1, N_flights+1)] # East  position (m)
f_y = [m.addVars(range(N_steps), lb=-GRB.INFINITY, name=f"f{i}_y") for i in range(1, N_flights+1)] # North position (m)
f_z = [m.addVars(range(N_steps),                   name=f"f{i}_z") for i in range(1, N_flights+1)] # Altitude (m MSL)
u_x = [m.addVars(range(N_steps),                   name=f"uf{i}_x") for i in range(1, N_flights+1)] # |Δeast|  per step (m)
u_y = [m.addVars(range(N_steps),                   name=f"uf{i}_y") for i in range(1, N_flights+1)] # |Δnorth| per step (m)
u_z = [m.addVars(range(N_steps),                   name=f"uf{i}_z") for i in range(1, N_flights+1)] # |Δalt|   per step (m)

# ii) STAR fix selection (binary)
fix_names = list(star_fixes_xyz)
n_fixes   = len(fix_names)
fix_sel = [m.addVars(n_fixes, vtype=GRB.BINARY, name=f"y{i+1}") for i in range(N_flights)]

# iii) Auxiliary variables
d_x, d_y, d_z   = [m.addVars(N_flights, N_steps, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=n) for n in ("dx",  "dy", "dz")]  # Δx, Δy, Δz per step (m)
dd_x,   dd_y     = [m.addVars(N_flights, N_steps, lb=-GRB.INFINITY, vtype=GRB.CONTINUOUS, name=n) for n in ("ddx", "ddy"     )]  # Δ(Δx), Δ(Δy) — heading-rate proxy (m)
u_dd_x, u_dd_y   = [m.addVars(N_flights, N_steps, lb=0.0,           vtype=GRB.CONTINUOUS, name=n) for n in ("udx", "udy"     )]  # |ddx|, |ddy| (m)
accel_cost, speed_2d = [m.addVars(N_flights, N_steps, lb=0.0,       vtype=GRB.CONTINUOUS, name=n) for n in ("accel_xy", "speed")]  # heading-rate cost, 2D speed (m/step)
fix_reached, fix_enters = [m.addVars(N_flights, N_steps, lb=0.0, vtype=GRB.BINARY, name=n) for n in ("is_end", "delta_end")]
    # Binary flags: fix_reached=1 if flight has reached its STAR fix (also bypasses separation once landed), fix_enters=1 if flight enters fix at that step
k_arrive = m.addVars(N_flights, lb=0, vtype=GRB.INTEGER, name="exit_k", ub=N_steps-1) # Integer variable for the timestep at which each flight reaches its STAR fix (k_arrive)

# iv) HOLDING: hold[i,k] = 1 means aircraft i flies one holding lap during
#     step (k-1 -> k), starting and ending at waypoint k-1 (its "anchor").
#     Named by the step it ends on (k), as in v18.1. Its rules are in 2.4 (viii).
hold = m.addVars(N_flights, N_steps, vtype=GRB.BINARY, name="hold")
#print("Decision variables created...")

# 2.3. Define Objective Function
obj = LinExpr()

for i in range(N_flights):
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])
    
    for k in range(k_entry + 1, N_steps):
        active = 1 - fix_reached[i, k]                  # 1 while airborne, 0 after arrival
        obj += w_time * TIMESTEP_DT * active            # penalize each active step → minimizes flight time

        # Step differences and L1 absolutes — all in metres
        for diff, u, cur, prv in zip(
            (d_x[i,k],      d_y[i,k],      d_z[i,k]   ),
            (u_x[i][k-1],   u_y[i][k-1],   u_z[i][k-1]),
            (f_x[i][k],     f_y[i][k],     f_z[i][k]  ),
            (f_x[i][k-1],   f_y[i][k-1],   f_z[i][k-1]),
        ):
            m.addConstr(diff == cur - prv)
            m.addConstr(u    == abs_(diff))

        m.addConstr(speed_2d[i,k]**2 == d_x[i,k]**2 + d_y[i,k]**2)
        obj += w_smooth * (u_x[i][k-1] + u_y[i][k-1] + w_z * u_z[i][k-1])    # Smoothness penalty (L1, m)
        obj += w_dist  * speed_2d[i,k]                                       # Distance penalty (Euclidean m/step)
        obj += w_descent * d_z[i, k]                                         # descent reward (d_z < 0 descending → reduces objective)
        # HOLDING: the waypoint doesn't move during a hold, so speed_2d is 0,
        # but the aircraft still flies a full lap. Add that distance to the cost.
        # (Time is already charged: a holding aircraft hasn't arrived yet.)
        obj += w_dist * HOLD_SPEED_MPS * TIMESTEP_DT * hold[i, k]

        # Heading-rate penalty (k_entry+2 onward)
        if k >= k_entry + 2:
            for dd, ud, df, dfp in zip(
                (dd_x[i,k],    dd_y[i,k]  ),
                (u_dd_x[i,k],  u_dd_y[i,k]),
                (d_x[i,k],     d_y[i,k]   ),
                (d_x[i,k-1],   d_y[i,k-1] ),
            ):
                m.addConstr(dd == df - dfp) # dd = Δ(Δx) = Δx[k] - Δx[k-1]
                m.addConstr(ud == abs_(dd)) # ud = |dd| = |Δ(Δx)| = |Δx[k] - Δx[k-1]|
            # HOLDING: next to a hold, the change-of-direction math compares a
            # real leg with a zero-length one, which means nothing. So skip the
            # turn penalty on any step next to a hold (as in v18.1).
            # accel_cost is minimized and >= 0, so it settles at the penalty,
            # or at 0 when the big-M term switches the lower bound off.
            m.addConstr(accel_cost[i,k] >= u_dd_x[i,k] + u_dd_y[i,k] - BIG_M * (hold[i,k] + hold[i,k-1]),
                        f"accel_cost_{i}_{k}") # Heading-rate penalty (m/step)
            obj += w_accel * accel_cost[i,k] # Heading-rate penalty (m/step)

m.setObjective(obj, GRB.MINIMIZE)
#print("Objective function created...")

# 2.4. Define constraints
# i) Entry point constraints (hold each flight at its entry position until k_entry)
for i in range(N_flights):
    k_entry = flights.iloc[i]['flight_entry_timestep']
    for k in range(k_entry + 1):
        m.addConstr(f_x[i][k] == flights.iloc[i]['entry_x'], f"c_pre_entry_x_{i}_t{k}")
        m.addConstr(f_y[i][k] == flights.iloc[i]['entry_y'], f"c_pre_entry_y_{i}_t{k}")
        m.addConstr(f_z[i][k] == flights.iloc[i]['entry_z'], f"c_pre_entry_z_{i}_t{k}")

# ii) STAR fix (exit point) constraints — pin final position to one chosen fix (metres)
for j in range(N_flights):
    m.addConstr(quicksum(fix_sel[j][i] for i in range(n_fixes)) == 1, f"one_fix{j+1}")
    m.addConstr(f_x[j][N_steps-1] == LinExpr(x_vals,     fix_sel[j].values()), f"x_choice{j+1}")
    m.addConstr(f_y[j][N_steps-1] == LinExpr(y_vals,     fix_sel[j].values()), f"y_choice{j+1}")
    m.addConstr(f_z[j][N_steps-1] <= LinExpr(z_vals_max, fix_sel[j].values()), f"z_choice_max{j+1}")
    m.addConstr(f_z[j][N_steps-1] >= LinExpr(z_vals_min, fix_sel[j].values()), f"z_choice_min{j+1}")
    obj += w_alt_final * f_z[j][N_steps-1]  # penalize high final altitude (m)

# iii) Arrival flag (fix_reached / fix_enters) logic
for i in range(N_flights):
    k_entry = flights.iloc[i]['flight_entry_timestep']

    # (1) Before entry: fix_reached must be 0
    for k in range(k_entry + 1):
        m.addConstr(fix_reached[i, k] == 0, f"fix_reached_pre_entry_{i}_{k}")
        m.addConstr(fix_enters[i, k] == 0, f"fix_enters_pre_entry_{i}_{k}")

    # (2) After entry: fix_reached is monotone (0→1); position freezes once reached
    for k in range(k_entry + 2, N_steps):
        m.addConstr(fix_reached[i, k] >= fix_reached[i, k-1], f"fix_reached_monotone_{i}_{k}")
        # Once reached, the position equals the STAR fix (k = N_steps-1).
        # Each "==" is written as two big-M inequalities.
        for f in (f_x[i], f_y[i], f_z[i]):
            m.addConstr(f[k] - f[N_steps-1] <=  BIG_M * (1 - fix_reached[i, k]))
            m.addConstr(f[k] - f[N_steps-1] >= -BIG_M * (1 - fix_reached[i, k]))

    # (3) Encode 0→1 transition for k_arrive computation
    for k in range(k_entry + 1, N_steps):
        m.addConstr(fix_enters[i, k] >= fix_reached[i, k] - fix_reached[i, k-1], f"fix_enters_lb_{i}_{k}")
        m.addConstr(fix_enters[i, k] <= fix_reached[i, k],                        f"fix_enters_ub_{i}_{k}")
        m.addConstr(fix_enters[i, k] <= 1 - fix_reached[i, k-1],                  f"fix_enters_ub_prev_{i}_{k}")

    m.addConstr(
        k_arrive[i] == quicksum(k * fix_enters[i, k] for k in range(k_entry + 1, N_steps)),
        f"k_arrive_def_{i}"
    )

# (4) Every flight must arrive by final step
for i in range(N_flights):
    m.addConstr(fix_reached[i, N_steps-1] == 1, f"fix_reached_at_final_{i}")

# iv) Max speed constraints — bound per-step displacement in metres
for i in range(N_flights):
    k_entry = flights.iloc[i]['flight_entry_timestep']
    for k in range(k_entry + 1, N_steps):
        m.addConstr(f_x[i][k] - f_x[i][k-1] <=  VMAX_XY)
        m.addConstr(f_y[i][k] - f_y[i][k-1] <=  VMAX_XY)
        m.addConstr(f_z[i][k] - f_z[i][k-1] <=  VMAX_Z)

        m.addConstr(f_x[i][k-1] - f_x[i][k] <=  VMAX_XY)
        m.addConstr(f_y[i][k-1] - f_y[i][k] <=  VMAX_XY)
        m.addConstr(f_z[i][k-1] - f_z[i][k] <=  VMAX_Z)
        # Minimum 2D speed while airborne (m/step)
        # HOLDING: a holding aircraft ends where it started (zero distance),
        # but it is still flying, so the minimum-speed rule doesn't apply.
        m.addConstr(speed_2d[i,k] >= VMIN_2D * (1 - fix_reached[i,k] - hold[i,k]), f"min_speed_{i}_{k}")

# vi) Simplified flight physics constraints
    # These ensure MILP waypoints are physically achievable by the NLP aerodynamic model. 
for i in range(N_flights):
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])
    for k in range(k_entry + 1, N_steps):
        # 1. Flight path angle coupling Prevents unrealistically steep climb / descent
        m.addConstr(
            f_z[i][k] - f_z[i][k-1] <=  GAMMA_MAX_TAN * speed_2d[i,k],
            f"fpa_up_{i}_{k}") # Climb flight path angle: |Δz| ≤ tan(5°) × speed_2d
        m.addConstr(
            f_z[i][k-1] - f_z[i][k] <=  GAMMA_MAX_TAN * speed_2d[i,k],
            f"fpa_down_{i}_{k}") # Descent flight path angle: |Δz| ≤ tan(5°) × speed_2d 

        # 2. Speed consistency |speed_2d[k] - speed_2d[k-1]| ≤ DELTA_SPEED_MAX
            # Prevents step-to-step speed jumps the NLP aerodynamics cannot match.
        if k >= k_entry + 2:
            # HOLDING: a hold step has zero distance, which isn't a real
            # slow-down, so skip this rule next to a hold (as in v18.1).
            bypass = BIG_M * (fix_reached[i,k] + fix_reached[i,k-1] + hold[i,k] + hold[i,k-1])
            m.addConstr(
                speed_2d[i,k] - speed_2d[i,k-1] <=  DELTA_SPEED_MAX + bypass,
                f"speed_cons_up_{i}_{k}")
            m.addConstr(
                speed_2d[i,k-1] - speed_2d[i,k] <=  DELTA_SPEED_MAX + bypass,
                f"speed_cons_dn_{i}_{k}")

# vii) Hard heading-change bound — prevents physically impossible sharp turns
for i in range(N_flights):
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])
    for k in range(k_entry + 2, N_steps):
        # HOLDING: skip the turn limit next to a hold, same reason as the turn penalty.
        heading_bound = MAX_ACCEL_XY + BIG_M * (hold[i,k] + hold[i,k-1])
        m.addConstr(dd_x[i,k] <=  heading_bound, f"accel_x_ub_{i}_{k}")
        m.addConstr(dd_x[i,k] >= -heading_bound, f"accel_x_lb_{i}_{k}")
        m.addConstr(dd_y[i,k] <=  heading_bound, f"accel_y_ub_{i}_{k}")
        m.addConstr(dd_y[i,k] >= -heading_bound, f"accel_y_lb_{i}_{k}")

# v) Separation constraints — all thresholds in metres
# Axis-aligned box: 4 horizontal + 2 vertical = 6 binary vars per pair/step
for k in range(N_steps):
    for i in range(N_flights - 1):
        for j in range(i + 1, N_flights):
            if k >= flights.iloc[i]['flight_entry_timestep'] and k >= flights.iloc[j]['flight_entry_timestep']:
                bin_vars = m.addVars(range(6), name=f'bin_{i}_{j}_{k}', vtype=GRB.BINARY)

                m.addConstr(f_x[i][k] - f_x[j][k] >= SEP_HOR_M  - BIG_M*(1 - bin_vars[0]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])
                m.addConstr(f_y[i][k] - f_y[j][k] >= SEP_HOR_M  - BIG_M*(1 - bin_vars[1]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])
                m.addConstr(f_z[i][k] - f_z[j][k] >= SEP_VERT_M - BIG_M*(1 - bin_vars[2]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])
                m.addConstr(f_x[j][k] - f_x[i][k] >= SEP_HOR_M  - BIG_M*(1 - bin_vars[3]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])
                m.addConstr(f_y[j][k] - f_y[i][k] >= SEP_HOR_M  - BIG_M*(1 - bin_vars[4]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])
                m.addConstr(f_z[j][k] - f_z[i][k] >= SEP_VERT_M - BIG_M*(1 - bin_vars[5]) - BIG_M*fix_reached[i, k] - BIG_M*fix_reached[j, k])

                m.addConstr(bin_vars[0]+bin_vars[1]+bin_vars[2]+bin_vars[3]+bin_vars[4]+bin_vars[5] >= 1)

# viii) HOLDING: rules for hold[i,k] itself
for i in range(N_flights):
    k_entry = int(flights.iloc[i]['flight_entry_timestep'])
    for k in range(N_steps):
        if not HOLDING_ENABLED or k <= k_entry:
            # Step (k-1 -> k) ends at or before the aircraft's entry, so it
            # isn't in the airspace yet and can't hold. (It may hold in its
            # first step after entry, as in v18.1.)
            m.addConstr(hold[i, k] == 0, f"hold_off_{i}_{k}")
            continue
        # Can't hold on the step where it reaches its STAR fix, or after.
        m.addConstr(hold[i, k] + fix_reached[i, k] <= 1, f"hold_not_arrived_{i}_{k}")
        # A lap ends where it started: waypoint k = waypoint k-1.
        # The holding cube below depends on this.
        # Each "==" is written as two big-M inequalities.
        for axis, f in zip("xyz", (f_x[i], f_y[i], f_z[i])):
            m.addConstr(f[k] - f[k-1] <=  BIG_M * (1 - hold[i, k]), f"hold_closed_{axis}_hi_{i}_{k}")
            m.addConstr(f[k] - f[k-1] >= -BIG_M * (1 - hold[i, k]), f"hold_closed_{axis}_lo_{i}_{k}")

# ix) HOLDING CUBE: keep other aircraft's legs out of a hold's box.
# This is on top of the normal separation box in (v), not instead of it.
#
# While i holds during step (k-1 -> k), every other aircraft j flies a straight
# leg from its waypoint k-1 to its waypoint k. That whole leg must stay outside
# the box around i's anchor (waypoint k-1). Both ends of the leg are checked
# against the same side of the box, which keeps the whole line out (see
# "Checking legs" in capsule_geometry_slope_holding.py).
#
# Details:
#   - If j only enters the airspace at step k, it has no leg yet, so we just
#     check its entry point.
#   - The rule is on when i holds AND j hadn't reached its STAR fix by step
#     k-1:  active = hold[i,k] - fix_reached[j,k-1].
#     We use k-1 (not k) so j's last leg into its STAR fix is still checked:
#     j is still flying in the pre-TRACON region during it. Same rule as v16.2.
#     (Box (v) uses k, so it skips that last leg. That's v15's original
#     behaviour and is intentionally left as is.)
#   - Both orders are added, because "i holds, check j" and "j holds,
#     check i" are different rules.
for k in range(1, N_steps):
    for i in range(N_flights):
        if k <= flights.iloc[i]['flight_entry_timestep']:
            continue  # i can't hold here yet (hold is fixed to 0)
        for j in range(N_flights):
            k_entry_j = flights.iloc[j]['flight_entry_timestep']
            if j == i or k < k_entry_j:
                continue
            leg_end = (f_x[j][k], f_y[j][k], f_z[j][k])
            if k - 1 >= k_entry_j:
                leg = [(f_x[j][k-1], f_y[j][k-1], f_z[j][k-1]), leg_end]
            else:
                leg = [leg_end]  # j enters at k: no leg yet, just its entry point
            add_holding_cube_clearance(
                m,
                center=(f_x[i][k-1], f_y[i][k-1], f_z[i][k-1]),   # i's anchor
                points=leg,                                       # j's leg during this step
                half_xy=HOLD_CUBE_HALF_XY_M, half_z=HOLD_CUBE_HALF_Z_M,
                active=hold[i, k] - fix_reached[j, k-1],   # k-1: see "Details" above
                name=f"holdcube_{i}_{j}_{k}", big_m=BIG_M)

# x) DOUBLE HOLDING CUBE: two aircraft holding during the same step.
# (ix) only keeps j's anchor out of i's box, but j is flying its own lap too,
# so the two laps could still touch. When both hold, their anchors must be
# 2 x racetrack length + 500 ft apart horizontally, or 100 ft apart
# vertically (stacked).
#   - On only when both hold: active = hold[i,k] + hold[j,k] - 1.
#   - One check per pair is enough: it's the same from either side.
for k in range(1, N_steps):
    for i in range(N_flights - 1):
        for j in range(i + 1, N_flights):
            if k <= flights.iloc[i]['flight_entry_timestep'] or k <= flights.iloc[j]['flight_entry_timestep']:
                continue  # one of them can't hold here yet
            add_holding_cube_clearance(
                m,
                center=(f_x[i][k-1], f_y[i][k-1], f_z[i][k-1]),     # i's anchor
                points=[(f_x[j][k-1], f_y[j][k-1], f_z[j][k-1])],   # j's anchor
                half_xy=HOLD_PAIR_HALF_XY_M, half_z=HOLD_PAIR_HALF_Z_M,
                active=hold[i, k] + hold[j, k] - 1,
                name=f"holdpair_{i}_{j}_{k}", big_m=BIG_M)

# xi) HOLD BOX vs WEATHER: while i holds during step (k-1 -> k), its hold box
# must not overlap any cell that is infeasible at any time during that step.
if weather_frames_xy:
    for i in range(N_flights):
        for k in range(int(flights.iloc[i]['flight_entry_timestep']) + 1, N_steps):
            step_start = GRID_EPOCH_UTC + pd.Timedelta(seconds=(k - 1) * TIMESTEP_DT)
            add_hold_weather_clearance(
                m, (f_x[i][k-1], f_y[i][k-1]),
                cells_during(weather_frames_xy, step_start.to_pydatetime(),
                             (step_start + pd.Timedelta(seconds=TIMESTEP_DT)).to_pydatetime(),
                             WEATHER_STEP_MINUTES),
                HOLD_CUBE_HALF_XY_M, hold[i, k], name=f"holdwx_{i}_{k}", big_m=BIG_M)

#print("Constraints created...")

# 2.5. Initiate optimization
import time as _time
print("Starting optimization...")
_t0 = _time.perf_counter()
m.optimize()
_opt_elapsed = _time.perf_counter() - _t0
print(f"Optimization completed in {_opt_elapsed:.1f} s.\n")

_STATUS_NAMES = {1:"LOADED",2:"OPTIMAL",3:"INFEASIBLE",4:"INF_OR_UNBD",5:"UNBOUNDED",
                 6:"CUTOFF",7:"ITERATION_LIMIT",8:"NODE_LIMIT",9:"TIME_LIMIT",10:"SOLUTION_LIMIT",
                 11:"INTERRUPTED",12:"NUMERIC",13:"SUBOPTIMAL",15:"USER_OBJ_LIMIT"}
print(f"Gurobi status: {_STATUS_NAMES.get(m.status, m.status)} ({m.status})")
print(f'Optimization success! Obj= {m.ObjVal:.4g}')

# ###########
# 3. OUTPUT #
# ###########
print(" === OUTPUT RESULTS ===")
if m.status == GRB.OPTIMAL: # Only extract results if Gurobi found a valid optimal solution.

    # 3.1. Print objective value and chosen STAR fixe
    print_flight_results(flights, fix_sel, fix_names, star_fixes_xyz, f_z, N_steps,
                          k_arrive, GRID_EPOCH_UTC, TIMESTEP_DT)

    # 3.1b. HOLDING: print each hold and double-check its boxes using the
    # solved positions (separate from the constraint code, to catch bugs in it).
    def _same_face_margin(center, points, half_xy, half_z):
        """How far all the points are past one side of the box (the best side).
        Positive = clear of the box; negative = inside it."""
        cx, cy, cz = center
        faces = [lambda p: p[0] - cx - half_xy, lambda p: cx - p[0] - half_xy,
                 lambda p: p[1] - cy - half_xy, lambda p: cy - p[1] - half_xy,
                 lambda p: p[2] - cz - half_z,  lambda p: cz - p[2] - half_z]
        return max(min(beyond(p) for p in points) for beyond in faces)

    print("\n=== HOLDING SCHEDULE / HOLDING-CUBE CHECK ===")
    _holds = [(i, k) for i in range(N_flights) for k in range(1, N_steps) if hold[i, k].X > 0.5]
    if not _holds:
        print("  No aircraft chose to hold.")
    for i, k in _holds:
        ax, ay, az = f_x[i][k-1].X, f_y[i][k-1].X, f_z[i][k-1].X
        print(f"  {flights.iloc[i]['acId']} holds over steps {k-1}→{k} "
              f"at anchor ({ax:,.0f}, {ay:,.0f}, {az:,.0f}) m")
        for j in range(N_flights):
            k_entry_j = flights.iloc[j]['flight_entry_timestep']
            if j == i or k < k_entry_j or fix_reached[j, k-1].X > 0.5:  # same exemption as (ix)
                continue
            # Same leg as in (ix). Margin > 0 means the whole leg is clear.
            leg_steps = (k - 1, k) if k - 1 >= k_entry_j else (k,)
            leg = [(f_x[j][s].X, f_y[j][s].X, f_z[j][s].X) for s in leg_steps]
            margin = _same_face_margin((ax, ay, az), leg, HOLD_CUBE_HALF_XY_M, HOLD_CUBE_HALF_Z_M)
            status = "OK" if margin >= -1e-3 else "VIOLATED"
            print(f"      vs {flights.iloc[j]['acId']:<22} leg margin outside cube = {margin:>10,.1f} m  [{status}]")
    # Two holds during the same step: anchors must clear the double cube.
    for a, (i, k) in enumerate(_holds):
        for j, kj in _holds[a+1:]:
            if kj != k:
                continue
            margin = _same_face_margin(
                (f_x[i][k-1].X, f_y[i][k-1].X, f_z[i][k-1].X),
                [(f_x[j][k-1].X, f_y[j][k-1].X, f_z[j][k-1].X)],
                HOLD_PAIR_HALF_XY_M, HOLD_PAIR_HALF_Z_M)
            status = "OK" if margin >= -1e-3 else "VIOLATED"
            print(f"  {flights.iloc[i]['acId']} and {flights.iloc[j]['acId']} both hold over {k-1}→{k}: "
                  f"anchor margin outside double cube = {margin:,.1f} m  [{status}]")

    # 3.2. Extract and save optimized trajectories
    # Primary columns: f{i}_x/y/z (metres). lat/lon/alt_ft also written for human readability.
    import shutil
    output_dir = script_dir / "Output"
    if output_dir.exists():
        shutil.rmtree(output_dir)   # wipe previous run's outputs
    output_dir.mkdir(parents=True)

    df_wide = save_trajectory_csv_xyz(
        f_x, f_y, f_z, N_flights, N_steps, GRID_EPOCH_UTC, TIMESTEP_DT,
        output_dir, DTW_LAT0, DTW_LON0, flights=flights, k_arrive=k_arrive)

    # 3.3. Step-by-step animation of MILP waypoint trajectories
    from Functions.fuel_emission_analysis_plot import animate_milp_trajectories
    animate_milp_trajectories(
        df_wide, flights, star_fixes_xyz,
        output_path=output_dir / "plots" / "milp_animation.gif",
        fps=2, dpi=100,
    )

    # 3.4. Analyze and visualize optimized trajectory
    print("\n=== ANALYZING OPTIMIZED TRAJECTORY ===")
    aircraft_list = [
        {"acId": flights.iloc[i]['acId'], "acType": "B737"}
        for i in range(N_flights)
    ]
    results = analyze_optimized_trajectory_xyz(df_wide, aircraft_list, DTW_LAT0, DTW_LON0)
    print("Analysis and visualization complete!")