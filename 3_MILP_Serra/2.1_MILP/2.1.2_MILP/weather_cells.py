"""
CWAM weather cells for main_v15_holding.py: load them, convert them to the
model's x/y metres, and keep hold boxes out of them.

utc_naive() and load_weather_frames() are copied unchanged from
milp_multiple_Debug.py. That script can't be imported (it reads command-line
arguments as soon as it loads), so this is a second copy: if you fix a bug in
one, fix it in the other too.
"""
import math
import sys
from datetime import timedelta, timezone
from pathlib import Path

from gurobipy import GRB

from Functions.utilities import _latlon_to_xy   # the same x/y projection the model uses

# The numbered weather directory is not a regular Python package.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "5_Weather"))


def utc_naive(value):
    """Naive flight timestamps are assumed UTC, as in CWAM."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def load_weather_frames(start, end, *, apt_code="DTW", step_minutes=5,
                        cwam_options=None, runner=None, return_tracon=False):
    """Call CWAM across UTC dates; return (time, blocked rectangles) frames.

    Rectangles are (min_lat, max_lat, min_lon, max_lon). A cell blocked at
    ANY evaluated flight level is blocked horizontally at every altitude.
    Missing snapshots/levels raise rather than silently permitting flight.
    With return_tracon=True, also return the CWAM TRACON exterior (lon, lat).
    """
    if runner is None:
        from cwam_weather import run_cwam
        runner = run_cwam
    if not isinstance(step_minutes, int) or not 0 < step_minutes <= 60 or 60 % step_minutes:
        raise ValueError("step_minutes must be a positive integer divisor of 60")
    start, end = utc_naive(start), utc_naive(end)
    if end < start:
        raise ValueError("Weather end precedes start")
    step = timedelta(minutes=step_minutes)
    first = start.replace(minute=start.minute // step_minutes * step_minutes,
                          second=0, microsecond=0)
    stamps = []
    stamp = first
    while stamp <= end:
        stamps.append(stamp)
        stamp += step

    options = dict(cwam_options or {})
    frames = []
    tracon_polygon = None
    for day in sorted({stamp.date() for stamp in stamps}):
        daily = [stamp for stamp in stamps if stamp.date() == day]
        result = runner(date=day.isoformat(), start_time=daily[0].strftime("%H:%M"),
                        end_time=daily[-1].strftime("%H:%M"), apt_code=apt_code,
                        step_minutes=step_minutes, return_data=True, **options)
        if return_tracon and tracon_polygon is None:
            # Use the same STAR-hull boundary that defines CWAM's weather ROI.
            tracon_polygon = tuple(result["roi"]["tracon"].exterior.coords)
        levels = result["flight_levels"]
        if not levels:
            raise ValueError("CWAM returned no flight levels")
        for stamp in daily:
            blocked = set()
            for level in levels:
                df = result["data"].get((stamp, level))
                if df is None or df.empty:
                    raise ValueError(f"Missing CWAM weather for {stamp} UTC / {level}")
                columns = ["infeasible", "min_lat", "max_lat", "min_lon", "max_lon"]
                for flag, *bounds in df[columns].itertuples(index=False, name=None):
                    # run_cwam returns boolean flags in memory, not CSV strings.
                    if flag not in (True, False):
                        raise ValueError(f"Invalid CWAM infeasible flag: {flag!r}")
                    if not flag:
                        continue
                    bounds = tuple(float(v) for v in bounds)
                    lo_lat, hi_lat, lo_lon, hi_lon = bounds
                    if (not all(math.isfinite(v) for v in bounds)
                            or not -90 <= lo_lat < hi_lat <= 90
                            or not -180 <= lo_lon < hi_lon <= 180):
                        raise ValueError(f"Invalid CWAM rectangle: {bounds}")
                    blocked.add(bounds)
            frames.append((stamp, tuple(sorted(blocked))))
    return (frames, tracon_polygon) if return_tracon else frames


def cell_to_xy_box(cell, lat0, lon0):
    """Turn a CWAM cell (min_lat, max_lat, min_lon, max_lon) into a box
    (x_min, x_max, y_min, y_max) in the model's metres.

    In x/y the cell's edges come out slightly tilted and curved, so we take
    the box around its corners and edge midpoints. test_weather_cells.py
    checks that this box covers the whole curved edge.
    """
    min_lat, max_lat, min_lon, max_lon = cell
    mid_lat, mid_lon = (min_lat + max_lat) / 2, (min_lon + max_lon) / 2
    lats = [min_lat, min_lat, max_lat, max_lat, min_lat, max_lat, mid_lat, mid_lat]
    lons = [min_lon, max_lon, min_lon, max_lon, mid_lon, mid_lon, min_lon, max_lon]
    x, y = _latlon_to_xy(lats, lons, lat0, lon0)
    return float(x.min()), float(x.max()), float(y.min()), float(y.max())


def cells_during(frames, start, end, step_minutes):
    """All cells blocked in any weather snapshot that overlaps the time span
    start -> end. Each snapshot lasts until the next one (step_minutes).
    Raises if the snapshots don't cover the whole span."""
    step = timedelta(minutes=step_minutes)
    start, end = utc_naive(start), utc_naive(end)
    if not frames or frames[0][0] > start or frames[-1][0] + step < end:
        raise ValueError(f"Weather does not cover {start} to {end} UTC")
    cells = set()
    for stamp, frame_cells in frames:
        if stamp < end and stamp + step > start:
            cells.update(frame_cells)
    return sorted(cells)


def add_hold_weather_clearance(m, anchor_xy, cells_xy, half_xy, hold, name, big_m):
    """While `hold` is 1, the hold box (anchor +/- half_xy in x and y) must not
    overlap any weather cell: for each cell, the box has to be completely
    west, east, south, or north of it.

    Only x and y are checked, because CWAM blocks a cell at every altitude.
    cells_xy: list of (x_min, x_max, y_min, y_max) boxes in metres.
    big_m: must be larger than any anchor-to-cell distance plus half_xy, so
    an unpicked side never binds.
    """
    x, y = anchor_xy
    for c, (x_min, x_max, y_min, y_max) in enumerate(cells_xy):
        tag = f"{name}_c{c}"
        side = m.addVars(4, vtype=GRB.BINARY, name=f"{tag}_side")
        m.addConstr(side.sum() >= hold, name=f"{tag}_or")
        m.addConstr(x + half_xy <= x_min + big_m * (1 - side[0]), name=f"{tag}_west")
        m.addConstr(x - half_xy >= x_max - big_m * (1 - side[1]), name=f"{tag}_east")
        m.addConstr(y + half_xy <= y_min + big_m * (1 - side[2]), name=f"{tag}_south")
        m.addConstr(y - half_xy >= y_max - big_m * (1 - side[3]), name=f"{tag}_north")
