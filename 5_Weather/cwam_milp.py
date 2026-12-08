"""Shared CWAM loading, time-dependent box exclusion, and trajectory plots.

The geographic debug model and the SI model use the same snapshot and
segment-splitting policy. Importing this module never downloads or solves.
"""
from bisect import bisect_right
from datetime import timedelta, timezone
from inspect import signature
import json
import math
from pathlib import Path

import numpy as np


def utc_naive(value):
    """Naive flight timestamps are assumed UTC, as in CWAM."""
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _load_saved_cwam(request, *, return_tracon):
    """Read a complete, compatible daily CWAM result without running CWAM."""
    import pandas as pd
    import cwam_weather as cwam

    bound = signature(cwam.run_cwam).bind(**request)
    bound.apply_defaults()
    settings = bound.arguments
    airport = settings["apt_code"].strip().upper()
    folder = Path(settings["output_dir"] or cwam.DEFAULT_OUTPUT_DIR)
    tag = cwam.param_tag(*(settings[key] for key in (
        "radius_km", "cell_size_km", "dbz_threshold", "echo_top_stat",
        "mask_probability_threshold", "missing_data_policy")))
    manifest_path = folder / f"manifest_{airport}_{settings['date'].replace('-', '')}_{tag}.json"

    def unavailable(reason):
        raise ValueError(f"Cannot reuse saved CWAM weather: {reason}. "
                         "Run once without --reuse-weather to generate matching output, "
                         "or select a saved time window with --weather-start and --horizon-minutes.")

    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        unavailable(f"cannot read {manifest_path}: {exc}")

    # A filename tag omits altitude levels and other settings, and rounds the
    # probability threshold. Check the full recorded configuration as well.
    keys = ("date", "step_minutes", "radius_km", "cell_size_km",
            "min_cell_area_fraction", "dbz_threshold", "echo_top_stat",
            "altitude_min_ft", "altitude_max_ft", "altitude_step_ft",
            "altitudes_ft", "mask_probability_threshold", "missing_data_policy",
            "echo_top_time_tolerance_min")
    expected = {key: settings[key] for key in keys}
    if expected["altitudes_ft"] is not None:
        expected["altitudes_ft"] = list(expected["altitudes_ft"])
    expected["apt_code"] = airport
    params = manifest.get("params", {})
    mismatches = [key for key, value in expected.items()
                  if key not in params or params[key] != value]
    if mismatches:
        unavailable(f"settings differ in {manifest_path.name}: {', '.join(mismatches)}")
    # Legacy manifests do not fingerprint custom probability tables. Do not
    # assume a table at the same path still has the same contents.
    if settings["prob_table_csv"] is not None or params.get("prob_table_csv") is not None:
        unavailable("saved custom probability tables have no content fingerprint")

    levels = [cwam.flight_level(altitude) for altitude in cwam.altitudes(
        *(settings[key] for key in ("altitude_min_ft", "altitude_max_ft",
                                   "altitude_step_ft", "altitudes_ft")))]
    if not levels or levels != manifest.get("flight_levels"):
        unavailable(f"flight levels differ in {manifest_path.name}")
    stamps = cwam.build_timestamps(settings["date"], settings["start_time"],
                                  settings["end_time"], settings["step_minutes"])
    recorded = set(manifest.get("timestamps_utc", []))
    skipped = set(manifest.get("timestamps_skipped", []))
    files = set(manifest.get("csv_files", []))
    columns = ["apt_code", "timestamp_utc", "flight_level", "cell_id",
               "infeasible", "min_lat", "max_lat", "min_lon", "max_lon"]
    data = {}
    for stamp in stamps:
        stamp_text = stamp.strftime("%Y-%m-%d %H:%M")
        if stamp_text not in recorded or stamp_text in skipped:
            unavailable(f"missing snapshot {stamp_text} UTC in {manifest_path.name}")
        for level in levels:
            name = cwam.csv_name(airport, stamp, level, tag)
            if name not in files:
                unavailable(f"{name} is absent from {manifest_path.name}")
            try:
                frame = pd.read_csv(folder / name, usecols=columns,
                                    dtype={"infeasible": "boolean"})
            except (OSError, ValueError) as exc:
                unavailable(f"cannot read {name}: {exc}")
            if (frame.empty or len(frame) != manifest.get("n_cells")
                    or frame.isna().any().any() or frame.cell_id.duplicated().any()
                    or not frame.apt_code.eq(airport).all()
                    or not frame.flight_level.eq(level).all()
                    or not frame.timestamp_utc.eq(stamp.strftime("%Y-%m-%d %H:%M:%S")).all()):
                unavailable(f"incomplete or inconsistent rows in {name}")
            data[stamp, level] = frame

    result = dict(flight_levels=levels, data=data)
    if return_tracon:
        lat, lon, _, _, hull_names, roi = cwam.get_roi_data(
            airport, settings["radius_km"], settings["data_dir"], verbose=False)
        if (manifest.get("center_lat") != lat or manifest.get("center_lon") != lon
                or manifest.get("star_fixes_on_hull") != hull_names):
            unavailable(f"local airport/STAR reference data differs from {manifest_path.name}")
        result["roi"] = roi
    print(f"Reusing saved CWAM weather: {len(stamps)} snapshots, {len(levels)} levels "
          f"from {manifest_path}", flush=True)
    return result


def load_weather_frames(start, end, *, apt_code="DTW", step_minutes=5,
                        cwam_options=None, runner=None, return_tracon=False,
                        reuse_existing=False):
    """Call CWAM across UTC dates; return (time, blocked rectangles) frames.

    Rectangles are (min_lat, max_lat, min_lon, max_lon). A cell blocked at
    ANY evaluated flight level is blocked horizontally at every altitude.
    Missing snapshots/levels raise rather than silently permitting flight.
    With return_tracon=True, also return the CWAM TRACON exterior (lon, lat).
    With reuse_existing=True, require matching saved CSVs/manifest instead of
    running CWAM; no weather download or cell recomputation is performed.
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
        request = dict(date=day.isoformat(), start_time=daily[0].strftime("%H:%M"),
                       end_time=daily[-1].strftime("%H:%M"), apt_code=apt_code,
                       step_minutes=step_minutes, return_data=True, **options)
        result = (_load_saved_cwam(request, return_tracon=return_tracon)
                  if reuse_existing else runner(**request))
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


def add_weather_constraints(model, x, y, entry_indices, times, reference_time,
                            frames, *, step_minutes=5, epsilon=1e-4):
    """Keep each waypoint and segment portion outside blocked coordinate boxes.

    Bounds are (min_x, max_x, min_y, max_y), in the same units as x/y.
    The geographic model uses x=latitude/y=longitude; SI uses east/north.

    Weather is held constant until the next snapshot. Segments crossing a
    snapshot boundary are split by linear interpolation. Both ends of each
    portion must lie on the SAME exterior side of each rectangle. This is
    conservative near corners but prevents between-waypoint crossings.
    Gurobi indicators avoid arbitrary geographic big-M constants.
    """
    if not frames or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Weather frames and a positive clearance are required")
    if not isinstance(step_minutes, int) or not 0 < step_minutes <= 60 or 60 % step_minutes:
        raise ValueError("step_minutes must be a positive integer divisor of 60")
    if (len(times) == 0 or not all(math.isfinite(float(t)) for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("MILP times must be finite and increase strictly")
    reference_time = utc_naive(reference_time)
    stamps = [stamp for stamp, _ in frames]
    step = timedelta(minutes=step_minutes)
    if any(b - a != step for a, b in zip(stamps, stamps[1:])):
        raise ValueError("CWAM weather frames must be consecutive")

    def frame_index(stamp):
        idx = bisect_right(stamps, stamp) - 1
        if idx < 0 or stamp >= stamps[-1] + step:
            raise ValueError(f"Weather does not cover {stamp} UTC")
        return idx

    count = 0

    def outside(points, rectangles, tag):
        nonlocal count
        for r, (min_x, max_x, min_y, max_y) in enumerate(rectangles):
            side = model.addVars(4, vtype="B", name=f"weather_side_{tag}_{r}")
            model.addConstr(side.sum() >= 1, name=f"weather_outside_{tag}_{r}")
            for p, (px, py) in enumerate(points):
                for s, condition in enumerate((px <= min_x - epsilon,
                                                px >= max_x + epsilon,
                                                py <= min_y - epsilon,
                                                py >= max_y + epsilon)):
                    model.addGenConstrIndicator(side[s], True, condition,
                                                name=f"weather_bound_{tag}_{r}_{p}_{s}")
            count += 1

    for i, entry in enumerate(entry_indices):
        for k in range(entry, len(times)):
            stamp = reference_time + timedelta(seconds=float(times[k]))
            idx = frame_index(stamp)
            outside([(x[i][k], y[i][k])], frames[idx][1], f"point_{i}_{k}")
            if k == len(times) - 1:
                continue
            finish = reference_time + timedelta(seconds=float(times[k + 1]))
            frame_index(finish)
            duration = (finish - stamp).total_seconds()
            if duration <= 0:
                raise ValueError("MILP times must increase strictly")
            cursor = stamp
            part = 0
            while cursor < finish:
                idx = frame_index(cursor)
                stop = min(finish, stamps[idx] + step)
                points = []
                for instant in (cursor, stop):
                    alpha = (instant - stamp).total_seconds() / duration
                    points.append(((1 - alpha) * x[i][k] + alpha * x[i][k + 1],
                                   (1 - alpha) * y[i][k] + alpha * y[i][k + 1]))
                outside(points, frames[idx][1], f"segment_{i}_{k}_{part}")
                cursor = stop
                part += 1
    return count


def project_weather_frames(frames, project, *, origin, max_edge_step_m=20.0):
    """Enclose geographic cells in east/north boxes in the SI projection.

    ``project`` must be the model's spherical azimuthal equidistant projection
    about ``origin``. Corners alone miss curved-edge extrema. Sample all four
    edges and pad by a bound on projection stretch times half the edge sample
    spacing. This encloses the entire projected cell, including edge interiors.
    Cells must lie within the origin's hemisphere, away from the antipode.
    """
    if not math.isfinite(max_edge_step_m) or max_edge_step_m <= 0:
        raise ValueError("Projection edge spacing must be finite and positive")
    lat0, lon0 = origin
    # Derive the radius from the actual projection instead of assuming an
    # OpenAP version's Earth radius. One degree along a meridian is R*pi/180.
    radius = math.hypot(*project(lat0 + 1.0, lon0)) / math.radians(1.0)
    cache = {}

    def bounds(rect):
        if rect in cache:
            return cache[rect]
        lo_lat, hi_lat, lo_lon, hi_lon = rect
        if (not all(math.isfinite(v) for v in rect)
                or not -90 < lo_lat < hi_lat < 90
                or not -180 <= lo_lon < hi_lon <= 180
                or hi_lon - lo_lon >= 180):
            raise ValueError(f"Invalid local weather rectangle: {rect}")
        center_lat, center_lon = (lo_lat + hi_lat)/2, (lo_lon + hi_lon)/2
        # Triangle inequality: center distance + a meridian/parallel path
        # bounds distance from the origin to every point in this cell.
        center_angle = math.hypot(*project(center_lat, center_lon)) / radius
        angle_bound = center_angle + math.radians((hi_lat-lo_lat + hi_lon-lo_lon)/2)
        if angle_bound >= math.pi/2:
            raise ValueError("Weather cell lies outside the local projection hemisphere")
        stretch = angle_bound / math.sin(angle_bound) if angle_bound else 1.0
        nlat = max(1, math.ceil(radius * math.radians(hi_lat-lo_lat) / max_edge_step_m))
        nlon = max(1, math.ceil(radius * math.radians(hi_lon-lo_lon) / max_edge_step_m))
        lat_edge = np.linspace(lo_lat, hi_lat, nlat+1)
        lon_edge = np.linspace(lo_lon, hi_lon, nlon+1)
        lat = np.concatenate((lat_edge, lat_edge,
                              np.full(nlon+1, lo_lat), np.full(nlon+1, hi_lat)))
        lon = np.concatenate((np.full(nlat+1, lo_lon), np.full(nlat+1, hi_lon),
                              lon_edge, lon_edge))
        east, north = project(lat, lon)
        # Differential stretch is max(1, c/sin(c)). Any edge point is at
        # most half a sample interval from a sample along that edge.
        padding = stretch * max_edge_step_m / 2 + 1e-6
        cache[rect] = (float(np.min(east)-padding), float(np.max(east)+padding),
                       float(np.min(north)-padding), float(np.max(north)+padding))
        return cache[rect]

    return [(stamp, tuple(bounds(tuple(rect)) for rect in rectangles))
            for stamp, rectangles in frames]


def plot_weather_results(solution, flights, entries, frames, reference, output_dir,
                         shape, clearance, *, tracon_polygon=None, position_units="degrees"):
    """Save an overview and an animation using the actual constrained frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle, Patch, Polygon

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if position_units not in ("degrees", "m"):
        raise ValueError("Plot position units must be degrees or m")
    metric = position_units == "m"
    times = solution["t"].to_numpy()
    tracks = [(solution[f"f{i+1}_x_m" if metric else f"f{i+1}_lon"].to_numpy(),
               solution[f"f{i+1}_y_m" if metric else f"f{i+1}_lat"].to_numpy(),
               solution[f"f{i+1}_alt_ft"].to_numpy()) for i in range(len(flights))]
    colors = [plt.get_cmap("tab10")(i % 10) for i in range(len(flights))]
    # Geographic boxes are lat/lon; SI boxes are east/north. Convert metric
    # bounds to the y/x order used by the plotting helpers below.
    if metric:
        frames = [(stamp, tuple((c, d, a, b) for a, b, c, d in rects))
                  for stamp, rects in frames]
    all_rects = sorted({rect for _, rectangles in frames for rect in rectangles})
    longitude = [v for lon, _, _ in tracks for v in lon]
    latitude = [v for _, lat, _ in tracks for v in lat]
    for min_lat, max_lat, min_lon, max_lon in all_rects:
        longitude.extend([min_lon, max_lon])
        latitude.extend([min_lat, max_lat])
    if tracon_polygon is not None:
        longitude.extend(lon for lon, lat in tracon_polygon)
        latitude.extend(lat for lon, lat in tracon_polygon)
    lon_pad = max(1000 if metric else 0.05, (max(longitude) - min(longitude)) * 0.05)
    lat_pad = max(1000 if metric else 0.05, (max(latitude) - min(latitude)) * 0.05)

    def map_axes(ax):
        if tracon_polygon is not None:
            ax.add_patch(Polygon(tracon_polygon, closed=True,
                                 facecolor=(0.12, 0.35, 0.75, 0.07),
                                 edgecolor="royalblue", linewidth=1.8, zorder=1.5,
                                 label="TRACON (CWAM STAR hull)"))
        ax.set_xlim(min(longitude) - lon_pad, max(longitude) + lon_pad)
        ax.set_ylim(min(latitude) - lat_pad, max(latitude) + lat_pad)
        ax.set_aspect(1 if metric else 1 / math.cos(math.radians(float(np.mean(latitude)))))
        ax.set_xlabel("East from DTW (m)" if metric else "Longitude (degrees)")
        ax.set_ylabel("North from DTW (m)" if metric else "Latitude (degrees)")
        ax.grid(alpha=0.2)

    def weather(ax, rectangles):
        patches = [Rectangle((lo_lon, lo_lat), hi_lon - lo_lon, hi_lat - lo_lat)
                   for lo_lat, hi_lat, lo_lon, hi_lon in rectangles]
        ax.add_collection(PatchCollection(patches, facecolor="tomato", edgecolor="firebrick",
                                          alpha=0.22, linewidth=0.5))

    fig, (ax, altitude_ax) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    map_axes(ax)
    weather(ax, all_rects)
    for i, ((lon, lat, alt), color) in enumerate(zip(tracks, colors)):
        entry = entries[i]
        ax.plot(lon[entry:], lat[entry:], ".-", color=color, label=str(flights[i][0]))
        ax.scatter(lon[entry], lat[entry], marker="^", color=color, s=70)
        ax.scatter(lon[-1], lat[-1], marker="*", color=color, s=100)
        altitude_ax.plot(times[entry:] / 60, alt[entry:], ".-", color=color,
                         label=str(flights[i][0]))
    ax.set_title("Routes + union of blocked cells over all times\n"
                 "Red cells are not necessarily blocked simultaneously")
    ax.legend(fontsize=8)
    altitude_ax.set(xlabel="Elapsed time (minutes)", ylabel="Altitude (ft)",
                    title=f"Aircraft altitude — {shape} waypoint/end-cap separation")
    altitude_ax.grid(alpha=0.2)
    altitude_ax.legend(fontsize=8)
    fig.savefig(output_dir / "trajectories.png", dpi=160)
    plt.close(fig)

    stamps = [stamp for stamp, _ in frames]
    # End each displayed track on entry to the TRACON (boundary included).
    # Fall back to its selected terminal fix when no polygon is supplied or
    # reference-table rounding places that fix just outside the CWAM hull.
    tracon_vertices = None
    if tracon_polygon is not None:
        from matplotlib.path import Path as PolygonPath
        tracon_vertices = np.asarray(tracon_polygon, dtype=float)
        tracon_region = PolygonPath(tracon_vertices)
    arrival_times = []
    for i, (lon, lat, _) in enumerate(tracks):
        entry = entries[i]
        if tracon_vertices is not None:
            points = np.column_stack((lon, lat))
            reached = tracon_region.contains_points(points)
            # Include points on the boundary, independent of vertex ordering.
            for a, b in zip(tracon_vertices, np.roll(tracon_vertices, -1, axis=0)):
                edge = b - a
                alpha = np.clip((points - a) @ edge / max(float(edge @ edge), 1e-30), 0, 1)
                distance_sq = np.sum((points - a - alpha[:, None] * edge) ** 2, axis=1)
                reached |= distance_sq <= (1e-6 if metric else 1e-14)
        else:
            reached = np.zeros(len(times), dtype=bool)
        if not reached[entry:].any():
            reached = (np.isclose(lon, lon[-1], rtol=0, atol=1e-3 if metric else 1e-6) &
                       np.isclose(lat, lat[-1], rtol=0, atol=1e-3 if metric else 1e-6))
        arrival = entry + int(np.flatnonzero(reached[entry:])[0])
        arrival_times.append(float(times[arrival]))
    animation_end = max(arrival_times)
    # Include every weather update and model waypoint, so changes occurring
    # between model timesteps are visible, up to the last aircraft's arrival.
    animation_times = sorted({float(t) for t in times if t <= animation_end} |
                             {(stamp - reference).total_seconds() for stamp in stamps
                              if reference <= stamp <= reference + timedelta(seconds=animation_end)})
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)

    def draw(t):
        ax.clear()
        map_axes(ax)
        stamp = reference + timedelta(seconds=t)
        idx = bisect_right(stamps, stamp) - 1
        weather(ax, frames[idx][1])
        for i, ((lon, lat, _), color) in enumerate(zip(tracks, colors)):
            if t < times[entries[i]]:
                continue
            track_time = min(t, arrival_times[i])
            mask = (times >= times[entries[i]]) & (times <= track_time)
            current_lon = np.interp(track_time, times, lon)
            current_lat = np.interp(track_time, times, lat)
            ax.plot(np.append(lon[mask], current_lon), np.append(lat[mask], current_lat),
                    "-", color=color, label=str(flights[i][0]))
            ax.plot(current_lon, current_lat, "o", color=color)
            if shape == "square":
                ax.add_patch(Rectangle((current_lon - clearance, current_lat - clearance),
                                       2 * clearance, 2 * clearance, fill=False,
                                       edgecolor=color, linewidth=1))
        ax.set_title(f"{stamp:%Y-%m-%d %H:%M:%S} UTC | t={t/60:.1f} min\n"
                     f"{shape} waypoint/end-cap separation; current weather only")
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Patch(facecolor="tomato", alpha=0.3))
        labels.append("Infeasible at any evaluated flight level")
        ax.legend(handles, labels, fontsize=8)

    animation = FuncAnimation(fig, draw, frames=animation_times, interval=500, repeat=False)
    animation.save(output_dir / "weather_trajectories.gif", writer=PillowWriter(fps=2), dpi=100)
    plt.close(fig)
    print(f"Plots saved to {output_dir / 'trajectories.png'} and "
          f"{output_dir / 'weather_trajectories.gif'}")
