r"""Render four TRACON days side by side as one 1920x1080 H.264 MP4, to compare fuel use.

From this folder, with one --panel per airport (shown left to right, top row first):
    python compare_tracon_fuel.py OUTPUT.mp4 --date 2023-12-22 ^
        --panel Detroit Output\filtered_rows_D21_20231222.csv Output\fuel_B788_D21_20231222 America/Detroit ^
        --panel Orlando Output\filtered_rows_F11_20231222.csv Output\fuel_B788_F11_20231222 America/New_York ^
        --panel Chicago Output\filtered_rows_C90_20231222.csv Output\fuel_B788_C90_20231222 America/Chicago ^
        --panel Houston Output\filtered_rows_I90_20231222.csv Output\fuel_B788_I90_20231222 America/Chicago

Each --panel takes a display name, a converted CSV (convert_iff_to_filtered_rows.py),
its fuel results directory (compute_fuel_history.py) and the time zone of both.
The facility code shown after the name is read from the CSV.

Every panel shows the fuel used so far, a small traffic map drawn as
animate_zob_day.py draws it in the chosen --style, and the cumulative fuel curve.
The four maps fill identical frames, each map and its chart are equally tall, and
all four curves share one y-axis range, so a steeper curve means a higher fuel rate.
--fixes PATH.csv (see animate_zob_day.py) marks the fixes that fall inside each map.

All panels run on one clock, US Eastern time, and show the same instant. Each
airport's data covers its own local day, so the video runs from the first
airport's local midnight to the last airport's: for Eastern and Central airports
that is 00:00 to 25:00 Eastern, and a Central airport's curve starts at 01:00.

Defaults match animate_zob_day.py: 30 simulated seconds per frame, 24 fps and
10-minute trails. Existing output files are never overwritten. See
animate_zob_day.py for the map data sources and caches.
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import logging
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import imageio_ffmpeg
from matplotlib import pyplot as plt
import numpy as np

from animate_zob_day import (DAY_SECONDS, GEOGRAPHIC, THEMES, Playback, add_traffic, draw_map, frame_times,
                             load_fixes, load_flights, load_tracon_boundary, prepare_playback, use_theme, write_video)
from compute_fuel_history import load_daily_fuel, validate_day


LOGGER = logging.getLogger(__name__)
CLOCK_ZONE = "America/New_York"  # the one clock every panel is shown on
PANEL_ORIGINS = ((0.0, 0.56), (0.5, 0.56), (0.0, 0.13), (0.5, 0.13))  # left and bottom of each panel's plots, as figure fractions
MAP_LEFT, MAP_WIDTH = 0.035, 0.21     # the map within a panel
CHART_LEFT, CHART_WIDTH = 0.29, 0.19  # the fuel chart within a panel
PLOT_HEIGHT = 0.34                    # shared by the map and the chart, so their frames line up
# A panel map is far smaller than a full video's map. Its outline, tails and aircraft squares are
# drawn exactly one pixel wide (0.72 pt at 100 dpi), and each square spans a whole number of
# pixels, so that the squares come out as plain, even-sided squares.
MAP_LINE = 0.72
SQUARE_SIDE = 8 * 0.72


@dataclass
class Panel:
    label: str
    playback: Playback
    fuel_curve: np.ndarray  # seconds since the airport's local midnight, cumulative kg
    offset: float           # seconds from midnight on the shared clock to the airport's local midnight
    fixes: list


def load_panel(label: str, csv_path: Path, fuel_path: Path, timezone_name: str, day: date,
               fixes_path: Optional[Path] = None) -> Panel:
    validate_day(day, timezone_name)
    fuel_curve = load_daily_fuel(fuel_path, csv_path, day, timezone_name)
    flights = load_flights(csv_path, day)
    facility = flights[0].facility
    playback = prepare_playback(flights, load_tracon_boundary(facility))
    offset = (datetime.combine(day, time(), ZoneInfo(timezone_name))
              - datetime.combine(day, time(), ZoneInfo(CLOCK_ZONE))).total_seconds()
    fixes = load_fixes(fixes_path, facility) if fixes_path is not None else []
    LOGGER.info("%s %s: %s flight legs, %.1f tonnes of fuel.", label, facility,
                f"{len(flights):,}", fuel_curve[-1, 1] / 1000)
    return Panel(label, playback, fuel_curve, offset, fixes)


def add_panel(figure, theme: dict, panel: Panel, origin, fuel_top: float, hours, zone_label: str,
              trail_seconds: float):
    """Draw one airport's name, fuel total, map and fuel chart; return its animated artists and update function.

    hours is the (first, last) hour of the shared clock shown on the chart.
    """
    playback, fuel_curve, offset = panel.playback, panel.fuel_curve, panel.offset
    left, bottom = origin
    figure.text(left + MAP_LEFT, bottom + PLOT_HEIGHT + 0.011, f"{panel.label} {playback.boundary.facility}",
                fontsize=26, weight="bold")
    fuel_text = figure.text(left + CHART_LEFT, bottom + PLOT_HEIGHT + 0.011, "", fontsize=20,
                            color=theme["accent"], animated=True)
    map_ax = figure.add_axes((left + MAP_LEFT, bottom, MAP_WIDTH, PLOT_HEIGHT), projection=playback.projection)
    map_ax.set_extent(playback.extent, crs=GEOGRAPHIC)
    # Show a little more map on two sides, so every map exactly fills the same frame.
    width, height = figure.get_size_inches() * (MAP_WIDTH, PLOT_HEIGHT)
    (west, east), (south, north) = map_ax.get_xlim(), map_ax.get_ylim()
    spare_x = max(0.0, (north - south) * width / height - (east - west)) / 2
    spare_y = max(0.0, (east - west) * height / width - (north - south)) / 2
    map_ax.set_xlim(west - spare_x, east + spare_x)
    map_ax.set_ylim(south - spare_y, north + spare_y)
    head, marker = theme["head"], theme["airport_marker"]
    map_theme = dict(
        theme, boundary_width=MAP_LINE, track_width=MAP_LINE,
        head=dict(head, s=SQUARE_SIDE ** 2, linewidths=MAP_LINE, joinstyle="miter"),  # miter: sharp corners
        airport_marker=dict(marker, markersize=marker["markersize"] * 0.8),
        fix_size=theme["fix_size"] * 0.8, fix_font=7)
    _, airport_artists = draw_map(map_ax, playback, map_theme, panel.fixes)
    traffic, move_traffic = add_traffic(map_ax, playback, map_theme, trail_seconds)
    fuel_ax = figure.add_axes((left + CHART_LEFT, bottom, CHART_WIDTH, PLOT_HEIGHT), facecolor=theme["water"])
    fuel_ax.set_xlim(*hours)
    fuel_ax.set_ylim(0, fuel_top)
    ticks = np.arange(6 * np.ceil(hours[0] / 6), hours[1] + 1e-9, 6)
    fuel_ax.set_xticks(ticks, [f"{hour:02.0f}" for hour in ticks])
    fuel_ax.set_xlabel(f"Hour ({zone_label})", fontsize=10)
    fuel_ax.set_ylabel("Fuel used (tonnes)", fontsize=10)
    fuel_ax.tick_params(labelsize=10)
    fuel_ax.grid(color=theme["grid"], alpha=0.25, linewidth=0.5)
    fuel_line, = fuel_ax.plot([], [], color=theme["accent"], linewidth=2, animated=True)
    fuel_marker, = fuel_ax.plot([], [], "o", color="#ffffff", markersize=4, animated=True)
    plot_times = np.arange(0, DAY_SECONDS + 1, 60)
    plot_fuel = np.interp(plot_times, fuel_curve[:, 0], fuel_curve[:, 1])

    def update(elapsed):
        move_traffic(elapsed - offset)
        local = min(max(elapsed - offset, 0.0), DAY_SECONDS)  # the airport's data covers only its own local day
        current_fuel = np.interp(local, fuel_curve[:, 0], fuel_curve[:, 1])
        past = np.searchsorted(plot_times, local, side="left")
        fuel_line.set_data((np.r_[plot_times[:past], local] + offset) / 3600,
                           np.r_[plot_fuel[:past], current_fuel] / 1000)
        fuel_marker.set_data([(local + offset) / 3600], [current_fuel / 1000])
        fuel_text.set_text(f"Fuel: {current_fuel / 1000:,.1f} tonnes")

    return [*traffic, *airport_artists, fuel_text, fuel_line, fuel_marker], update


def make_figure(panels, day: date, span, trail_seconds: float, style: str):
    """span is the (first, last) second of the shared clock shown, counted from its midnight on day."""
    theme = use_theme(style)
    figure = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=theme["background"])
    figure.text(0.035, 0.962, "TRACON Daily Fuel Consumption Comparison", fontsize=24, weight="bold")
    midnight = datetime.combine(day, time(), ZoneInfo(CLOCK_ZONE))
    zone_label = f"{midnight:%Z}"
    # One shared range, so the slopes of the four curves can be compared directly.
    fuel_top = max(1.0, max(panel.fuel_curve[-1, 1] for panel in panels) / 1000 * 1.08)
    artists, updates = [], []
    for panel, origin in zip(panels, PANEL_ORIGINS):
        panel_artists, update_panel = add_panel(figure, theme, panel, origin, fuel_top,
                                                (span[0] / 3600, span[1] / 3600), zone_label, trail_seconds)
        artists += panel_artists
        updates.append(update_panel)
    clock = figure.text(0.5, 0.052, "", fontsize=22, color=theme["clock"], ha="center", animated=True)
    artists.append(clock)
    starts = ", ".join(f"{panel.playback.boundary.facility} {midnight + timedelta(seconds=panel.offset):%H:%M}"
                       for panel in panels)
    figure.text(0.035, 0.026, "Data: NASA Sherlock IFF | Basemap: Natural Earth | TRACON outlines: VATSIM SimAware "
                "TRACON Project (CC BY-SA 4.0), a community flight-simulation dataset, not official FAA data. "
                "Not for navigation.", fontsize=9, color=theme["credit"])
    figure.text(0.035, 0.008, "Fuel: every flight modeled as a Boeing 787-8 at 80% MTOW; observed segments only, "
                f"not full journeys. Data cover each airport's local day, starting at {starts} {zone_label}.",
                fontsize=9, color=theme["note"])

    def update(elapsed):
        for update_panel in updates:
            update_panel(elapsed)
        instant = midnight + timedelta(seconds=float(elapsed))
        clock.set_text(f"{instant:%B %d, %Y}     {instant:%H:%M:%S} {zone_label}")

    return figure, artists, update


def render_comparison(panel_arguments, output_path: Path, day: date, *,
                      seconds_per_frame: int = 30, fps: int = 24, trail_minutes: float = 10,
                      style: str = "scope", fixes_path: Optional[Path] = None) -> int:
    if len(panel_arguments) != len(PANEL_ORIGINS):
        raise ValueError(f"Exactly {len(PANEL_ORIGINS)} --panel entries are required.")
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("Output must have an .mp4 extension.")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if fps <= 0:
        raise ValueError("fps must be positive.")
    frame_times(seconds_per_frame, trail_minutes * 60)  # rejects an invalid frame step or trail length
    validate_day(day, CLOCK_ZONE)
    imageio_ffmpeg.get_ffmpeg_exe()
    panels = [load_panel(label, Path(csv_path), Path(fuel_path), zone, day, fixes_path)
              for label, csv_path, fuel_path, zone in panel_arguments]
    # Run from the first airport's local midnight to the last airport's, so every local day is shown in full.
    first = min(panel.offset for panel in panels)
    last = max(panel.offset for panel in panels) + DAY_SECONDS
    times = np.r_[np.arange(first, last, seconds_per_frame), last]
    figure, artists, update = make_figure(panels, day, (first, last), trail_minutes * 60, style)
    write_video(figure, artists, update, times, output_path, fps)
    return len(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--panel", nargs=4, action="append", required=True,
                        metavar=("NAME", "CSV", "FUEL_DIR", "TIMEZONE"),
                        help="One airport; give four. Shown left to right, top row first.")
    parser.add_argument("--seconds-per-frame", type=int, default=30)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--trail-minutes", type=float, default=10)
    parser.add_argument("--style", choices=sorted(THEMES), default="scope",
                        help="Colors and lettering, as in animate_zob_day.py (default: scope).")
    parser.add_argument("--fixes", type=Path,
                        help="CSV of fixes, as for animate_zob_day.py; those inside each map are drawn.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        frames = render_comparison(args.panel, args.output, args.date,
                                   seconds_per_frame=args.seconds_per_frame, fps=args.fps,
                                   trail_minutes=args.trail_minutes, style=args.style, fixes_path=args.fixes)
    except (OSError, ValueError, csv.Error, ZoneInfoNotFoundError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved {args.output}: {frames:,} frames.")


if __name__ == "__main__":
    main()
