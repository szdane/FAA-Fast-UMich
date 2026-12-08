"""Run main_v18.3.py on a moving-weather CSV without editing the script.

The CSV holds several frames (see make_v183_moving_weather.py). main_v18.3.py is
changed in memory only:
  1. it reads this CSV instead of its single snapshot;
  2. every weather box is active only during its own frame, counted in seconds
     from the first frame, which is lined up with the first flight's entry.
main_v18.3.py's own rule then applies: a flight interval is kept clear of every
box whose frame overlaps it, for the whole interval. Options this runner does not
recognise are passed on to main_v18.3.py (--flight-count, --time-limit, ...).

Afterwards comparison.gif is written, showing only the frame active at each
instant. comparison.png overlays every frame, so routes may look as if they cross
weather there.

Example (run from 8_Deliverable_Kuang):
    python Experiments\\run_v183_dynamic_weather.py --output-dir Experiments\\v183_dynamic_weather\\three_flights
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
SCRIPT = EXPERIMENTS.parent / "main_v18.3.py"
DEFAULT_CSV = EXPERIMENTS / "v183_dynamic_weather" / "DTW_20260903T1900Z_FL110_synthetic_NE_5km_per_5min_infeas.csv"
WEATHER_FILE = re.compile(r'^WEATHER_FILE = "[^"]*"', re.M)
OUTPUT_SECTION = re.compile(r"^## 1\.7\. ", re.M)
CASE_HEADING = re.compile(r"recorded cells, active all run")
START_LIMIT = re.compile(r"min\(30\.0, TIME_LIMIT\)")
# Inserted after the scenario record is built; times in seconds since the first frame.
WINDOW_CODE = '''_frame_s = pd.to_datetime(weather_cells.timestamp_utc)
_frame_s = (_frame_s - _frame_s.min()).dt.total_seconds()
_frame_step = float(np.diff(np.unique(_frame_s)).min())
if _frame_s.max() + _frame_step < weather_end_s:
    raise ValueError("The moving-weather file ends before the last flight's horizon.")
scenario["weather_windows_s"] = [(start, start + _frame_step) for start in _frame_s]
scenario["weather_label"] = f"Moving weather: {_frame_s.nunique()} frames overlaid, each active {_frame_step:g} s"

'''


def replace_once(pattern, replacement, source, what):
    if len(pattern.findall(source)) != 1:
        raise RuntimeError(f"Expected exactly one {what} in main_v18.3.py.")
    return pattern.sub(replacement, source)


def animate(output, frame_step_seconds=20.0, fps=8):
    """Write comparison.gif from saved results; only the weather frame active at each instant is drawn."""
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle
    from Functions.holding_output import animation_track

    scenario = json.loads((output / "scenario.json").read_text(encoding="utf-8"))
    boxes = np.asarray(scenario["weather_boxes_uv_m"]) / 1000  # main_v18.3.py's weather axes are east/north.
    windows = np.asarray(scenario["weather_windows_s"])
    cases = {}
    for case in ("holding_off", "holding_on"):
        cases[case] = []
        for aircraft in scenario["aircraft"]:
            folder = output / case / aircraft["acId"]
            track, holds = animation_track(pd.read_csv(folder / "df_wide.csv"), pd.read_csv(folder / "hold_tracks.csv"))
            cases[case].append((aircraft["acId"].split("_")[0], track, holds))
    tracks = [track for flights in cases.values() for _, track, _ in flights]
    end_time = max(track[-1, 0] for track in tracks)
    points = np.vstack([boxes[:, :2], boxes[:, 2:]] + [track[:, 1:] / 1000 for track in tracks])
    lower, upper = points.min(axis=0) - 25, points.max(axis=0) + 25
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))

    def draw_frame(time_s):
        active = boxes[(windows[:, 0] <= time_s) & (time_s < windows[:, 1])]
        for axis, (case, flights) in zip(axes, cases.items()):
            axis.clear()
            for east0, north0, east1, north1 in active:
                axis.add_patch(Rectangle((east0, north0), east1 - east0, north1 - north0,
                                         facecolor="mistyrose", edgecolor="firebrick"))
            for index, (name, track, holds) in enumerate(flights):
                if time_s < track[0, 0]:
                    continue
                now = [np.interp(time_s, track[:, 0], track[:, column]) / 1000 for column in (1, 2)]
                past = track[track[:, 0] <= time_s, 1:] / 1000
                holding = any(start <= time_s < end for start, end in holds)
                arrived = time_s >= track[-1, 0]
                axis.plot(np.r_[past[:, 0], now[0]], np.r_[past[:, 1], now[1]], color=f"C{index}")
                axis.plot(*now, marker="*" if arrived else "D" if holding else "o", color=f"C{index}", markersize=9)
                axis.annotate(name + (" HOLD" if holding else ""), now, xytext=(7, 7),
                              textcoords="offset points", color=f"C{index}", fontweight="bold")
            axis.set(title=case.replace("_", " ").upper(), xlabel="East of DTW (km)", ylabel="North of DTW (km)",
                     xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
            axis.set_aspect("equal", adjustable="box")
            axis.grid(alpha=0.2)
        figure.suptitle(f"Holding OFF vs ON on moving weather | {time_s:g} s since first entry\n"
                        "Pink = weather frame active now; diamond = holding; star = arrived")
        return []

    times = np.r_[np.arange(0, end_time, frame_step_seconds), end_time]
    try:
        FuncAnimation(figure, draw_frame, frames=times).save(
            str(output / "comparison.gif"), writer="pillow", fps=fps, dpi=90)
    finally:
        plt.close(figure)
    return output / "comparison.gif"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weather-csv", type=Path, default=DEFAULT_CSV, help="Moving-weather CSV to use.")
    parser.add_argument("--start-seconds", type=float, default=30.0,
                        help="Seconds allowed for finding the first valid routes (main_v18.3.py uses 30).")
    parser.add_argument("--output-dir", type=Path)
    args, script_args = parser.parse_known_args()
    weather_csv = args.weather_csv.resolve()
    if not weather_csv.is_file():
        parser.error(f"{weather_csv} not found; run make_v183_moving_weather.py first.")
    if args.start_seconds <= 0:
        parser.error("--start-seconds must be positive.")

    script_bytes = SCRIPT.read_bytes()
    source = script_bytes.decode("utf-8")
    # An absolute path replaces the script's Input folder when the two are joined.
    source = replace_once(WEATHER_FILE, lambda m: f"WEATHER_FILE = {str(weather_csv)!r}", source, "WEATHER_FILE line")
    source = replace_once(OUTPUT_SECTION, lambda m: WINDOW_CODE + m.group(0), source, "section 1.7 heading")
    source = replace_once(CASE_HEADING, "moving weather boxes, each active for one frame", source, "case heading")
    source = replace_once(START_LIMIT, f"min({args.start_seconds!r}, TIME_LIMIT)", source, "starting-route time limit")

    output = (args.output_dir or EXPERIMENTS / "v183_dynamic_weather" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    sys.path.insert(0, str(SCRIPT.parent))
    sys.argv = [str(SCRIPT), *script_args, "--output-dir", str(output)]
    try:
        exec(compile(source, str(SCRIPT), "exec"), {"__file__": str(SCRIPT), "__name__": "__main__"})
        print(f"Animation: {animate(output)}")
    finally:
        if output.exists():
            (output / "trial_settings.json").write_text(json.dumps({
                "script": SCRIPT.name, "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
                "weather_csv": str(weather_csv), "start_seconds": args.start_seconds, "script_args": script_args,
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
