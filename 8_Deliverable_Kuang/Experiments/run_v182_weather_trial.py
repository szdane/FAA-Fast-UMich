"""Try different weather boxes and windows on main_v18.2.py without editing the script.

The weather settings are replaced in memory only. Options this runner does not
recognise are passed on to main_v18.2.py (for example --flight-count,
--time-limit, --holding-cost-factor).

Two ways to change the weather:

1. Change W1 only (W2 and W3 stay as main_v18.2.py defines them):
       --w1-window START END --w1-near-km N --w1-half-width-km W [--w1-far-km F]

2. Replace every box and window (count must match --weather-regions):
       --boxes-km  u0 v0 u1 v1  [u0 v0 u1 v1 ...]
       --windows-s start end    [start end ...]

3. Box in every flight at its own entry point for its own first interval:
       --pocket-every-flight
   Each flight gets three boxes: a wall 16 km ahead (44 km deep, 150 km to each
   side) and two side walls 2 km and 9 km to either side that reach 60 km behind.
   "Ahead" is the side of the entry point, along u, on which its nearest STAR lies.

All distances are in km in the weather axes: u runs along the first flight's
direct route from its entry point, v runs across it. Times are seconds since the
first entry. Results go to --output-dir, or to
Experiments/v182_weather_trial/<timestamp>/.

Example, boxing in the first flight for its first 400 s (run from 8_Deliverable_Kuang):
    python Experiments\\run_v182_weather_trial.py ^
        --boxes-km 16 -150 60 150  -60 -150 16 -2  -60 9 16 150 ^
        --windows-s 0 400  0 400  0 400
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
SCRIPT = EXPERIMENTS.parent / "main_v18.2.py"
W1_WINDOW = re.compile(r"^(WEATHER_WINDOWS_S = \[)\([^)]*\)", re.M)
ALL_WINDOWS = re.compile(r"^(WEATHER_WINDOWS_S = )\[[^\]]*\](\[:args\.weather_regions\])?", re.M)
W1_BOX = re.compile(r"^weather_boxes = \[\[[^\]]*\]\]", re.M)
SCENARIO = re.compile(r"^scenario = \{", re.M)
MIP_GAP = re.compile(r"^(MIP_GAP = )[0-9.eE+-]+", re.M)
# Inserted just before the scenario record is built; distances in metres.
POCKET_CODE = '''weather_boxes, WEATHER_WINDOWS_S = [], []
for _flight in aircraft:
    _u, _v = ((np.asarray(_flight["entry_xyz_m"][:2]) - weather_origin) @ weather_basis).tolist()
    _ahead = float(((np.asarray(_flight["star_xy_m"]) - weather_origin) @ weather_basis)[0]) - _u
    _sign = 1.0 if _ahead >= 0 else -1.0
    _front = sorted([_u + _sign * 16000.0, _u + _sign * 60000.0])
    _sides = sorted([_u + _sign * 16000.0, _u - _sign * 60000.0])
    weather_boxes += [[_front[0], _v - 150000.0, _front[1], _v + 150000.0],
                      [_sides[0], _v - 150000.0, _sides[1], _v - 2000.0],
                      [_sides[0], _v + 9000.0, _sides[1], _v + 150000.0]]
    WEATHER_WINDOWS_S += [(_flight["entry_seconds"], _flight["entry_seconds"] + TIMESTEP_DT)] * 3
'''


def replace_once(pattern, replacement, source, what):
    if len(pattern.findall(source)) != 1:
        raise RuntimeError(f"Expected exactly one {what} line in main_v18.2.py.")
    return pattern.sub(replacement, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--w1-window", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--w1-near-km", type=float, help="W1 near edge, km ahead of the first flight's entry.")
    parser.add_argument("--w1-far-km", type=float, help="W1 far edge in km; default keeps 85%% of the route length.")
    parser.add_argument("--w1-half-width-km", type=float, help="W1 extent to each side of the route, km.")
    parser.add_argument("--boxes-km", type=float, nargs="+", help="All boxes: u0 v0 u1 v1 per region.")
    parser.add_argument("--windows-s", type=float, nargs="+", help="All windows: start end per region.")
    parser.add_argument("--pocket-every-flight", action="store_true",
                        help="Box in every flight at its entry point for its own first interval.")
    parser.add_argument("--mip-gap", type=float, help="Optional optimality gap override, e.g. 0.02.")
    parser.add_argument("--output-dir", type=Path)
    args, script_args = parser.parse_known_args()
    if (args.w1_near_km is None) != (args.w1_half_width_km is None):
        parser.error("--w1-near-km and --w1-half-width-km must be given together.")
    if args.boxes_km and (args.w1_near_km is not None or args.w1_window):
        parser.error("Use either the --w1-* options or --boxes-km/--windows-s, not both.")
    if args.pocket_every_flight and (args.boxes_km or args.windows_s or args.w1_window or args.w1_near_km is not None):
        parser.error("--pocket-every-flight cannot be combined with other weather options.")
    if args.boxes_km and len(args.boxes_km) % 4:
        parser.error("--boxes-km needs four numbers per region.")
    if args.windows_s and len(args.windows_s) % 2:
        parser.error("--windows-s needs two numbers per region.")

    script_bytes = SCRIPT.read_bytes()
    source = script_bytes.decode("utf-8")
    if args.w1_window:
        start, end = args.w1_window
        source = replace_once(W1_WINDOW, lambda m: f"{m.group(1)}({start!r}, {end!r})", source, "WEATHER_WINDOWS_S")
    if args.w1_near_km is not None:
        far = "0.85 * route_length" if args.w1_far_km is None else repr(args.w1_far_km * 1000)
        half = args.w1_half_width_km * 1000
        source = replace_once(W1_BOX, f"weather_boxes = [[{args.w1_near_km * 1000!r}, {-half!r}, {far}, {half!r}]]",
                              source, "weather_boxes")
    if args.windows_s:
        windows = [(args.windows_s[i], args.windows_s[i + 1]) for i in range(0, len(args.windows_s), 2)]
        source = replace_once(ALL_WINDOWS, lambda m: f"{m.group(1)}{windows!r}", source, "WEATHER_WINDOWS_S")
    if args.boxes_km:
        boxes = [[1000 * value for value in args.boxes_km[i:i + 4]] for i in range(0, len(args.boxes_km), 4)]
        # Override the finished box list just before the scenario record is built.
        source = replace_once(SCENARIO, f"weather_boxes = {boxes!r}\nscenario = {{", source, "scenario = {")
    if args.pocket_every_flight:
        source = replace_once(SCENARIO, lambda m: POCKET_CODE + "scenario = {", source, "scenario = {")
    if args.mip_gap is not None:
        source = replace_once(MIP_GAP, lambda m: f"{m.group(1)}{args.mip_gap!r}", source, "MIP_GAP")

    output = (args.output_dir or EXPERIMENTS / "v182_weather_trial" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    sys.path.insert(0, str(SCRIPT.parent))
    sys.argv = [str(SCRIPT), *script_args, "--output-dir", str(output)]
    try:
        exec(compile(source, str(SCRIPT), "exec"), {"__file__": str(SCRIPT), "__name__": "__main__"})
    finally:
        if output.exists():
            (output / "trial_settings.json").write_text(json.dumps({
                "script": SCRIPT.name, "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
                "w1_window_s": args.w1_window, "w1_near_km": args.w1_near_km, "w1_far_km": args.w1_far_km,
                "w1_half_width_km": args.w1_half_width_km, "boxes_km": args.boxes_km, "windows_s": args.windows_s,
                "pocket_every_flight": args.pocket_every_flight,
                "mip_gap_override": args.mip_gap, "script_args": script_args,
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
