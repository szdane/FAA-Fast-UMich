"""Test whether a wide, long-lasting weather wall makes main_v18.2.py choose a hold.

Every flight gets one straight wall in front of its entry point, active from that
flight's own entry time for --active-seconds. The weather is replaced in memory
only; main_v18.2.py is never edited. Options this runner does not recognise are
passed on to main_v18.2.py (for example --flight-count, --time-limit).

The wall sits --near-km ahead of the entry point, is --depth-km deep, and reaches
--half-width-km to each side. "Ahead" is the side of the entry point, along the
shared weather axis u, on which the flight's nearest STAR lies.

Examples (run from 8_Deliverable_Kuang):
    python Experiments\\run_v182_wall_trial.py --active-seconds 1200 --flight-count 1 --weather-regions 1
    python Experiments\\run_v182_wall_trial.py --active-seconds 1200

Results go to --output-dir, or to Experiments/v182_wall_trial/<timestamp>/.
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
SCENARIO = re.compile(r"^scenario = \{", re.M)
MIP_GAP = re.compile(r"^(MIP_GAP = )[0-9.eE+-]+", re.M)
# Inserted just before the scenario record is built; distances in metres.
WALL_CODE = '''weather_boxes, WEATHER_WINDOWS_S = [], []
for _flight in aircraft:
    _u, _v = ((np.asarray(_flight["entry_xyz_m"][:2]) - weather_origin) @ weather_basis).tolist()
    _ahead = float(((np.asarray(_flight["star_xy_m"]) - weather_origin) @ weather_basis)[0]) - _u
    _sign = 1.0 if _ahead >= 0 else -1.0
    _edges = sorted([_u + _sign * {near!r}, _u + _sign * {far!r}])
    weather_boxes.append([_edges[0], _v - {half!r}, _edges[1], _v + {half!r}])
    WEATHER_WINDOWS_S.append((_flight["entry_seconds"], _flight["entry_seconds"] + {active!r}))
'''


def replace_once(pattern, replacement, source, what):
    if len(pattern.findall(source)) != 1:
        raise RuntimeError(f"Expected exactly one {what} line in main_v18.2.py.")
    return pattern.sub(replacement, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--active-seconds", type=float, required=True,
                        help="How long each wall stays active after its flight enters.")
    parser.add_argument("--near-km", type=float, default=16.0, help="Wall near edge, km ahead of the entry point.")
    parser.add_argument("--depth-km", type=float, default=44.0, help="Wall depth along the route, km.")
    parser.add_argument("--half-width-km", type=float, default=300.0, help="Wall extent to each side, km.")
    parser.add_argument("--mip-gap", type=float, help="Optional optimality gap override, e.g. 0.01.")
    parser.add_argument("--output-dir", type=Path)
    args, script_args = parser.parse_known_args()
    if min(args.active_seconds, args.near_km, args.depth_km, args.half_width_km) <= 0:
        parser.error("Wall duration and distances must be positive.")

    script_bytes = SCRIPT.read_bytes()
    source = script_bytes.decode("utf-8")
    wall = WALL_CODE.format(near=args.near_km * 1000, far=(args.near_km + args.depth_km) * 1000,
                            half=args.half_width_km * 1000, active=args.active_seconds)
    source = replace_once(SCENARIO, lambda m: wall + "scenario = {", source, "scenario = {")
    if args.mip_gap is not None:
        source = replace_once(MIP_GAP, lambda m: f"{m.group(1)}{args.mip_gap!r}", source, "MIP_GAP")

    output = (args.output_dir or EXPERIMENTS / "v182_wall_trial" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    sys.path.insert(0, str(SCRIPT.parent))
    sys.argv = [str(SCRIPT), *script_args, "--output-dir", str(output)]
    try:
        exec(compile(source, str(SCRIPT), "exec"), {"__file__": str(SCRIPT), "__name__": "__main__"})
    finally:
        if output.exists():
            (output / "trial_settings.json").write_text(json.dumps({
                "script": SCRIPT.name, "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
                "wall_active_seconds": args.active_seconds, "wall_near_km": args.near_km,
                "wall_depth_km": args.depth_km, "wall_half_width_km": args.half_width_km,
                "mip_gap_override": args.mip_gap, "script_args": script_args,
            }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
