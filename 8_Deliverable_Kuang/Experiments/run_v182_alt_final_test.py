"""Test whether main_v18.2.py still solves when the final-altitude penalty is enabled.

NOTE: `w_alt_final` was removed from main_v18.2.py after this test (2026-12-06), so this
runner stops with a clear error on the current script. The saved results under
v182_alt_final_test/ were produced with the earlier script (see each manifest.json).

Each weight runs main_v18.2.py with only the value of `w_alt_final` replaced in
memory; the script file is never edited. Weight 0 is the unchanged baseline.
Options this runner does not recognise are passed on to main_v18.2.py.

Examples (run from 8_Deliverable_Kuang):
    python Experiments\\run_v182_alt_final_test.py
    python Experiments\\run_v182_alt_final_test.py --weights 0 1 10
    python Experiments\\run_v182_alt_final_test.py --flight-count 1 --weather-regions 1 --time-limit 30

Results go to Experiments/v182_alt_final_test/<timestamp>/ unless --output-dir is given.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

EXPERIMENTS = Path(__file__).resolve().parent
SCRIPT = EXPERIMENTS.parent / "main_v18.2.py"
ASSIGNMENT = re.compile(r"^(w_alt_final\s*=\s*)[^#\r\n]+", re.M)
FT_PER_M = 1 / 0.3048


def run_weight(source, weight, folder, script_args):
    """Run the full v18.2 script (holding OFF, then ON) with one final-altitude weight."""
    if len(ASSIGNMENT.findall(source)) != 1:
        raise RuntimeError("Expected exactly one 'w_alt_final = ...' line in main_v18.2.py.")
    source = ASSIGNMENT.sub(lambda match: f"{match.group(1)}{weight!r}  ", source)
    sys.argv = [str(SCRIPT), *script_args, "--output-dir", str(folder)]
    exec(compile(source, str(SCRIPT), "exec"), {"__file__": str(SCRIPT), "__name__": "__main__"})


def collect(weight, folder):
    """Read the saved results of one weight; one row per holding case."""
    rows = []
    for case in ("holding_off", "holding_on"):
        summary_path = folder / case / "run_summary.json"
        if not summary_path.exists():
            continue
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        row = {"w_alt_final": weight, "case": case, "status": result["status"],
               "reached_1pct_gap": result["status"] == "OPTIMAL",
               "solution_count": result["solution_count"], "runtime_seconds": result["runtime_seconds"]}
        if result["solution_count"] > 0:
            trajectories = pd.read_csv(folder / case / "trajectories.csv")
            final_m = trajectories.sort_values("t").groupby("acId", sort=False)["f1_z"].last()
            fixes = pd.read_csv(folder / case / "aircraft_summary.csv").set_index("acId")["star_fix"]
            penalty = weight * float(final_m.sum())
            row.update({
                "mip_gap_percent": 100 * result["mip_gap"],
                "objective": result["objective"], "objective_bound": result["objective_bound"],
                "absolute_gap": result["objective"] - result["objective_bound"],
                "altitude_penalty": penalty,
                "objective_without_altitude_penalty": result["objective"] - penalty,
                "total_fuel_kg": result["total_fuel_kg"], "airborne_seconds": result["airborne_seconds"],
                "total_distance_km": result["total_distance_km"], "hold_seconds": result["hold_seconds"],
                "mean_final_altitude_ft": float(final_m.mean()) * FT_PER_M,
                "final_fix_and_altitude_ft": "; ".join(
                    f"{ac.split('_')[0]} {fixes[ac]} {final_m[ac] * FT_PER_M:.0f}" for ac in final_m.index),
            })
        rows.append(row)
    return rows


def write_summary(output, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "summary.csv", index=False)
    lines = ["# v18.2 final-altitude penalty test", "",
             "`OPTIMAL` means the 1% MIP gap target was reached. `TIME_LIMIT` with solutions means feasible",
             "routes were found but the gap target was not reached in time. Objectives with different",
             "weights are not directly comparable; use `objective_without_altitude_penalty`.", "",
             "| w_alt_final | Case | Status | Reached 1% | Solve (s) | Gap (%) | Objective | Without altitude penalty "
             "| Fuel (kg) | Hold (s) | Mean final alt (ft) | STAR and final altitude (ft) |",
             "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        if "mip_gap_percent" not in row:
            lines.append(f'| {row["w_alt_final"]:g} | {row["case"]} | {row["status"]} | no | | | | | | | | |')
            continue
        lines.append(
            f'| {row["w_alt_final"]:g} | {row["case"]} | {row["status"]} | '
            f'{"yes" if row["reached_1pct_gap"] else "no"} | {row["runtime_seconds"]:.1f} | '
            f'{row["mip_gap_percent"]:.3f} | {row["objective"]:.1f} | '
            f'{row["objective_without_altitude_penalty"]:.1f} | {row["total_fuel_kg"]:.1f} | '
            f'{row["hold_seconds"]:.0f} | {row["mean_final_altitude_ft"]:.0f} | {row["final_fix_and_altitude_ft"]} |')
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0],
                        help="Final-altitude weights per metre to test (default: 0 1).")
    parser.add_argument("--output-dir", type=Path)
    args, script_args = parser.parse_known_args()
    if any(not math.isfinite(w) or w < 0 for w in args.weights) or len(set(args.weights)) != len(args.weights):
        parser.error("--weights must be distinct, finite and nonnegative.")
    output = (args.output_dir or EXPERIMENTS / "v182_alt_final_test" /
              datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    script_bytes = SCRIPT.read_bytes()  # Read once so every weight runs the same script text.
    source = script_bytes.decode("utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "script": SCRIPT.name,
        "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
        "weights": args.weights, "script_args": script_args, "python": sys.executable,
    }, indent=2), encoding="utf-8")
    sys.path.insert(0, str(SCRIPT.parent))
    rows, failed = [], False
    for weight in args.weights:
        folder = output / f"w_alt_final_{weight:g}"
        print(f"\n########## w_alt_final = {weight:g} ##########", flush=True)
        try:
            run_weight(source, weight, folder, script_args)
        except Exception as error:
            traceback.print_exc()
            failed = True
            rows.extend(collect(weight, folder))
            rows.append({"w_alt_final": weight, "case": "run", "status": f"ERROR: {error}",
                         "reached_1pct_gap": False})
        else:
            rows.extend(collect(weight, folder))
        write_summary(output, rows)
    print(f"\nSummary: {output / 'summary.md'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
