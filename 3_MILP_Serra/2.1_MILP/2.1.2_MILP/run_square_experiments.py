"""Compare SI capsules with discrete square separation + validation.

Run from the repository root with the project Python environment:
    3_MILP_Serra/.venv/bin/python \
        3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_square_experiments.py

Each case gets its own cumulative solve/validation budget. Weather is excluded.
Both methods use metres and seconds, the SI objective, and identical flight inputs.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid

import pandas as pd
from milp_multiple_Debug_SI import SEP_HOR_M, SEP_VERT_M


BASE = Path(__file__).resolve().parent
MODES = ('capsule', 'discrete-validation')
MODEL_SCRIPT = BASE / 'milp_multiple_Debug_SI.py'
SI_SETTINGS = dict(units='metres_seconds', position_units='m', time_units='s',
                   horizontal_separation_m=SEP_HOR_M, vertical_separation_m=SEP_VERT_M,
                   formulation='si-unit-vector-v1', model_script=str(MODEL_SCRIPT))


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('must be finite and positive')
    return value


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def write_comparison(rows, output_dir):
    """Refresh both outputs after every case, including failed subprocesses."""
    pd.DataFrame(rows).to_csv(output_dir / 'comparison.csv', index=False)
    lines = [
        '# SI square separation experiment', '',
        f'Units: metres and seconds. Separation: {SEP_HOR_M:g} m horizontal, {SEP_VERT_M:g} m vertical. Weather excluded. See `settings.json` for settings and exact commands.', '',
        '| Flights | Seed | Method | Outcome | Solve + validation (s) | Objective | Gap (%) | Validation | Cuts |',
        '| ---: | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |',
    ]
    for row in rows:
        def number(key, digits=3):
            value = row.get(key)
            return '—' if value is None else f'{value:.{digits}f}'
        if row.get('error'):
            outcome = 'Process failed; see console.log'
        elif row.get('solutions', 0) == 0:
            outcome = f'No incumbent (status {row.get("status")})'
        elif row['status'] == 2:
            outcome = 'Optimal'
        else:
            outcome = f'Incumbent (status {row["status"]})'
        validation = {True: 'Passed', False: 'Failed', None: 'Unavailable'}[row.get('validated')]
        gap = '—' if row.get('gap') is None else f'{100*row["gap"]:.3f}'
        lines.append(f'| {row["flights"]} | {row["seed"]} | {row["mode"]} | {outcome} | '
                     f'{number("solve_wall_seconds")} | {number("objective", 6)} | {gap} | '
                     f'{validation} | {row.get("cuts", "—")} |')
    lines += [
        '', '## Interpretation', '',
        '- The capsule method uses the SI bounded-unit-direction formulation with square end caps; it is a nonconvex model, and does not guarantee synchronized continuous-time separation.',
        '- The discrete method uses waypoint MILP constraints, validates every active affine interval using active-face/corner events, adds witness-time constraints for conflicts, and re-solves within the remaining budget (up to 100 rounds). Validation is numerical, without PVS certificates.',
        '- A time limit with no incumbent does not establish infeasibility. Gurobi may exceed its requested limit while terminating.',
        '- Flight selection takes the first requested rows of the input CSV, then sorts them by entry time. Staggered arrivals can produce few overlapping active intervals; zero cuts means the refinement loop was unnecessary for that case.',
        '- Positions and validation use east/north/altitude metres. The objective sums three-axis L1 distances in nautical miles plus the per-step time penalty; it differs from the older degree-based objective, so their objective values and timing results are not directly comparable. Latitude/longitude and feet columns in trajectory CSVs are convenience conversions.',
        '- Each case folder includes console/solver logs and a JSON summary. A trajectory CSV is written when an incumbent is available; inspect validation before treating it as a passing result.',
        '',
    ]
    (output_dir / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--flights', type=positive_int, nargs='+', default=[1, 2, 3, 4, 5],
                        help='Flight counts to test (default: 1 2 3 4 5)')
    parser.add_argument('--time-limit', type=positive_float, default=60,
                        help='Cumulative solve/validation seconds per case (default: 60)')
    parser.add_argument('--horizon-minutes', type=positive_float, default=800)
    parser.add_argument('--threads', type=positive_int, default=4)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    parser.add_argument('--output-dir', type=Path,
                        help='Empty output directory; default: a new folder under square_experiments/si/runs')
    args = parser.parse_args()
    if any(seed < 0 or seed > 2_000_000_000 for seed in args.seeds):
        parser.error('--seeds must be between 0 and 2000000000')
    input_path = BASE.parent / '2.1.1_Input_Data/entry_exit_points.csv'
    available = len(pd.read_csv(input_path))
    if max(args.flights) > available:
        parser.error(f'Input contains only {available} flights')
    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else
                  BASE.parents[1] / '2.3_Outputs_and_Results/square_experiments/si/runs' / f'run_{uuid.uuid4().hex[:8]}')
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error('--output-dir must be empty; choose a new directory for this run')
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(flights=list(dict.fromkeys(args.flights)), time_limit_seconds=args.time_limit,
                    horizon_minutes=args.horizon_minutes, threads=args.threads,
                    seeds=list(dict.fromkeys(args.seeds)), modes=list(dict.fromkeys(args.modes)),
                    weather=False, input=str(input_path), python=sys.executable, commands=[], **SI_SETTINGS)
    rows = []
    failed = False
    print(f'Results: {output_dir}', flush=True)
    print(f'{len(settings["flights"])*len(settings["seeds"])*len(settings["modes"])} cases; '
          f'{args.time_limit:g} seconds requested per case', flush=True)
    for seed in settings['seeds']:
        for count in settings['flights']:
            for mode in settings['modes']:
                folder = output_dir / f'{mode}_n{count}_seed{seed}'
                folder.mkdir()
                command = [sys.executable, '-u', str(MODEL_SCRIPT),
                           '--shape', 'square', '--no-weather', '--flights', str(count),
                           '--separation-mode', mode, '--time-limit', str(args.time_limit),
                           '--horizon-minutes', str(args.horizon_minutes), '--seed', str(seed),
                           '--threads', str(args.threads), '--output-dir', str(folder)]
                settings['commands'].append(command)
                (output_dir / 'settings.json').write_text(json.dumps(settings, indent=2))
                print(f'Running {mode}, n={count}, seed={seed}\n  Log: {folder / "console.log"}', flush=True)
                with (folder / 'console.log').open('w') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode or not (folder / 'summary.json').exists():
                    failed = True
                    rows.append(dict(mode=mode, flights=count, seed=seed,
                                     error=result.returncode or 'Missing summary'))
                    print(f'FAILED: inspect {folder / "console.log"}', flush=True)
                else:
                    summary = json.loads((folder / 'summary.json').read_text())
                    validation = summary.get('validation') or {}
                    rows.append({**{key: value for key, value in summary.items()
                                    if key != 'validation' and not isinstance(value, (dict, list))},
                                 'validated': validation.get('passed'),
                                 'conflicts': len(validation['conflicts']) if validation else None,
                                 'checked_intervals': validation.get('checked_intervals'),
                                 'minimum_normalized_clearance': validation.get('minimum_normalized_clearance'),
                                 'validation_rounds': len(summary['rounds'])})
                    print(f'Finished: {summary["solve_wall_seconds"]:.3f}s, '
                          f'objective={summary.get("objective")}, '
                          f'validated={validation.get("passed")}, cuts={summary["cuts"]}', flush=True)
                write_comparison(rows, output_dir)
    print(f'Comparison: {output_dir / "comparison.csv"}\nReport: {output_dir / "report.md"}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
