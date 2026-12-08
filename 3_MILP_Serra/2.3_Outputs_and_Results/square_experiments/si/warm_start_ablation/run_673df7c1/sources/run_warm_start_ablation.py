"""Run paired SI square-end-cap capsule solves with and without warm starts.

Cold and warm arms have the same capsule budget. Warm arms additionally
generate a fresh validated discrete start using the SI CLI. All runs are
serial, without weather; historical starts and results are never reused.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import uuid

import gurobipy
import pandas as pd

from run_capsule_warm_start import start_evidence
from run_square_experiments import BASE, MODEL_SCRIPT, SI_SETTINGS, positive_float, positive_int


def flatten_summary(summary, arm, count, wall_seconds, log):
    validation = summary.get('validation') or {}
    warm = summary.get('warm_start') or {}
    generation = warm.get('generation') or {}
    evidence = start_evidence(log) if arm == 'warm' else {}
    explored = re.findall(r'Explored ([\d,]+) nodes', log.read_text(errors='replace'))
    return dict(
        flights=count, arm=arm, status=summary.get('status'), solutions=summary.get('solutions', 0),
        objective=summary.get('objective'), best_bound=summary.get('bound'), gap=summary.get('gap'),
        build_seconds=summary.get('build_seconds'),
        solve_wall_seconds=summary.get('solve_wall_seconds'), process_wall_seconds=wall_seconds,
        start_preparation_seconds=warm.get('preparation_seconds', 0),
        start_generated=warm.get('generated', False), start_applied=warm.get('applied', False),
        start_accepted=evidence.get('loaded'), start_path=warm.get('source'),
        precursor_status=generation.get('status'), precursor_solve_seconds=generation.get('solve_wall_seconds'),
        precursor_validated=(generation.get('validation') or {}).get('passed'),
        validated=validation.get('passed'), conflicts=len(validation.get('conflicts', [])) if validation else None,
        checked_intervals=validation.get('checked_intervals'),
        minimum_normalized_clearance=validation.get('minimum_normalized_clearance'),
        nodes=int(explored[-1].replace(',', '')) if explored else None,
        variables=summary.get('variables'), binaries=summary.get('binaries'),
        quadratic_constraints=summary.get('quadratic_constraints'), steps=summary.get('steps'),
        horizon_minutes=summary.get('horizon_minutes'),
        constraint_violation=summary.get('constraint_violation'),
        bound_violation=summary.get('bound_violation'), integrality_violation=summary.get('integrality_violation'),
        time_limit_seconds=summary.get('time_limit_seconds'))


def outcome(row):
    if row.get('error'):
        return 'Process failed'
    if not row.get('solutions'):
        return f'No incumbent (status {row.get("status")})'
    return 'Optimal' if row.get('status') == 2 else f'Incumbent (status {row.get("status")})'


def write_results(output, rows, settings):
    pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
    (output / 'results.json').write_text(json.dumps(rows, indent=2))
    finished = len(rows) == 2*len(settings['flights'])
    lines = ['# SI capsule warm-start ablation', '',
        f'Status: {"complete" if finished else "running"}; {len(rows)}/{2*len(settings["flights"])} runs recorded.', '',
        f'Capsule separation with square end caps; 152.4 m horizontal and 30.48 m vertical clearance. '
        f'Weather excluded. Seed {settings["seed"]}; {settings["threads"]} threads; '
        f'{settings["dt"]:g} s timesteps; {settings["horizon_minutes"]:g} minute minimum horizon. '
        f'Each arm has a {settings["time_limit_seconds"]:g} s capsule solve/validation budget; warm arms '
        f'add up to {settings["warm_start_time_limit_seconds"]:g} s for a fresh discrete start.', '',
        '| Flights | Arm | Outcome | Capsule solve (s) | Start preparation (s) | Total process (s) | Objective | Gap (%) | Start accepted | Interval validation |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for row in sorted(rows, key=lambda r: (r['flights'], r['arm'])):
        def number(key, digits=3):
            value = row.get(key)
            return '—' if value is None else f'{value:.{digits}f}'
        gap = '—' if row.get('gap') is None else f'{100*row["gap"]:.3f}'
        accepted = {True: 'Yes', False: 'Unconfirmed', None: '—'}[row.get('start_accepted')]
        validated = {True: 'Passed', False: 'Failed', None: 'Unavailable'}[row.get('validated')]
        lines.append(f'| {row["flights"]} | {row["arm"]} | {outcome(row)} | '
                     f'{number("solve_wall_seconds")} | {number("start_preparation_seconds")} | '
                     f'{number("process_wall_seconds")} | {number("objective", 6)} | {gap} | '
                     f'{accepted} | {validated} |')
    lines += ['', '## Pairwise observations', '']
    for count in settings['flights']:
        pair = {r['arm']: r for r in rows if r['flights'] == count}
        if len(pair) < 2:
            continue
        cold, warm = pair['cold'], pair['warm']
        text = f'- **{count} flights:** cold {outcome(cold).lower()}, warm {outcome(warm).lower()}.'
        if cold.get('objective') is not None and warm.get('objective') is not None:
            text += f' Incumbent objectives: {cold["objective"]:.6f} vs {warm["objective"]:.6f} (lower is better).'
        if not warm.get('start_applied'):
            text += ' Warm preparation did not produce an applied start; this arm is not evidence of a warm-start benefit.'
        if cold.get('status') == warm.get('status') == 2:
            text += (f' Capsule solve time ratio cold/warm: '
                     f'{cold["solve_wall_seconds"]/max(warm["solve_wall_seconds"], 1e-12):.2f}; '
                     f'total-process ratio: {cold["process_wall_seconds"]/max(warm["process_wall_seconds"], 1e-12):.2f}.')
        if cold.get('validated') is False or warm.get('validated') is False:
            text += ' At least one incumbent failed interval validation; compare solver feasibility and trajectory validity separately.'
        lines.append(text)
    lines += ['', '## Method and interpretation', '',
        '- This ablates only warm-start initialization of the same SI capsule formulation with square end caps. The discrete model is the start generator, not a second main-solve treatment.',
        '- Each flight count selects the first N CSV rows and then sorts them by entry time. See `settings.json` for IDs and relative entry times. These inputs are staggered, not a simultaneous dense-traffic stress test.',
        '- The horizon is extended through recorded exits. The 10-flight case may therefore have more steps than smaller cases; both arms of each pair use the same horizon.',
        '- Runs are serial to avoid competing solver processes. Pair order alternates cold/warm then warm/cold across flight counts. One seed and one repetition per arm describe these cases only.',
        '- Main solve budgets are matched. Warm generation is an additional cost. Start-preparation time includes generation/build/validation/transfer; total-process time includes Python startup, all construction and solves, validation and output.',
        '- Every warm arm starts with an empty output directory, so its start is freshly generated. A generated/applied partial start is distinct from Gurobi confirming acceptance; see `start_evidence.json` and solver logs.',
        '- Warm preparation failure is recorded even if the SI CLI continues without a start. Cold runs are independent and always attempted.',
        '- A time limit without an incumbent is not an infeasibility proof. A time-limited incumbent gap is not a proof of optimality, and solve-time ratios are only reported when both arms prove optimality.',
        '- Capsule constraints do not guarantee synchronized continuous-time aircraft separation. The numerical square interval validator independently checks active affine intervals, including terminal arrival intervals. A failed validation is retained and labeled.',
        '- Objectives are the same across both arms: three-axis L1 travel in nautical miles plus the per-step time penalty. Lower is better. An incumbent failing validation is not a passing trajectory.',
        '- `comparison.csv` and `results.json` contain bounds, gaps, solver quality, start-generation metrics and validation. Per-run folders contain exact commands, logs, summaries and any incumbent trajectories.', '',
        'Reproduce with the command in `settings.json`. Source snapshots and SHA-256 hashes are retained in `sources/`.', '']
    (output / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flights', type=positive_int, nargs='+', default=[2, 3, 5, 10])
    parser.add_argument('--time-limit', type=positive_float, default=300)
    parser.add_argument('--warm-start-time-limit', type=positive_float, default=60)
    parser.add_argument('--horizon-minutes', type=positive_float, default=800)
    parser.add_argument('--dt', type=positive_float, default=300)
    parser.add_argument('--threads', type=positive_int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2_000_000_000:
        parser.error('--seed must be in [0, 2000000000]')
    flights = list(dict.fromkeys(args.flights))
    input_path = BASE.parent / '2.1.1_Input_Data/entry_exit_points.csv'
    data = pd.read_csv(input_path)
    if max(flights) > len(data):
        parser.error(f'Input has only {len(data)} flights')
    output = (args.output_dir.expanduser().resolve() if args.output_dir else
              BASE.parents[1] / '2.3_Outputs_and_Results/square_experiments/si/warm_start_ablation' /
              f'run_{uuid.uuid4().hex[:8]}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('--output-dir must be empty')
    output.mkdir(parents=True, exist_ok=True)
    sources = output / 'sources'
    sources.mkdir()
    hashes = {}
    for path in [Path(__file__), MODEL_SCRIPT, BASE / 'capsule_geometry_si.py',
                 BASE / 'capsule_warm_start.py', BASE / 'square_validation.py', input_path]:
        content = path.read_bytes()
        (sources / path.name).write_bytes(content)
        hashes[str(path)] = hashlib.sha256(content).hexdigest()
    selection = {}
    for count in flights:
        selected = data.iloc[:count].sort_values('entry_rectime')
        entry = pd.to_datetime(selected.entry_rectime)
        selection[count] = dict(flight_ids=selected.acId.tolist(), epoch=str(entry.min()),
            entry_seconds=(entry-entry.min()).dt.total_seconds().tolist(),
            latest_exit_seconds=(pd.to_datetime(selected.exit_rectime).max()-entry.min()).total_seconds())
    settings = dict(flights=flights, time_limit_seconds=args.time_limit,
                    warm_start_time_limit_seconds=args.warm_start_time_limit, horizon_minutes=args.horizon_minutes,
                    dt=args.dt, seed=args.seed, threads=args.threads, weather=False,
                    shape='square', separation_mode='capsule', input=str(input_path),
                    selection=selection, python=sys.executable, python_version=sys.version,
                    gurobi_version=gurobipy.gurobi.version(), platform=platform.platform(),
                    source_sha256=hashes, started_utc=datetime.now(timezone.utc).isoformat(),
                    command=[sys.executable, *sys.argv], commands=[], **SI_SETTINGS)
    rows = []
    failed = False
    write_results(output, rows, settings)
    print(f'Results: {output}', flush=True)
    for index, count in enumerate(flights):
        for arm in (('cold', 'warm') if index % 2 == 0 else ('warm', 'cold')):
            folder = output / f'n{count}_{arm}'
            folder.mkdir()
            command = [sys.executable, '-u', str(MODEL_SCRIPT), '--flights', str(count),
                '--shape', 'square', '--separation-mode', 'capsule', '--no-weather',
                '--horizon-minutes', str(args.horizon_minutes), '--dt', str(args.dt),
                '--seed', str(args.seed), '--threads', str(args.threads),
                '--time-limit', str(args.time_limit), '--output-dir', str(folder)]
            if arm == 'warm':
                command += ['--warm-start', '--warm-start-time-limit', str(args.warm_start_time_limit)]
            settings['commands'].append(command)
            (output / 'settings.json').write_text(json.dumps(settings, indent=2))
            (folder / 'command.json').write_text(json.dumps(command, indent=2))
            print(f'Running n={count} {arm}; log: {folder / "console.log"}', flush=True)
            started = time.perf_counter()
            log = folder / 'console.log'
            with log.open('w') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            wall = time.perf_counter()-started
            if process.returncode or not (folder / 'summary.json').exists():
                failed = True
                row = dict(flights=count, arm=arm, process_wall_seconds=wall,
                           error=f'Process exit {process.returncode}; inspect console.log')
            else:
                summary = json.loads((folder / 'summary.json').read_text())
                row = flatten_summary(summary, arm, count, wall, log)
            if arm == 'warm':
                (folder / 'start_evidence.json').write_text(json.dumps(start_evidence(log), indent=2))
            rows.append(row)
            write_results(output, rows, settings)
            print(f'Finished n={count} {arm}: {outcome(row)}, objective={row.get("objective")}, '
                  f'validated={row.get("validated")}, total={wall:.3f}s', flush=True)
    settings['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (output / 'settings.json').write_text(json.dumps(settings, indent=2))
    print(f'Complete: {output / "report.md"}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
