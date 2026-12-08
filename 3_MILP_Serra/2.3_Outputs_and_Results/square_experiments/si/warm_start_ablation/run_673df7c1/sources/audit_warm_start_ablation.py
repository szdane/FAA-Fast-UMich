"""Audit elapsed clocks and optionally repeat anomalous ablation attempts.

Retains original attempts. Repeats use identical solver settings, a fresh
output directory, and fresh warm-start preparation when applicable.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from run_warm_start_ablation import flatten_summary, write_results
from run_capsule_warm_start import start_evidence


def timing(row, summary, log):
    content = log.read_text(errors='replace')
    durations = re.findall(r'Explored [\d,]+ nodes .*? in ([\d.]+) seconds', content)
    work = re.findall(r'\(([\d.]+) work units\)', content)
    bounds = re.findall(r'Best objective [^,\n]+, best bound ([+-]?[\d.]+(?:e[+-]?\d+)?)', content, re.I)
    if row.get('best_bound') is None and bounds:
        row['best_bound'] = float(bounds[-1])
    rounds = summary.get('rounds') or []
    runtime = sum(r['runtime'] for r in rounds) if rounds else float(durations[-1]) if durations else None
    row['solver_runtime_seconds'] = runtime
    row['solver_work_units'] = float(work[-1]) if work else None
    measured = row.get('solve_wall_seconds')
    row['timing_anomaly'] = bool(runtime is not None and measured is not None and
                                  abs(runtime-measured) > max(1.0, .05*measured))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--repeat-anomalies', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    settings = json.loads((output / 'settings.json').read_text())
    if 'finished_utc' not in settings:
        parser.error('The primary run must finish before auditing')
    original = json.loads((output / 'results.json').read_text())
    attempts_path = output / 'attempts.json'
    if attempts_path.exists():
        parser.error('This run already has an audit; preserve its attempts and use a new audit explicitly')
    attempts, primary = [], []
    for initial in original:
        row = dict(initial)
        folder = output / f'n{row["flights"]}_{row["arm"]}'
        row['run_folder'] = str(folder)
        if (folder / 'summary.json').exists():
            summary = json.loads((folder / 'summary.json').read_text())
            timing(row, summary, folder / 'console.log')
        attempts.append(dict(row, primary=not (args.repeat_anomalies and row.get('timing_anomaly'))))
        if args.repeat_anomalies and row.get('timing_anomaly'):
            repeat_folder = output / 'timing_repeats' / folder.name
            repeat_folder.mkdir(parents=True, exist_ok=False)
            command = json.loads((folder / 'command.json').read_text())
            command[command.index('--output-dir')+1] = str(repeat_folder)
            (repeat_folder / 'command.json').write_text(json.dumps(command, indent=2))
            print(f'Repeating clock-anomalous n={row["flights"]} {row["arm"]}: {repeat_folder}', flush=True)
            log = repeat_folder / 'console.log'
            started = time.perf_counter()
            with log.open('w') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            wall = time.perf_counter()-started
            if row['arm'] == 'warm':
                (repeat_folder / 'start_evidence.json').write_text(json.dumps(start_evidence(log), indent=2))
            if process.returncode or not (repeat_folder / 'summary.json').exists():
                replacement = dict(flights=row['flights'], arm=row['arm'], process_wall_seconds=wall,
                                   error=f'Timing repeat failed (exit {process.returncode})')
            else:
                summary = json.loads((repeat_folder / 'summary.json').read_text())
                replacement = flatten_summary(summary, row['arm'], row['flights'], wall, log)
                timing(replacement, summary, log)
            replacement['run_folder'] = str(repeat_folder)
            replacement['repeats'] = str(folder)
            attempts.append(dict(replacement, primary=True))
            row = replacement
            print(f'Repeat finished: status={row.get("status")}, validated={row.get("validated")}, '
                  f'clock anomaly={row.get("timing_anomaly")}', flush=True)
        primary.append(row)
        attempts_path.write_text(json.dumps(attempts, indent=2))
    settings['timing_audit'] = dict(repeat_anomalies=args.repeat_anomalies,
        tolerance='Difference greater than max(1 second, 5% of Python solve duration)',
        note='Gurobi Runtime and Python perf_counter can disagree across host sleep or clock changes; cause not established.',
        primary_runs=[r['run_folder'] for r in primary], total_attempts=len(attempts),
        finished_utc=datetime.now(timezone.utc).isoformat())
    content = Path(__file__).read_bytes()
    (output / 'sources' / Path(__file__).name).write_bytes(content)
    settings['timing_audit']['source_sha256'] = hashlib.sha256(content).hexdigest()
    (output / 'settings.json').write_text(json.dumps(settings, indent=2))
    write_results(output, primary, settings)
    lines = ['', '## Timing audit and retained attempts', '',
        'Python solve/process durations use `perf_counter`. Gurobi Runtime is recorded separately in the CSV. '
        'Some attempts had substantial clock disagreement; host sleep or a clock change is a possible explanation, not an established cause. '
        'Original attempts are preserved in their folders and in `attempts.json`. '
        'Identical-setting fresh repeats replace flagged attempts in the primary table when requested. '
        'A repeated clock anomaly leaves wall-time interpretation unresolved.', '',
        '| Flights | Arm | Attempt | Gurobi runtime (s) | Python solve duration (s) | Clock anomaly | Primary |',
        '| ---: | --- | --- | ---: | ---: | --- | --- |']
    for row in attempts:
        def num(key):
            value = row.get(key)
            return '—' if value is None else f'{value:.3f}'
        lines.append(f'| {row["flights"]} | {row["arm"]} | {Path(row["run_folder"]).relative_to(output)} | '
                     f'{num("solver_runtime_seconds")} | {num("solve_wall_seconds")} | '
                     f'{row.get("timing_anomaly")} | {row["primary"]} |')
    with (output / 'report.md').open('a') as report:
        report.write('\n'.join(lines)+'\n')
    print(output / 'report.md')


if __name__ == '__main__':
    main()
