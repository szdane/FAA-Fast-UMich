"""Diagnose SI capsule feasibility using a validated SI discrete trajectory.

Default: two flights, no weather, 800-minute horizon; discrete solve (60 s),
fixed-position capsule feasibility probe (30 s), warm capsule optimization
(300 s). The fixed-position probe leaves arrival/STAR flags free and uses
objective zero. Capsule auxiliary variables are completed by Gurobi.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid

from run_square_experiments import BASE, MODEL_SCRIPT, SI_SETTINGS, positive_float, positive_int


def start_evidence(log_path):
    lines = log_path.read_text(errors='replace').splitlines()
    evidence = [line.strip() for line in lines
                if 'mip start' in line.lower() or ('violates constraint' in line.lower())]
    loaded = any('loaded user mip start' in line.lower() for line in evidence)
    return dict(loaded=loaded, log_lines=evidence,
                interpretation=('Gurobi loaded a completed user MIP start.' if loaded else
                                'No start-loading confirmation. This does not prove trajectory infeasibility.'))


def write_report(folder, cases):
    (folder / 'diagnostic.json').write_text(json.dumps(cases, indent=2))
    lines = ['# SI capsule warm-start diagnostic', '',
             f'Positions and validation use metres; time uses seconds. Separation: {SI_SETTINGS["horizontal_separation_m"]:g} m horizontal, {SI_SETTINGS["vertical_separation_m"]:g} m vertical. The discrete trajectory is validated before transfer. Weather is excluded.', '',
             '| Flights | Stage | Outcome | Time (s) | Objective | Start loaded | Interval validation |',
             '| ---: | --- | --- | ---: | ---: | --- | --- |']
    for case in cases:
        summary = case.get('summary', {})
        status = summary.get('status')
        if case.get('error'):
            outcome = case['error']
        elif status == 3:
            outcome = 'Proven infeasible'
        elif summary.get('solutions', 0):
            outcome = 'Feasible' if case['stage'] == 'fixed_probe' else ('Optimal' if status == 2 else 'Feasible incumbent')
        else:
            outcome = f'No incumbent (status {status})'
        elapsed = summary.get('solve_wall_seconds')
        objective = summary.get('objective')
        validation = (summary.get('validation') or {}).get('passed')
        loaded = case.get('start_evidence', {}).get('loaded')
        cells = [str(case['flights']), case['stage'], outcome,
                 '—' if elapsed is None else f'{elapsed:.3f}',
                 '—' if objective is None else f'{objective:.6f}',
                 {True: 'Yes', False: 'Unconfirmed', None: '—'}[loaded],
                 {True: 'Passed', False: 'Failed', None: 'Unavailable'}[validation]]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '## How to read this diagnostic', '',
              '- `discrete` must have an incumbent that passes full-interval numerical validation before the capsule stages run.',
              '- `fixed_probe` holds every position at the exported discrete value (within solver tolerances). Arrival flags and STAR choices remain free. Its objective is zero, so compare its feasibility rather than its objective with other stages.',
              '- A feasible fixed probe shows the capsule model can represent these positions. Proven infeasibility shows that these fixed positions cannot satisfy the capsule model under its current tolerances. A time limit without an incumbent leaves compatibility unresolved.',
              '- `warm_capsule` uses a partial MIP start for positions, arrival flags, and STAR choices, with the original objective and free trajectories. Gurobi must complete the nonlinear geometry and branch variables. A start failure may reflect incomplete search, bookkeeping assignments, numerical problems, or formulation differences.',
              '- A loaded start confirms Gurobi accepted a completed user start. A later incumbent alone does not establish start acceptance; inspect the extracted solver messages below. The optimizer may move positions after the start.',
              '- `cold_capsule`, when requested, uses the same capsule settings without a supplied start.',
              '- All stages use the SI model with bounded unit directions and square end caps. The SI objective differs from the old degree-based objective; their objective values and timings are not directly comparable. Capsule feasibility and synchronized continuous-time validation are separate results. This numerical active-face/corner validator does not create PVS certificates.',
              '- A timeout is not an infeasibility proof. Requested time budgets may be exceeded during solver termination.', '',
              '## MIP-start messages', '']
    for case in cases:
        if 'start_evidence' not in case:
            continue
        lines += [f'### {case["stage"]}, {case["flights"]} flights', '',
                  case['start_evidence']['interpretation'], '', '```text',
                  *case['start_evidence']['log_lines'], '```', '']
    lines += ['Settings and exact commands: `settings.json`. Full results: `diagnostic.json`.', '']
    (folder / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--flights', type=positive_int, nargs='+', default=[2])
    parser.add_argument('--time-limit', type=positive_float, default=300, help='Seconds for warm/cold capsule optimization')
    parser.add_argument('--discrete-time-limit', type=positive_float, default=60)
    parser.add_argument('--probe-time-limit', type=positive_float, default=30)
    parser.add_argument('--horizon-minutes', type=positive_float, default=800)
    parser.add_argument('--threads', type=positive_int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--run-cold', action='store_true', help='Also solve capsules without a supplied start')
    parser.add_argument('--output-dir', type=Path, help='Empty directory; defaults to a new diagnostic folder')
    args = parser.parse_args()
    if not 0 <= args.seed <= 2_000_000_000:
        parser.error('--seed must be between 0 and 2000000000')
    import pandas as pd
    available = len(pd.read_csv(BASE.parent / '2.1.1_Input_Data/entry_exit_points.csv'))
    if max(args.flights) > available:
        parser.error(f'Input contains only {available} flights')
    output = (args.output_dir.expanduser().resolve() if args.output_dir else
              BASE.parents[1] / '2.3_Outputs_and_Results/square_experiments/si/warm_starts' / f'run_{uuid.uuid4().hex[:8]}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('--output-dir must be empty')
    output.mkdir(parents=True, exist_ok=True)
    settings = {**vars(args), 'output_dir': str(output), 'weather': False,
                'python': sys.executable, 'commands': [], **SI_SETTINGS}
    cases = []
    failed = False
    print(f'Results: {output}', flush=True)

    def run_stage(count, stage, mode, budget, extra=()):
        folder = output / f'{stage}_n{count}'
        folder.mkdir()
        command = [sys.executable, '-u', str(MODEL_SCRIPT),
                   '--shape', 'square', '--no-weather', '--flights', str(count),
                   '--separation-mode', mode, '--time-limit', str(budget),
                   '--horizon-minutes', str(args.horizon_minutes), '--threads', str(args.threads),
                   '--seed', str(args.seed), '--output-dir', str(folder), *extra]
        settings['commands'].append(command)
        (output / 'settings.json').write_text(json.dumps(settings, indent=2))
        print(f'Running {stage}, n={count}, limit={budget:g}s\n  Log: {folder / "console.log"}', flush=True)
        with (folder / 'console.log').open('w') as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        case = dict(flights=count, stage=stage)
        if process.returncode or not (folder / 'summary.json').exists():
            case['error'] = f'Process failed (exit {process.returncode}); see {folder.name}/console.log'
        else:
            case['summary'] = json.loads((folder / 'summary.json').read_text())
        if '--warm-start' in extra:
            case['start_evidence'] = start_evidence(folder / 'console.log')
        cases.append(case)
        write_report(output, cases)
        summary = case.get('summary', {})
        print(f'Finished {stage}: status={summary.get("status")}, '
              f'solutions={summary.get("solutions")}, objective={summary.get("objective")}', flush=True)
        return case

    for count in dict.fromkeys(args.flights):
        start_path = output / f'validated_start_n{count}.json'
        source = run_stage(count, 'discrete', 'discrete-validation', args.discrete_time_limit,
                           ['--export-warm-start', str(start_path)])
        if source.get('error') or not start_path.exists():
            failed = True
            cases.append(dict(flights=count, stage='capsule_stages',
                              error='Skipped: no validated discrete start was exported'))
            write_report(output, cases)
            continue
        probe = run_stage(count, 'fixed_probe', 'capsule', args.probe_time_limit,
                          ['--warm-start', str(start_path), '--fix-trajectory'])
        warm = run_stage(count, 'warm_capsule', 'capsule', args.time_limit,
                         ['--warm-start', str(start_path)])
        failed |= bool(probe.get('error') or warm.get('error'))
        if args.run_cold:
            cold = run_stage(count, 'cold_capsule', 'capsule', args.time_limit)
            failed |= bool(cold.get('error'))
    print(f'Report: {output / "report.md"}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
