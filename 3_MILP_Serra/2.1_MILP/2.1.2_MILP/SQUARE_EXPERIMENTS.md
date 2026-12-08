# Run the SI square separation comparison

From the repository root, use the project environment with Gurobi installed and a valid license:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_square_experiments.py
```

Both runners now call `milp_multiple_Debug_SI.py`. Positions and altitude are in metres, time is in seconds, and the separation thresholds are **152.4 m horizontal** and **30.48 m vertical**.

By default, this runs both methods for 1, 2, 3, 4, and 5 flights, without weather. Each case has a requested 60-second cumulative solve/validation budget, an 800-minute horizon, four solver threads, and seed 0. The capsule formulation retains the SI bounded-unit-direction constraints with square end caps. The discrete formulation validates full affine intervals using active-face/corner events, adds constraints at detected conflict times, and re-solves.

For selected flight counts, longer solves, and multiple seeds:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_square_experiments.py \
  --flights 2 3 4 5 --time-limit 300 --seeds 0 1 2 --threads 4
```

For a quick check of both methods:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_square_experiments.py \
  --flights 1 --time-limit 5
```

Other options:

- `--horizon-minutes 800`: minimum horizon; the model extends it to cover the selected recorded exits.
- `--modes discrete-validation`: run just this method; `capsule` selects the current formulation.
- `--output-dir /path/to/new_folder`: choose an empty output directory.
- `--help`: show all options.

The script prints the results location and the current case's log path. By default, each invocation creates a new folder under `3_MILP_Serra/2.3_Outputs_and_Results/square_experiments/si/runs/`, preserving earlier experiments. It refreshes `comparison.csv` and `report.md` after every case. `settings.json` records settings and exact subprocess commands. Individual case folders contain solver logs, `summary.json`, and `solution.csv` when a solution is available. A process failure is logged, remaining cases continue, and the runner eventually exits with a nonzero code; a solver time limit is recorded as an experiment outcome.

Check the validation column as well as solver status and gap. An exported incumbent may fail continuous validation. Validation is numerical and does not generate an ACM-core/PVS proof certificate. The SI model corrects the degree/nautical-mile mismatch. Its objective combines three-axis L1 distance divided by 1852 with the per-step time penalty, so old degree-based objectives and solve times are not directly comparable. Its capsule constraints do not guarantee synchronized separation between two moving aircraft. CSVs include metre coordinates plus converted latitude/longitude and altitude-in-feet columns for convenience. The report records these limitations. Flight counts select CSV prefixes before sorting by entry time, so staggered flights can require few separation checks.

## Paired warm-start ablation

Run square-end-cap SI capsule separation with and without automatic warm
starts for 2, 3, 5, and 10 flights:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_warm_start_ablation.py \
  --flights 2 3 5 10 --time-limit 300 --warm-start-time-limit 60 \
  --horizon-minutes 800 --threads 4 --seed 0
```

The eight runs are serial, with identical capsule budgets in each pair and
weather disabled. Warm arms generate fresh starts; their preliminary budget
is additional to the main solve budget. The runner reports both main-solve
and full process times, actual Gurobi start acceptance, bounds/gaps and
interval validation. Runs alternate pair order across flight counts, and cold
arms are attempted even when warm preparation fails. One seed and repetition
per arm provide a case study, not a statistical performance estimate.

Each invocation creates a new folder under
`square_experiments/si/warm_start_ablation/` with a refreshed `report.md`,
`comparison.csv`, `results.json`, source/input snapshots and hashes, exact
commands, per-arm logs, summaries and available trajectory CSVs. The horizon
extends through recorded exits independently for each flight count, with the
same extended horizon in both arms. Input selection remains the first N CSV
rows sorted by entry time; the 10-flight prefix spans more than 800 minutes.

After the run, `audit_warm_start_ablation.py <result_folder>` records Gurobi
runtime separately from Python elapsed time. Add `--repeat-anomalies` to repeat
attempts with substantial clock disagreement under identical settings, retaining
all original attempts. `plot_warm_start_ablation.py <result_folder>` writes PNG
and PDF comparisons of capsule time, total time and incumbent objective, marking
interval-validation failures.

## Diagnose SI capsule feasibility with a discrete warm start

For a single capsule run, the SI CLI can generate and cache its start itself:

```bash
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/milp_multiple_Debug_SI.py \
  --shape square --no-weather --warm-start \
  --warm-start-time-limit 60 --time-limit 300
```

No path is needed. A matching cached start is reused; otherwise an identical
discrete model is solved and validated before capsule optimization. An explicit
`--warm-start path/to/start.json` is also created if missing. The preliminary
budget is additional to the capsule budget. Omit `--no-weather` to include CWAM
in both models. If generation fails, the CLI records and reports a solve without
a start; `--fix-trajectory` requires successful generation. Use the diagnostic
runner below when you also want the separate fixed-position probe and reports.

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_capsule_warm_start.py \
  --flights 2 --time-limit 300
```

This separate script runs three stages for each requested flight count:

1. Solve the discrete model and export its shared variables only if its trajectory passes interval validation (default budget: 60 seconds).
2. Hold the exported positions fixed and solve the capsule model as a feasibility problem (default budget: 30 seconds). Arrival flags and STAR choices remain free; the objective is zero.
3. Supply positions, arrival flags, and STAR choices as a partial MIP start to the capsule optimizer, with positions free to move and the original objective (default budget: 300 seconds).

The script extracts Gurobi's MIP-start messages and reports whether the solver confirmed loading a completed start. Nonlinear geometry and branch variables are left for Gurobi to complete. Failure to complete a partial start does not prove that the trajectory is incompatible. The fixed-position probe helps investigate compatibility: a feasible result establishes representability, a proven infeasible result rules out these fixed positions under solver tolerances, and a timeout leaves the question unresolved.

Use `--discrete-time-limit 60`, `--probe-time-limit 30`, `--flights 2 3 4 5`, `--threads 4`, or `--seed 0` to change these settings. Add `--run-cold` to also run the capsule optimizer without a supplied start for a direct comparison at the same solve budget. Results go to a new folder under `square_experiments/si/warm_starts/`, including `report.md`, `diagnostic.json`, `settings.json`, exported starts, and logs/trajectories for each stage. An explicit `--output-dir` must be empty.


Old degree-based experiment folders are preserved. SI warm-start files include units, formulation, flight IDs, entry positions, projection origin, separation thresholds and time-grid metadata; the loader rejects mismatched or degree-based starts rather than applying them to the SI model.

OpenAP is required for the geographic projection. If your environment needs it, install the experiment dependencies with:

```sh
3_MILP_Serra/.venv/bin/python -m pip install -r 3_MILP_Serra/requirements_experiments.txt
```
