# SI capsule warm-start ablation

Status: complete; 8/8 runs recorded.

Capsule separation with square end caps; 152.4 m horizontal and 30.48 m vertical clearance. Weather excluded. Seed 0; 4 threads; 300 s timesteps; 800 minute minimum horizon. Each arm has a 300 s capsule solve/validation budget; warm arms add up to 60 s for a fresh discrete start.

| Flights | Arm | Outcome | Capsule solve (s) | Start preparation (s) | Total process (s) | Objective | Gap (%) | Start accepted | Interval validation |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2 | cold | Incumbent (status 9) | 300.014 | 0.000 | 301.030 | 615.947910 | 48.795 | — | Failed |
| 2 | warm | Optimal | 1.076 | 0.179 | 2.186 | 315.397014 | 0.000 | Yes | Passed |
| 3 | cold | Incumbent (status 9) | 300.013 | 0.000 | 301.180 | 896.534513 | 47.077 | — | Failed |
| 3 | warm | Optimal | 3.108 | 0.282 | 4.403 | 474.470347 | 0.000 | Unconfirmed | Passed |
| 5 | cold | No incumbent (status 9) | 300.023 | 0.000 | 301.776 | — | — | — | Unavailable |
| 5 | warm | Optimal | 2.185 | 0.677 | 4.275 | 763.378960 | 0.005 | Yes | Passed |
| 10 | cold | No incumbent (status 9) | 300.025 | 0.000 | 301.444 | — | — | — | Unavailable |
| 10 | warm | Optimal | 7.041 | 0.617 | 9.078 | 1484.417998 | 0.000 | Yes | Passed |

## Findings

All four warm treatments returned trajectories that passed numerical interval validation and reached the configured solver optimality tolerance. No cold treatment returned a validated trajectory within its 300-second solve budget: the 2- and 3-flight incumbents failed interval validation, and the 5- and 10-flight cases found no incumbent. The 5-flight warm gap is 0.0051%, within the configured tolerance; it is not an exactly zero gap. For 3 flights, a start was supplied, but Gurobi did not attribute a new incumbent to it. These are one-seed case results on staggered inputs, not averaged performance estimates.

[Comparison figure](ablation.png) · [PDF figure](ablation.pdf) · [CSV](comparison.csv)

## Pairwise observations

- **2 flights:** cold incumbent (status 9), warm optimal. Incumbent objectives: 615.947910 vs 315.397014 (lower is better). At least one incumbent failed interval validation; compare solver feasibility and trajectory validity separately.
- **3 flights:** cold incumbent (status 9), warm optimal. Incumbent objectives: 896.534513 vs 474.470347 (lower is better). At least one incumbent failed interval validation; compare solver feasibility and trajectory validity separately.
- **5 flights:** cold no incumbent (status 9), warm optimal.
- **10 flights:** cold no incumbent (status 9), warm optimal.

## Method and interpretation

- This ablates only warm-start initialization of the same SI capsule formulation with square end caps. The discrete model is the start generator, not a second main-solve treatment.
- Each flight count selects the first N CSV rows and then sorts them by entry time. See `settings.json` for IDs and relative entry times. These inputs are staggered, not a simultaneous dense-traffic stress test.
- The horizon is extended through recorded exits. The 10-flight case may therefore have more steps than smaller cases; both arms of each pair use the same horizon.
- Runs are serial to avoid competing solver processes. Pair order alternates cold/warm then warm/cold across flight counts. One seed and one repetition per arm describe these cases only.
- Main solve budgets are matched. Warm generation is an additional cost. Start-preparation time includes generation/build/validation/transfer; total-process time includes Python startup, all construction and solves, validation and output.
- Every warm arm starts with an empty output directory, so its start is freshly generated. A generated/applied partial start is distinct from Gurobi confirming acceptance; see `start_evidence.json` and solver logs.
- Warm preparation failure is recorded even if the SI CLI continues without a start. Cold runs are independent and always attempted.
- A time limit without an incumbent is not an infeasibility proof. A time-limited incumbent gap is not a proof of optimality, and solve-time ratios are only reported when both arms prove optimality.
- Capsule constraints do not guarantee synchronized continuous-time aircraft separation. The numerical square interval validator independently checks active affine intervals, including terminal arrival intervals. A failed validation is retained and labeled.
- Objectives are the same across both arms: three-axis L1 travel in nautical miles plus the per-step time penalty. Lower is better. An incumbent failing validation is not a passing trajectory.
- `comparison.csv` and `results.json` contain bounds, gaps, solver quality, start-generation metrics and validation. Per-run folders contain exact commands, logs, summaries and any incumbent trajectories.

Reproduce with the command in `settings.json`. Source snapshots and SHA-256 hashes are retained in `sources/`.

## Timing audit and retained attempts

Python solve/process durations use `perf_counter`. Gurobi Runtime is recorded separately in the CSV. Some attempts had substantial clock disagreement; host sleep or a clock change is a possible explanation, not an established cause. Original attempts are preserved in their folders and in `attempts.json`. Identical-setting fresh repeats replace flagged attempts in the primary table when requested. A repeated clock anomaly leaves wall-time interpretation unresolved.

| Flights | Arm | Attempt | Gurobi runtime (s) | Python solve duration (s) | Clock anomaly | Primary |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 2 | cold | n2_cold | 669.774 | 157.965 | True | False |
| 2 | cold | timing_repeats/n2_cold | 300.011 | 300.014 | False | True |
| 2 | warm | n2_warm | 1.074 | 1.076 | False | True |
| 3 | warm | n3_warm | 32.063 | 4.784 | True | False |
| 3 | warm | timing_repeats/n3_warm | 3.105 | 3.108 | False | True |
| 3 | cold | n3_cold | 300.004 | 300.013 | False | True |
| 5 | cold | n5_cold | 300.020 | 300.023 | False | True |
| 5 | warm | n5_warm | 2.177 | 2.185 | False | True |
| 10 | warm | n10_warm | 7.030 | 7.041 | False | True |
| 10 | cold | n10_cold | 427.490 | 163.950 | True | False |
| 10 | cold | timing_repeats/n10_cold | 300.020 | 300.025 | False | True |

## Verification

All four pairs have matching main-model settings and model sizes, and every warm arm generated a fresh validated start. Exported trajectory CSVs reproduce all recorded validation outcomes; no-incumbent runs have no solution CSV. See `design_verification.json` and `export_verification.json`. Input and model source hashes remained unchanged throughout the experiment.
