# Square separation experiments

Discrete separation with full-interval validation solved all five model sizes to optimality. The current slope-capsule formulation found no incumbent within 60 seconds for two through five flights. These runs do not establish capsule-model infeasibility or its optimal objective.

## Settings

- Weather excluded in both methods, as requested.
- First 1–5 rows of `entry_exit_points.csv`, then sorted by entry time, matching the original selection convention.
- Original 800-minute horizon, 300-second intervals, 161 waypoints. Original dynamics, STAR choices, objective, and arrival removal policy retained.
- Equal requested 60-second cumulative solve/validation budget per method and flight count; seed 0, four threads; Gurobi 13.0.3 on Apple M3 Max.
- Entry flags fixed to zero through entry in both methods, preventing unconstrained flags from bypassing entry separation.
- Original numerical units and thresholds retained: x/y in latitude/longitude degrees, altitude in feet; horizontal threshold `500/6076.12 = 0.082289...` is applied to degree differences, vertical threshold 100 ft. The horizontal threshold has inconsistent physical units. Interpret these as computational experiments, not operational safety evidence.

## Results

Times include optimization and numerical validation, and exclude construction. Gurobi can exceed its requested time limit during termination; the five-flight capsule run took 65.05 seconds. A single flight is a sanity check with no separation pairs.

| Flights | Capsule time (s) | Capsule outcome | Discrete + validation time (s) | Discrete objective | Gap | Conflicts / cuts | Checked pair intervals* |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.733 | Optimal | 0.058 | 6.808557 | 0.00% | 0 / 0 | 0 |
| 2 | 60.013 | Time limit; no incumbent | 0.170 | 12.975459 | 0.00% | 0 / 0 | 5 |
| 3 | 60.010 | Time limit; no incumbent | 0.243 | 20.782621 | 0.00% | 0 / 0 | 4 |
| 4 | 60.035 | Time limit; no incumbent | 0.387 | 28.263562 | 0.00% | 0 / 0 | 4 |
| 5 | 65.055 | Time limit; no incumbent | 0.614 | 35.768402 | 0.00% | 0 / 0 | 8 |

*Includes the entry-time point check for each pair, as well as subsequent active intervals. Pairs are excluded before entry and after arrival under the inherited removal convention.

All discrete trajectories passed numerical validation. No refinement cuts were needed on these recorded-flight cases. The selected flights have staggered entry times, and few intervals contain two active aircraft; the large remaining clearances also make these light separation workloads. This measures the cost of the current formulations on these inputs; it does not characterize refinement performance under dense traffic. Only one random seed was tested.

## Methods and interpretation

**Capsule:** the existing scalar-slope segment geometry and point-versus-segment disjunctions, with square end caps, unchanged. The strip sides remain Euclidean offsets. This formulation is a nonconvex mixed-integer nonlinear model, despite the MILP filename. Its two directional capsule branches are alternatives, and vertical separation is checked at waypoints. It does not guarantee synchronized continuous-time separation of both moving aircraft.

**Discrete + validation:** a linear six-way disjunction at each active waypoint: ±x, ±y, or ±z clearance. Unused segment/slope/speed geometry is omitted, yielding a MILP with no quadratic constraints. For each active interval, linearly interpolate the two trajectories in relative coordinates. The six signed, normalized box-face distances are affine functions of time. Their maximum is the normalized clearance. Its minimum occurs at an endpoint or an intersection of two face functions; enumerating these active-face/corner events checks the full interval without time sampling. Arrival intervals are checked through their endpoints.

If the minimum normalized clearance is below `1 - 1e-5`, add another six-way linear separation constraint at that witness time, retain the incumbent as a warm start, and re-solve within the remaining budget (at most 100 rounds). Refinement constraints use a relative clearance buffer of `1e-4`. A timeout or failed validation is reported explicitly. The loop is not guaranteed to converge within a finite budget.

This validator is a numerical specialization for an axis-aligned square with vertical clearance. It does not invoke the symbolic `ACM-core` proof builder or produce PVS certificates. The two methods have different feasible regions; this comparison is not a proof that they are equivalent.

Gurobi reported maximum model constraint violations around 2e-6 in the multi-flight discrete solutions, with maximum bound violation up to 1e-6. The independent separation checks passed at the stated normalized tolerance. Solver-reported optimality pertains to each generated optimization model.

## Validation performed

- Six new tests passed: between-waypoint crossing; corner/vertical face changes; stationary and mixed-scale cases; entry/arrival handling; 100 randomized envelope checks against dense sampling; and an optimization/refinement integration test.
- The forced-crossing integration test began with safe endpoints and an unsafe interior, then needed 13 witness cuts before the full interval passed. This exercises the refinement loop that the recorded-flight cases did not need.
- Existing capsule regression passed all 820 vector and 820 slope probes.
- All 14 existing offline weather/MILP regression tests passed.
- Python compilation and `git diff --check` passed.

## Reproduce

From the repository root:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.1_MILP/2.1.2_MILP/run_square_experiments.py \
  --time-limit 60 --horizon-minutes 800 --threads 4 --seeds 0
```

Each experiment directory contains `console.log`, `gurobi.log`, and `summary.json`; a `solution.csv` is present when an incumbent was available. `comparison.csv` aggregates the results. The summaries preserve selected flight IDs, entry indices, model sizes, status, gap, numerical quality, and validation details.
