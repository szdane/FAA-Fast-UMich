# SI capsule geometry and warm-start audit

## Main finding

The 600-second timeout is best explained by difficulty finding a good incumbent in this run. It is not evidence of capsule-model infeasibility. The cold model already had a feasible solution at objective 615.947910, with a best bound of 315.397014 (48.7949% gap). The warm start provided objective 315.397014, matching the bound, and Gurobi proved optimality in about one second.

Cold and warm runs optimize the same mathematical model. A fresh model exported before and after assigning the start produced byte-identical LP files (SHA-256 recorded in `structural_comparison.json`). Gurobi model fingerprints in the historical logs differ, so fingerprints alone were not used to establish equivalence. The ordinary warm-start path changes Start attributes; fixed-position constraints are used only in the separate fixed probe.

## Controlled start tests

Two flights, 800 minutes, square end caps, seed 0, four threads. Each new test used an 8-second solver budget and an independent model build. These are short diagnostic runs on one dataset and one seed, not a general performance benchmark.

| Supplied start | Status | Runtime (s) | Objective | Gap | Interval validation |
| --- | --- | ---: | ---: | ---: | --- |
| cold | Time limit | 8.009 | 615.947910 | 48.795% | Failed |
| positions_only | Optimal | 1.066 | 315.397014 | 0.000% | Passed |
| arrival_flags_only | Optimal | 1.165 | 315.397014 | 0.000% | Passed |
| star_choices_only | Time limit | 8.006 | Unavailable | Unavailable | Unavailable |
| arrival_and_star | Optimal | 1.244 | 315.397014 | 0.000% | Passed |
| full | Optimal | 1.092 | 315.397014 | 0.000% | Passed |
| monotone_cold | Time limit | 8.008 | 615.947910 | 48.795% | Failed |

Arrival flags alone are sufficient to reproduce the fast solve in this test; supplying the nonlinear geometry is unnecessary. Position starts alone also work. Starting only the STAR choices did not find an incumbent within the short budget. Adding monotone arrival flags, without a start, did not resolve the difficulty within eight seconds. These observations point to incumbent construction and coupled routing/arrival decisions as major contributors. They do not prove a universal cause or a guaranteed fix.

The current two-flight model has 9968 variables, 5162 binaries, and 1920 quadratic constraints. Even stationary segments retain unconstrained choices of unit direction subject to a unit-norm equality, and the model defines geometry and projections even when the horizontal branch is unused. These are mathematically feasible but can add symmetry and nonlinear search work. The 800-minute horizon creates 160 motion segments per flight, despite warm-solution arrivals at steps 4 and 5.

## Confirmed square-geometry mismatch

`capsule_geometry_si.add_capsule(..., shape="square")` uses square endpoint checks, but the intermediate strip is offset by the Euclidean distance `delta`. It is therefore a hybrid capsule, not the square swept along the segment. This is a correctness limitation when the intended geometry is a swept axis-aligned square; it is separate from the observed timeout.

A solver-confirmed counterexample (`geometry_probe.json`):

- Segment: (0, 0) to (1000, 1000) metres.
- Test point: (380, 620) metres; required square half-width: 152.4 m.
- At segment midpoint (500, 500), offsets are (-120, +120): the point lies strictly inside the swept square.
- Its perpendicular Euclidean distance to the segment is 169.706 m, so the current strip branch accepts it.
- The full-interval square checker reports normalized clearance 0.787402, below 1.

The existing five SI geometry test methods passed. Their moving-strip probes primarily check Euclidean clearance and do not test this square-sweep distinction. The counterexample establishes the distinction without relying on near-boundary tolerances.

## Why the cold trajectory failed interval validation

The failure is not a floating-point artifact. Both cold trajectories end at the same STAR (VCTRZ), at the same altitude, at step 160. Their arrival flags change from 0 to 1 at that step. The model relaxes separation using the flags at the interval endpoint, while the validator checks the incoming interval because both flights were still active at its start.

At step 159 their horizontal positions are essentially identical and vertical clearance is 224.472619 m. At step 160 clearance is zero. Linear interpolation therefore loses the configured 30.48 m vertical clearance during approximately the last **40.735 seconds** before arrival. This affects the incoming interval, not just a convention about accepting the exact terminal point.

This follows from the existing endpoint arrival exemption and waypoint-only vertical separation. The two directional point-versus-segment capsule tests are also alternatives; neither the existing formulation nor the square-endcap setting establishes synchronized continuous-time separation for two moving aircraft.

## Scope of this audit

The production geometry and model were left as inspected so the evidence describes the formulation behind the historical reports. Findings separate (1) incumbent-search performance, (2) swept-square geometry semantics, and (3) arrival-interval separation. A performance improvement should be benchmarked separately from changes to the feasible region.

Files: `start_ablation.json`, seven solver logs, `geometry_probe.json`, `structural_comparison.json`, `source.json`, and `reproduce.py`. To repeat the short start and geometry probes from the repository root:

```sh
3_MILP_Serra/.venv/bin/python \
  3_MILP_Serra/2.3_Outputs_and_Results/square_experiments/si/geometry_audits/run_3dc42c6c/reproduce.py
```
