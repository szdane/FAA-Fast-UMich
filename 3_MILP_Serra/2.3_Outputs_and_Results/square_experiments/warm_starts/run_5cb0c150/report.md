# Capsule warm-start diagnostic

The discrete trajectory is validated before being transferred. Weather is excluded.

| Flights | Stage | Outcome | Time (s) | Objective | Start loaded | Interval validation |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 2 | discrete | Optimal | 0.170 | 12.975459 | — | Passed |
| 2 | fixed_probe | Feasible | 0.059 | 0.000000 | Yes | Passed |
| 2 | warm_capsule | Optimal | 0.667 | 12.975459 | Yes | Passed |
| 2 | cold_capsule | No incumbent (status 9) | 300.007 | — | — | Unavailable |

## How to read this diagnostic

- `discrete` must have an incumbent that passes full-interval numerical validation before the capsule stages run.
- `fixed_probe` holds every position at the exported discrete value (within solver tolerances). Arrival flags and STAR choices remain free. Its objective is zero, so compare its feasibility rather than its objective with other stages.
- A feasible fixed probe shows the capsule model can represent these positions. Proven infeasibility shows that these fixed positions cannot satisfy the capsule model under its current tolerances. A time limit without an incumbent leaves compatibility unresolved.
- `warm_capsule` uses a partial MIP start for positions, arrival flags, and STAR choices, with the original objective and free trajectories. Gurobi must complete the nonlinear geometry and branch variables. A start failure may reflect incomplete search, bookkeeping assignments, numerical problems, or formulation differences.
- A loaded start confirms Gurobi accepted a completed user start. A later incumbent alone does not establish start acceptance; inspect the extracted solver messages below. The optimizer may move positions after the start.
- `cold_capsule`, when requested, uses the same capsule settings without a supplied start.
- The current horizontal-units mismatch and capsule formulation are retained. Capsule feasibility and synchronized continuous-time validation are separate results. This numerical active-face/corner validator does not create PVS certificates.
- A timeout is not an infeasibility proof. Requested time budgets may be exceeded during solver termination.

## MIP-start messages

### fixed_probe, 2 flights

Gurobi loaded a completed user MIP start.

```text
User MIP start produced solution with objective 0 (0.04s)
User MIP start produced solution with objective 0 (0.05s)
User MIP start produced solution with objective 0 (0.05s)
Loaded user MIP start with objective 0
```

### warm_capsule, 2 flights

Gurobi loaded a completed user MIP start.

```text
User MIP start produced solution with objective 12.9755 (0.04s)
User MIP start produced solution with objective 12.9755 (0.05s)
User MIP start produced solution with objective 12.9755 (0.05s)
Loaded user MIP start with objective 12.9755
```

Settings and exact commands: `settings.json`. Full results: `diagnostic.json`.
