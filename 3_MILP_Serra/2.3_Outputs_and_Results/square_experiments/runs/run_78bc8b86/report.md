# Square separation experiment

Weather excluded. See `settings.json` for settings and exact commands.

| Flights | Seed | Method | Outcome | Solve + validation (s) | Objective | Gap (%) | Validation | Cuts |
| ---: | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |
| 1 | 0 | capsule | Optimal | 0.721 | 6.808557 | 0.000 | Passed | 0 |
| 1 | 0 | discrete-validation | Optimal | 0.058 | 6.808557 | 0.000 | Passed | 0 |
| 2 | 0 | capsule | No incumbent (status 9) | 60.006 | — | — | Unavailable | 0 |
| 2 | 0 | discrete-validation | Optimal | 0.171 | 12.975459 | 0.000 | Passed | 0 |
| 3 | 0 | capsule | No incumbent (status 9) | 60.011 | — | — | Unavailable | 0 |
| 3 | 0 | discrete-validation | Optimal | 0.242 | 20.782621 | 0.000 | Passed | 0 |
| 4 | 0 | capsule | No incumbent (status 9) | 60.040 | — | — | Unavailable | 0 |
| 4 | 0 | discrete-validation | Optimal | 0.380 | 28.263562 | 0.000 | Passed | 0 |
| 5 | 0 | capsule | No incumbent (status 9) | 70.212 | — | — | Unavailable | 0 |
| 5 | 0 | discrete-validation | Optimal | 0.603 | 35.768402 | 0.000 | Passed | 0 |

## Interpretation

- The capsule method uses the current scalar-slope formulation with square end caps; it is a nonconvex model, and does not guarantee synchronized continuous-time separation.
- The discrete method uses waypoint MILP constraints, validates every active affine interval using active-face/corner events, adds witness-time constraints for conflicts, and re-solves within the remaining budget (up to 100 rounds). Validation is numerical, without PVS certificates.
- A time limit with no incumbent does not establish infeasibility. Gurobi may exceed its requested limit while terminating.
- Flight selection takes the first requested rows of the input CSV, then sorts them by entry time. Staggered arrivals can produce few overlapping active intervals; zero cuts means the refinement loop was unnecessary for that case.
- The original horizontal threshold is applied to degree coordinates despite being defined in nautical miles. These results retain that units mismatch for comparison.
- Each case folder includes console/solver logs and a JSON summary. A trajectory CSV is written when an incumbent is available; inspect validation before treating it as a passing result.
