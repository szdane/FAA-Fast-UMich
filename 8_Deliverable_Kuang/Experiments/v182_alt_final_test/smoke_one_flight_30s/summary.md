# v18.2 final-altitude penalty test

`OPTIMAL` means the 1% MIP gap target was reached. `TIME_LIMIT` with solutions means feasible
routes were found but the gap target was not reached in time. Objectives with different
weights are not directly comparable; use `objective_without_altitude_penalty`.

| w_alt_final | Case | Status | Reached 1% | Solve (s) | Gap (%) | Objective | Without altitude penalty | Fuel (kg) | Hold (s) | Mean final alt (ft) | STAR and final altitude (ft) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | holding_off | TIME_LIMIT | no | 30.0 | 4.056 | 36120.1 | 36120.1 | 505.3 | 0 | 11000 | DAL1120 RKCTY 11000 |
| 0 | holding_on | TIME_LIMIT | no | 30.0 | 3.762 | 36011.8 | 36011.8 | 501.7 | 0 | 11000 | DAL1120 RKCTY 11000 |
| 1 | holding_off | TIME_LIMIT | no | 30.0 | 4.569 | 39868.8 | 36516.0 | 511.9 | 0 | 11000 | DAL1120 RKCTY 11000 |
| 1 | holding_on | TIME_LIMIT | no | 30.0 | 3.370 | 39391.5 | 36038.7 | 502.2 | 0 | 11000 | DAL1120 RKCTY 11000 |
