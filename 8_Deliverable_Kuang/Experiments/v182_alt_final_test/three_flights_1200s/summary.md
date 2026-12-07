# v18.2 final-altitude penalty test

`OPTIMAL` means the 1% MIP gap target was reached. `TIME_LIMIT` with solutions means feasible
routes were found but the gap target was not reached in time. Objectives with different
weights are not directly comparable; use `objective_without_altitude_penalty`.

| w_alt_final | Case | Status | Reached 1% | Solve (s) | Gap (%) | Objective | Without altitude penalty | Fuel (kg) | Hold (s) | Mean final alt (ft) | STAR and final altitude (ft) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | holding_off | TIME_LIMIT | no | 1200.2 | 1.582 | 92964.9 | 92964.9 | 1033.7 | 0 | 10499 | DAL1120 RKCTY 11000; EDV5018 FERRL 8497; DAL1655 CRAKN 12000 |
| 0 | holding_on | TIME_LIMIT | no | 1200.3 | 1.724 | 92964.9 | 92964.9 | 1033.3 | 0 | 10499 | DAL1120 RKCTY 11000; EDV5018 FERRL 8497; DAL1655 CRAKN 12000 |
| 1 | holding_off | TIME_LIMIT | no | 1200.2 | 1.343 | 102591.1 | 92990.8 | 1036.1 | 0 | 10499 | DAL1120 RKCTY 11000; EDV5018 FERRL 8497; DAL1655 CRAKN 12000 |
| 1 | holding_on | TIME_LIMIT | no | 1200.2 | 1.600 | 102565.5 | 92965.2 | 1033.9 | 0 | 10499 | DAL1120 RKCTY 11000; EDV5018 FERRL 8497; DAL1655 CRAKN 12000 |
