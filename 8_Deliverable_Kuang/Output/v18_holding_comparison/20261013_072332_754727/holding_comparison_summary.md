# Holding OFF vs Holding ON

Source data: `aircraft_comparison.csv`

Time is shown to the nearest second and fuel to 0.1 kg. Deltas are calculated as ON minus OFF before rounding.

```text
=======================================================================================================
  SUMMARY — Holding OFF vs Holding ON
=======================================================================================================
  Flight                                   Off time    On time    Δtime   Off fuel    On fuel     Δfuel
                                                (s)        (s)      (s)       (kg)       (kg)      (kg)
  -----------------------------------------------------------------------------------------------------
  DAL1120_KMSNtoKDTW                           2000       2000        0      512.7      494.7     -18.1
  -----------------------------------------------------------------------------------------------------
  TOTAL                                        2000       2000        0      512.7      494.7     -18.1
  AVERAGE                                      2000       2000        0      512.7      494.7     -18.1
=======================================================================================================
```

Holding-on totals include holding time and holding fuel.
Solver status for this run: both cases reached their time limit; these are best-found solutions, not proven optima.
