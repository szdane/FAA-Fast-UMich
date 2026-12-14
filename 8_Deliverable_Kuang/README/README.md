# FAA-Fast-UMich

## v16.2 output folders

[main_v16.2.py](../main_v16.2.py) saves each successful run in a new timestamped
subfolder of [Output](../Output), for example
`Output/v16.2_20261212_143000_123456`. Existing results are not deleted.
The trajectory CSVs, plots, and simulation summary use this run folder.
`V162_OUTPUT_DIR` still overrides the destination; the chosen folder must not
already exist. Results are saved only when the MILP returns `OPTIMAL`.

## v16.3 and OpenAP versions

[main_v16.3.py](../main_v16.3.py) is v16.2 made to run on OpenAP 2.5 and later
as well as on OpenAP 2.2-2.4. It calls `patch_openap()` from
[Functions/openap_compat.py](../Functions/openap_compat.py) before the other
project imports. OpenAP 2.5.0 renamed `openap.extra.aero` to `openap.aero`,
moved the CasADi `distance`, `bearing` and `latlon` helpers from `oc.aero` to
`oc.geo`, and stopped accepting plain lists in `distance` and `bearing`. The
patch restores the old names and list handling and does nothing on OpenAP 2.4
and earlier. v16.2 and the shared `Functions` modules are unchanged, so v16.2
still needs OpenAP 2.4 or earlier.

Runs go to `Output/v16.3_<timestamp>`; `V163_OUTPUT_DIR` overrides the
destination. The simulation summary records the OpenAP version and the patches
applied.

Tested on 2026-12-14 with stock OpenAP 2.2, 2.4, 2.5.0, 2.6.0, 2.6.1 and 2.6.2.
With OpenAP 2.2, v16.3 reproduces v16.2 exactly. Results depend on the OpenAP
version: 2.4 changed the fuel model, which moved fleet historic fuel by -0.4%
and optimized fuel by +1.0% in the six-flight case, and 2.5.0-2.6.2 match 2.4
to within 0.02% in fuel.

To run the MILP:
    python -m pip install -r requirements.txt
    cd 2_MILP_Serra/2.1_MILP/2.1.2_MILP
    python milp_multiple_Debug.py

Note that the resulting waypoints will ve saved under "2_MILP_Serra/2.3_Outputs_and_Results"

* All the codes you need to run FAA FAST project MILP Optimizer:
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/milp_multiple_Debug.py (MILP)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/main_ver4_gurobi_debug.py (Fuel Estimation)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/entry_exit_points.csv (Pre-TRACON Entry)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/plot_multiple.py (Plot trajectory waypoints)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/post-process.py (Active Corner Methods preprocessing)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/post-process.py (Active corner methods post processing)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/stress_test.py (main loop for stress test)
    * https://github.com/szdane/FAA-Fast-UMich/blob/main/FAST%20MILP/milp_stress.py (main solver for stress test)

