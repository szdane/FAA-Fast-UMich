# Reproducing the two selected holding comparisons

## Original results versus fresh optimization

Two historical comparisons were requested:

| Historical run | Script | Aircraft / weather regions | Limit per OFF/ON solve | Holding cost factor | Original fuel OFF / ON |
|---|---|---|---|---|---|
| [20261013_072332_754727](20261013_072332_754727/) | [main_v18.py](../../main_v18.py) | 1 / 1 | 60 s | 0.75 | 512.71 / 494.66 kg |
| [v18.1_staggered_three_three_1200s](v18.1_staggered_three_three_1200s/) | [main_v18.1.py](../../main_v18.1.py) | 3 / 3 | 1200 s | 0.5 | 1034.84 / 1022.46 kg |

Both original ON solutions selected a 400-second entry hold for DAL1120.
These were feasible, time-limited solutions, not proven exact optima.

The original folders were absent from the checkout. Their available summaries,
logs, PNGs and GIFs were recovered from local Git history. **The original
trajectory CSVs were not recoverable from that history:** the repository's
`*.csv` ignore rule excluded them. Consequently:

- Original GIFs are recovered artifacts, not regenerated from unavailable
  original trajectories.
- Each original `comparison.csv` is reconstructed exactly from the `cases`
  array in its recovered `comparison.json`; it is not a new solve.
- Fresh optimization runs are stored in different folders, with complete
  trajectory CSVs and newly rendered PNG/GIF comparisons.
- A fresh run can select different routes, holding decisions, and fuel totals.
  Wall-clock solver limits and solver/environment differences do not guarantee
  identical finite-time incumbents.

## Recovery commands used

Run from the repository root. These commands were used only after confirming
that the destination folders did not exist. Do not use them over a modified
results folder without first preserving your changes.

```powershell
git restore --source=1b2a1fef01e0b8a205fc5b9243efa5ea782d9798 --worktree -- `
  "8_Deliverable_Kuang\Output\v18_holding_comparison\20261013_072332_754727" `
  "8_Deliverable_Kuang\Output\v18_holding_comparison\v18.1_staggered_three_three_1200s"

# The single-aircraft GIF was added in a later retained snapshot.
git restore --source=6b99391e30c879803d04d51efbf5a317b24148af --worktree -- `
  "8_Deliverable_Kuang\Output\v18_holding_comparison\20261013_072332_754727\comparison.gif"
```

This does not switch branches, reset the repository, or replace source code.

## Environment

The runs use the existing Python 3.11.16 Conda environment with Gurobi, OpenAP,
NumPy, pandas, Matplotlib, Shapely and Pillow. A valid Gurobi license is required
for optimization. The interpreter used on this computer is:

```powershell
$py = 'D:\Folder\3. Files\U-M\Year 1\Semester 2\Summer LATTICE Lab Fast Project\FAST Code 4.0\.conda\python.exe'
```

Use your equivalent project interpreter if this path differs. No dependency
versions were changed for these runs.

To reconstruct the original fleet comparison tables from their saved JSON
summaries, this is the calculation used (run from the repository root):

```powershell
@'
import json
from pathlib import Path
import pandas as pd

base = Path("8_Deliverable_Kuang") / "Output" / "v18_holding_comparison"
for name in ("20261013_072332_754727", "v18.1_staggered_three_three_1200s"):
    root = base / name
    saved = json.loads((root / "comparison.json").read_text())
    pd.DataFrame(saved["cases"]).to_csv(root / "comparison.csv", index=False)
'@ | & $py -B -
```

This restores fleet-level numbers only; it cannot reconstruct lost waypoints
or per-aircraft CSVs.

## Fresh-run commands

Run from the repository root. Output directories must be new; change the final
directory name when repeating a run.

### Single aircraft, one weather region

```powershell
& $py -B '8_Deliverable_Kuang\main_v18.py' `
  --flight-count 1 --weather-regions 1 `
  --holding-cost-factor 0.75 --time-limit 60 `
  --output-dir '8_Deliverable_Kuang\Output\v18_holding_comparison\single_075_rerun_20261120'
```

- Aircraft: DAL1120_KMSNtoKDTW.
- W1 active at shared seconds 400-800.
- v18 fixes the destination to the nearest STAR.

### Three aircraft, three staggered weather regions

```powershell
& $py -B '8_Deliverable_Kuang\main_v18.1.py' `
  --flight-count 3 --weather-regions 3 `
  --holding-cost-factor 0.5 --time-limit 1200 `
  --output-dir '8_Deliverable_Kuang\Output\v18_holding_comparison\staggered_three_three_rerun_20261120'
```

- Aircraft: DAL1120, DAL1655 and EDV5018, with entry offsets 0, 485 and 166 s.
- W1: 400-800 s; W2: 800-1200 s; W3: 1000-1500 s.
- W2 and W3 retain their original 50 x 40 km size. Do not pass the W3 override
  options: the earlier/larger W3 experiment is a different comparison.
- v18.1 preserves optimization over candidate STAR destinations.

Both experiments use six 400-second intervals per aircraft, a 1% target gap,
210-knot level holding, B737 fuel at fixed 0.8 MTOW, and a 1 km weather margin.
Time zero is the first aircraft's entry, not each aircraft's individual entry.
Any positive temporal overlap conservatively constrains the entire flight
interval against that active region. All active regions constrain every
aircraft, regardless of plotting color/line-style assignments.

The holding factor scales holding time, distance and fuel **objective terms**;
reported physical fuel is not discounted. OFF and ON retain identical scenario
inputs; only holding availability changes. ON may select zero holds.

The solve limits exclude geometric initialization, model setup, validation and
rendering. The two experiments permit about 42 minutes of main optimization
in total.

## Regenerating PNGs and GIFs from complete results

The shared output code is [Functions/holding_output.py](../../Functions/holding_output.py).
The main scripts already write the comparison PNG. The following also creates
the GIF and applies corresponding-region line styles to the PNG:

```powershell
Push-Location '8_Deliverable_Kuang'
@'
import json
from pathlib import Path
import pandas as pd
from Functions.holding_output import animate_comparison, plot_comparison

for name in ("single_075_rerun_20261120",
             "staggered_three_three_rerun_20261120"):
    root = Path("Output") / "v18_holding_comparison" / name
    scenario = json.loads((root / "scenario.json").read_text())
    schedules = {
        case: [
            pd.read_csv(root / case / ac["acId"] / "df_wide.csv")
            for ac in scenario["aircraft"]
        ]
        for case in ("holding_off", "holding_on")
    }
    # These scenarios list DAL1120, DAL1655, EDV5018 in W1, W2, W3 order.
    mapping = {ac["acId"]: i for i, ac in enumerate(scenario["aircraft"])}
    plot_comparison(scenario, schedules, root,
                    aircraft_weather_regions=mapping)
    animate_comparison(root, frame_step_seconds=10, fps=8, dpi=100)
'@ | & $py -B -
Pop-Location
```

The GIF uses one shared clock, interpolated transit, and the saved racetrack
samples rather than a stationary holding marker. Pink fill means weather is
active at the displayed instant; dashed outlines mean it is inactive. Aircraft
are hidden before entry and marked at their STAR after arrival.

In the PNG, solid/dashed segments use the corresponding region's exact active
window: DAL1120/W1, DAL1655/W2, EDV5018/W3. Holding remains separately marked.
This visualization does not change any optimization or clearance constraints.

## Validation

The execution checks each fresh `scenario.json` against the corresponding
original scenario, verifies configured time limits and positive solution counts,
then uses `V18Tests.check_comparison` in [test_v18.py](../../test_v18.py) to check:

- OFF/ON output structure and aircraft entry times;
- holding counts, closed/level endpoints, and physical fuel accounting;
- clearance of transit segments and reconstructed holds from active weather;
- inter-aircraft separation over overlapping flight intervals.

Every original and regenerated GIF is decoded through all frames using Pillow,
and checked for multiple frames and looping playback.

The full fresh outputs include `comparison.csv`, `comparison.json`,
`aircraft_comparison.csv`, per-case solver logs and summaries, per-aircraft
waypoints, holding circuits, fuel/emissions, and weather checks.

**Backup note:** copy or archive the complete output folders, including CSVs.
Keeping only normally tracked Git files does not preserve enough data to
regenerate an original animation or independently recheck its trajectories.

## Completed fresh-run results

All four solves returned feasible incumbents with status `TIME_LIMIT`.
Both fresh scenarios matched their original saved scenario JSON exactly.
Fuel below is the direct, undiscounted OpenAP fleet total.

| Fresh run | Case | Configured limit | Reported solve runtime | Final gap | Holding | Fuel |
|---|---|---|---|---|---|---|
| Single aircraft | OFF | 60 s | 60.062 s | 3.79% | 0 s | 514.54 kg |
| Single aircraft | ON | 60 s | 60.034 s | 1.31% | 400 s | 489.92 kg |
| Three aircraft | OFF | 1200 s | 2377.921 s | 3.30% | 0 s | 1034.88 kg |
| Three aircraft | ON | 1200 s | 1200.302 s | 1.26% | 400 s | 1022.46 kg |

Both ON solutions selected DAL1120's entry hold at shared seconds 0-400.
The single-aircraft ON solution uses 24.62 kg less fuel than its OFF incumbent;
the three-aircraft difference is 12.42 kg. These are feasible-solution
comparisons, not proven optimal savings. None reached the requested 1% gap.

**Runtime caveat:** the three-aircraft OFF solve was configured with
`TimeLimit=1200`, but Gurobi reported 2377.921 s. Its solver log jumps from
760 s to 2377 s before reporting the time limit. The record does not establish
why this elapsed-time jump occurred; it must not be described as a 1200-second
actual runtime or as an intentionally increased limit.

### Open the outputs

| Run | PNG | GIF | Fleet data |
|---|---|---|---|
| Fresh single aircraft | [Plot](single_075_rerun_20261120/comparison.png) | [Animation](single_075_rerun_20261120/comparison.gif) | [CSV](single_075_rerun_20261120/comparison.csv) |
| Fresh three aircraft | [Plot](staggered_three_three_rerun_20261120/comparison.png) | [Animation](staggered_three_three_rerun_20261120/comparison.gif) | [CSV](staggered_three_three_rerun_20261120/comparison.csv) |
| Recovered original single aircraft | [Plot](20261013_072332_754727/comparison.png) | [Animation](20261013_072332_754727/comparison.gif) | [Reconstructed CSV](20261013_072332_754727/comparison.csv) |
| Recovered original three aircraft | [Plot](v18.1_staggered_three_three_1200s/comparison.png) | [Animation](v18.1_staggered_three_three_1200s/comparison.gif) | [Reconstructed CSV](v18.1_staggered_three_three_1200s/comparison.csv) |

The new GIFs contain 201 frames (24.12 s playback) and 210 frames
(25.20 s playback), respectively, at 1400 x 700 pixels. All frames decoded
successfully. Both fresh comparison PNGs were visually inspected, and the
weather, separation, holding and fuel checks described above passed.

No simulation source files were changed, and the old solutions were not
replaced by the new ones.
