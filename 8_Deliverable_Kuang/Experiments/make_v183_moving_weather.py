"""Make a moving-weather CSV from the recorded DTW snapshot (the motion is made up).

Frame 0 is the recorded snapshot. Every later frame is the same weather moved
--shift-km further to the northeast and stamped --step-minutes later. All columns
are kept; only timestamp_utc and the latitude/longitude columns change, so row,
col and cell_id still name the cell's place in frame 0.

Kilometres are turned into degrees at DTW's latitude, so the shift is exact at DTW
and within about 3% elsewhere in the 300 km area.

Example (run from 8_Deliverable_Kuang):
    python Experiments\\make_v183_moving_weather.py --shift-km 5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENTS = Path(__file__).resolve().parent
SNAPSHOT = EXPERIMENTS.parent / "Input" / "DTW_20260903T1900Z_FL110_r300km_c16km_35dBZ_p90_pt060_infeas.csv"
DTW_LAT0 = 42.2125
METRES_PER_DEGREE = np.radians(1.0) * 6371000.0  # Same Earth radius as the project's map projection.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=13, help="Number of frames, including the recorded one.")
    parser.add_argument("--step-minutes", type=float, default=5.0, help="Minutes between frames.")
    parser.add_argument("--shift-km", type=float, default=5.0, help="Distance moved northeast per frame, km.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.frames < 2 or args.step_minutes <= 0 or args.shift_km <= 0:
        parser.error("Need at least two frames, a positive step and a positive shift.")

    snapshot = pd.read_csv(SNAPSHOT)
    if snapshot.timestamp_utc.nunique() != 1:
        raise ValueError("The source file must hold exactly one snapshot.")
    start = pd.to_datetime(snapshot.timestamp_utc.iloc[0])
    axis_shift_m = args.shift_km * 1000.0 / np.sqrt(2.0)  # Northeast: equal parts east and north.
    north_deg = axis_shift_m / METRES_PER_DEGREE
    east_deg = axis_shift_m / (METRES_PER_DEGREE * np.cos(np.radians(DTW_LAT0)))
    frames = []
    for index in range(args.frames):
        frame = snapshot.copy()
        frame["timestamp_utc"] = (start + pd.Timedelta(minutes=index * args.step_minutes)).strftime("%Y-%m-%d %H:%M:%S")
        frame[["centroid_lat", "min_lat", "max_lat"]] += index * north_deg
        frame[["centroid_lon", "min_lon", "max_lon"]] += index * east_deg
        frames.append(frame)

    output = args.output or EXPERIMENTS / "v183_dynamic_weather" / (
        f"DTW_20260903T1900Z_FL110_synthetic_NE_{args.shift_km:g}km_per_{args.step_minutes:g}min_infeas.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)
    print(f"Wrote {args.frames} frames ({len(snapshot)} cells each, {int(snapshot.infeasible.sum())} infeasible) to {output}")
    print(f"Each frame moves {args.shift_km:g} km northeast: {north_deg:.5f} deg north and {east_deg:.5f} deg east.")


if __name__ == "__main__":
    main()
