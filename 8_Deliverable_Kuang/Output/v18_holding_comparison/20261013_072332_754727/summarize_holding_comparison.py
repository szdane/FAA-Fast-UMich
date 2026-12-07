"""Summarize holding-off versus holding-on results from aircraft_comparison.csv."""

import csv
import math
from pathlib import Path
import sys


RESULTS_DIR = Path(__file__).resolve().parent
INPUT_CSV = RESULTS_DIR / "aircraft_comparison.csv"
OUTPUT_MD = RESULTS_DIR / "holding_comparison_summary.md"


def load_results():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Could not find comparison data: {INPUT_CSV}")

    results = {}
    with INPUT_CSV.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"acId", "case", "airborne_seconds", "total_fuel_kg"}
        missing_columns = required_columns.difference(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                "CSV is missing required columns: " + ", ".join(sorted(missing_columns))
            )

        for row in reader:
            case = row["case"]
            if case not in {"holding_off", "holding_on"}:
                continue

            flight = row["acId"]
            flight_results = results.setdefault(flight, {})
            if case in flight_results:
                raise ValueError(f"Duplicate {case} result for {flight}")

            try:
                time_seconds = float(row["airborne_seconds"])
                fuel_kg = float(row["total_fuel_kg"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid time or fuel value for {flight} ({case})") from error

            if not math.isfinite(time_seconds) or not math.isfinite(fuel_kg):
                raise ValueError(f"Non-finite time or fuel value for {flight} ({case})")

            flight_results[case] = {
                "time": time_seconds,
                "fuel": fuel_kg,
            }

    if not results:
        raise ValueError("No holding_off / holding_on results found in the CSV")

    for flight, flight_results in results.items():
        missing_cases = {"holding_off", "holding_on"}.difference(flight_results)
        if missing_cases:
            raise ValueError(
                f"{flight} is missing comparison case(s): {', '.join(sorted(missing_cases))}"
            )

    return results


def format_report(results):
    flights = []
    for flight, cases in sorted(results.items()):
        off = cases["holding_off"]
        on = cases["holding_on"]
        flights.append(
            {
                "name": flight,
                "off_time": off["time"],
                "on_time": on["time"],
                "delta_time": on["time"] - off["time"],
                "off_fuel": off["fuel"],
                "on_fuel": on["fuel"],
                "delta_fuel": on["fuel"] - off["fuel"],
            }
        )

    count = len(flights)
    total = {
        key: sum(flight[key] for flight in flights)
        for key in (
            "off_time", "on_time", "delta_time",
            "off_fuel", "on_fuel", "delta_fuel",
        )
    }
    average = {key: value / count for key, value in total.items()}

    def format_row(label, values):
        return (
            f"  {label:<38} {values['off_time']:>10.0f} {values['on_time']:>10.0f}"
            f" {values['delta_time']:>8.0f} {values['off_fuel']:>10.1f}"
            f" {values['on_fuel']:>10.1f} {values['delta_fuel']:>9.1f}"
        )

    table = [
        "=" * 103,
        "  SUMMARY — Holding OFF vs Holding ON",
        "=" * 103,
        (
            f"  {'Flight':<38} {'Off time':>10} {'On time':>10} {'Δtime':>8}"
            f" {'Off fuel':>10} {'On fuel':>10} {'Δfuel':>9}"
        ),
        (
            f"  {'':<38} {'(s)':>10} {'(s)':>10} {'(s)':>8}"
            f" {'(kg)':>10} {'(kg)':>10} {'(kg)':>9}"
        ),
        "  " + "-" * 101,
    ]
    table.extend(format_row(flight["name"], flight) for flight in flights)
    table.extend(
        [
            "  " + "-" * 101,
            format_row("TOTAL", total),
            format_row("AVERAGE", average),
            "=" * 103,
        ]
    )
    return "\n".join(table), flights, total, average


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results = load_results()
    table, flights, total, average = format_report(results)

    report = "\n".join(
        [
            "# Holding OFF vs Holding ON",
            "",
            f"Source data: `{INPUT_CSV.name}`",
            "",
            "Time is shown to the nearest second and fuel to 0.1 kg. "
            "Deltas are calculated as ON minus OFF before rounding.",
            "",
            "```text",
            table,
            "```",
            "",
            "Holding-on totals include holding time and holding fuel.",
            "Solver status for this run: both cases reached their time limit; "
            "these are best-found solutions, not proven optima.",
            "",
        ]
    )
    OUTPUT_MD.write_text(report, encoding="utf-8")

    print(table)
    print(f"\nMarkdown report written to: {OUTPUT_MD}")


if __name__ == "__main__":
    main()
