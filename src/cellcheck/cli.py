"""Part F: fleet reporting, replacement planning, and command-line interface."""

import pandas as pd

REPORT_COLUMNS = ["cell_id", "chemistry", "cycles", "soh_pct", "status", "resistance_mohm", "rul_cycles"]


def fleet_report(fleet):
    """Return one row per cell, ordered from lowest to highest state of health."""
    rows = []
    for cell in fleet.cells.values():
        cycles = cell.history.cycles()
        resistance = cell.history.resistance()
        if len(cycles) == 0 or len(resistance) == 0:
            raise ValueError(f"Cell {cell.cell_id!r} has no cycle or resistance measurements.")
        rows.append({
            "cell_id": cell.cell_id,
            "chemistry": cell.chemistry,
            "cycles": int(cycles[-1]),
            "soh_pct": float(cell.soh()),
            "status": cell.status(),
            "resistance_mohm": float(resistance[-1]),
            "rul_cycles": float(cell.predict_rul()),
        })
    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    return report.sort_values("soh_pct", ascending=True).reset_index(drop=True)


def replacement_plan(report, cycles_per_month=30):
    """Return a copy of a fleet report with estimated months left and actions."""
    if not isinstance(cycles_per_month, (int, float)) or not pd.notna(cycles_per_month) or cycles_per_month <= 0:
        raise ValueError("cycles_per_month must be a positive number.")
    missing = {"status", "rul_cycles"}.difference(report.columns)
    if missing:
        raise KeyError(f"report is missing required columns: {sorted(missing)}")
    plan = report.copy()
    plan["months_left"] = plan["rul_cycles"] / cycles_per_month
    actions = []
    for status, months in zip(plan["status"], plan["months_left"]):
        if status == "End-of-Life":
            actions.append("replace now")
        elif pd.isna(months):
            actions.append("monitor")
        elif months < 6:
            actions.append("within 6 months")
        elif months < 12:
            actions.append("within 12 months")
        else:
            actions.append("monitor")
    plan["action"] = actions
    return plan


def run_cli(fleet, input_func=input):
    """Run the CellCheck menu and return the menu choices entered."""
    history = []
    cells_by_id = {str(cell_id).upper(): cell for cell_id, cell in fleet.cells.items()}
    while True:
        print("\n=== CellCheck Fleet Menu ===")
        print("1) List all cells")
        print("2) View cell details")
        print("3) Fleet report")
        print("4) Replacement plan")
        print("q) Quit")
        try:
            choice = input_func("Choice: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CellCheck.")
            return history
        history.append(choice)
        if choice == "1":
            if not cells_by_id:
                print("No cells are loaded.")
                continue
            print("\nCell inventory:")
            for cell_id in sorted(cells_by_id):
                cell = cells_by_id[cell_id]
                print(f"{cell.cell_id}: {cell.chemistry} | SOH {cell.soh():.2f}% | {cell.status()}")
        elif choice == "2":
            cell_id = input_func("Cell id: ").strip().upper()
            cell = cells_by_id.get(cell_id)
            if cell is None:
                print(f"Unknown cell ID: {cell_id}")
                continue
            print(f"Cell: {cell.cell_id}")
            print(f"Chemistry: {cell.chemistry}")
            print(f"SOH: {cell.soh():.2f}%")
            print(f"Status: {cell.status()}")
            print(f"Remaining useful life: {cell.predict_rul()} cycles")
            print(f"Energy: {cell.energy_wh():.2f} Wh")
        elif choice == "3":
            print(fleet_report(fleet).to_string(index=False))
        elif choice == "4":
            print(replacement_plan(fleet_report(fleet)).to_string(index=False))
        elif choice == "q":
            print("Exiting CellCheck.")
            return history
        else:
            print("Invalid choice")


def main():
    """Load the standard dataset and launch the CLI."""
    from pathlib import Path
    from .data_pipeline import load_cycle_data, clean_cycle_data
    from .models import FleetAnalyzer
    data = Path("data")
    fleet = FleetAnalyzer.from_dataframes(clean_cycle_data(load_cycle_data(data / "cycle_data.csv")), pd.read_csv(data / "cells.csv"))
    run_cli(fleet)

if __name__ == "__main__":
    main()
