"""Merge per-recording predicted note_events / measures_table CSVs into one CSV per dataset."""
import argparse
import csv
from pathlib import Path

KINDS = (
    ("note_events", "*_note_events.csv"),
    ("measures_table", "*_measures_table.csv"),
)


def merge(folder, kind, pattern, out_root):
    rows_by_dataset = {}
    fields = None
    for path in sorted((folder / kind).glob(pattern)):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = fields or reader.fieldnames
            for row in reader:
                rows_by_dataset.setdefault(row["dataset"], []).append(row)
    for dataset, rows in sorted(rows_by_dataset.items()):
        out_dir = out_root / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{kind}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{out_path}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="e.g. model_results/5 model_results/6")
    parser.add_argument("--output-name", default="merged")
    args = parser.parse_args()
    for folder in args.folders:
        for kind, pattern in KINDS:
            merge(folder, kind, pattern, folder / args.output_name)


if __name__ == "__main__":
    main()
