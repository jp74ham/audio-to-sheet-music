"""Evaluate predicted note_events.csv and measures_table.csv against ground truth.

Run: python evaluate_events.py --pred-dir model_results/5/merged --root Dataset
(or --pred-notes / --pred-measures with explicit, repeatable CSV paths)

Predicted files use the ground-truth columns. Notes need source_score, pitch_midi,
onset_beats and dur_beats (alter, part, event_type, dataset are optional). Measures
need source_score, onset_beats_exact and dur_beats_exact (part, time_signature are
optional). Only scores present in the prediction files are evaluated.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

EPS = 1e-9


# Read a CSV into dictionaries and reject files missing required columns.
def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}: {sorted(required)}")
        return list(reader)


def norm(path):
    return str(path).replace("\\", "/").strip()


def to_int(value, default):
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


# Parse beat values that may be decimals or exact fractions such as "125001/250000".
def beats(value):
    return float(Fraction(value.strip()))


# Find reference CSVs anywhere under root, excluding the prediction files themselves.
def find_reference(root, name, exclude):
    excluded = {path.resolve() for path in exclude}
    paths = [path for path in sorted(root.rglob(name)) if path.resolve() not in excluded]
    if not paths:
        raise FileNotFoundError(f"No {name} found under {root}")
    return paths


# Group rows by score and keep only the lowest part, as build_targets.py does.
def by_score(rows, build):
    grouped = defaultdict(list)
    for row in rows:
        grouped[norm(row["source_score"])].append(row)
    result = {}
    for score, items in grouped.items():
        keep = min(to_int(row.get("part"), 1) for row in items)
        result[score] = [build(row) for row in items if to_int(row.get("part"), 1) == keep]
    return result


# Notes are (onset, duration, pitch, alter) in quarter-note beats; rests are ignored.
def read_notes(paths):
    required = {"source_score", "pitch_midi", "onset_beats", "dur_beats"}
    rows = []
    for path in paths:
        rows += [row for row in read_csv(path, required)
                 if row.get("event_type", "note") == "note" and row["pitch_midi"] != ""]
    datasets = {norm(row["source_score"]): row.get("dataset", "") for row in rows}
    notes = by_score(rows, lambda r: (float(r["onset_beats"]), float(r["dur_beats"]),
                                      to_int(r["pitch_midi"], -1), to_int(r.get("alter"), 0)))
    return notes, datasets


# Measures are (onset, duration, time_signature) in quarter-note beats.
def read_measures(paths):
    required = {"source_score", "onset_beats_exact", "dur_beats_exact"}
    rows = []
    for path in paths:
        rows += read_csv(path, required)
    datasets = {norm(row["source_score"]): row.get("dataset", "") for row in rows}
    measures = by_score(rows, lambda r: (beats(r["onset_beats_exact"]), beats(r["dur_beats_exact"]),
                                         r.get("time_signature", "").strip()))
    return measures, datasets


# Match items one-to-one when keys are equal and onsets (item[0]) are within tolerance.
def match(predicted, reference, key, tolerance):
    groups = defaultdict(lambda: ([], []))
    for item in predicted:
        groups[key(item)][0].append(item)
    for item in reference:
        groups[key(item)][1].append(item)
    pairs = []
    for pred, ref in groups.values():
        pred.sort()
        ref.sort()
        i = j = 0
        while i < len(pred) and j < len(ref):
            if pred[i][0] < ref[j][0] - tolerance - EPS:
                i += 1
            elif ref[j][0] < pred[i][0] - tolerance - EPS:
                j += 1
            else:
                pairs.append((pred[i], ref[j]))
                i += 1
                j += 1
    return pairs


def add(counts, name, matched, predicted, reference):
    total = counts.setdefault(name, [0, 0, 0])
    for index, value in enumerate((matched, predicted, reference)):
        total[index] += value


# Return an undefined result as None rather than dividing by zero.
def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def prf(matched, predicted, reference):
    return {"matched": matched, "predicted": predicted, "reference": reference,
            "precision": fraction(matched, predicted), "recall": fraction(matched, reference),
            "f1": fraction(2 * matched, predicted + reference)}


# Count note matches for one score: pitch+onset, plus duration, plus alteration agreement.
def note_counts(predicted, reference, onset_tol, dur_tol):
    pairs = match(predicted, reference, lambda n: n[2], onset_tol)
    with_dur = [(p, r) for p, r in pairs if abs(p[1] - r[1]) <= dur_tol + EPS]
    return {
        "onset": (len(pairs), len(predicted), len(reference)),
        "onset_duration": (len(with_dur), len(predicted), len(reference)),
        "matched_duration": (len(with_dur), len(pairs), len(pairs)),
        "matched_alter": (sum(p[3] == r[3] for p, r in pairs), len(pairs), len(pairs)),
    }


# Count measure-start matches for one score, then duration and time-signature agreement.
def measure_counts(predicted, reference, onset_tol, dur_tol):
    pairs = match(predicted, reference, lambda m: 0, onset_tol)
    return {
        "start": (len(pairs), len(predicted), len(reference)),
        "matched_duration": (sum(abs(p[1] - r[1]) <= dur_tol + EPS for p, r in pairs),
                             len(pairs), len(pairs)),
        "matched_time_signature": (sum(p[2] == r[2] for p, r in pairs), len(pairs), len(pairs)),
        "exact_measure_count": (int(len(predicted) == len(reference)), 1, 1),
    }


# Find the constant beat offset that best lines up one score's predicted notes with the
# reference (e.g. leading silence). Candidates come from the first few onsets of each side.
def best_shift(predicted, reference, onset_tol, max_shift, candidates=5):
    if not predicted or not reference:
        return 0.0
    pred = sorted(predicted)
    ref = sorted(reference)
    options = {0.0}
    for r in ref[:candidates]:
        for p in pred[:candidates]:
            if abs(r[0] - p[0]) <= max_shift:
                options.add(r[0] - p[0])

    def score(shift):
        moved = [(p[0] + shift,) + p[1:] for p in pred]
        return len(match(moved, ref, lambda n: n[2], onset_tol))

    return max(sorted(options, key=abs), key=score)


def apply_shift(notes, shift):
    return [(n[0] + shift,) + n[1:] for n in notes]


# Evaluate every predicted score against the reference and pool the counts.
def evaluate(predicted, reference, datasets, counter, onset_tol, dur_tol):
    pooled, by_dataset = {}, defaultdict(dict)
    for score, items in predicted.items():
        if score not in reference:
            raise ValueError(f"Predicted score not found in reference: {score}")
        for name, values in counter(items, reference[score], onset_tol, dur_tol).items():
            add(pooled, name, *values)
            add(by_dataset[datasets.get(score, "")], name, *values)
    return pooled, by_dataset


def summarize(pooled):
    result = {}
    for name, (matched, predicted, reference) in pooled.items():
        if name.startswith("matched_") or name.startswith("exact_"):
            result[name] = {"correct": matched, "total": predicted, "value": fraction(matched, predicted)}
        else:
            result[name] = prf(matched, predicted, reference)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path,
                        help="folder with the same layout as the ground truth, e.g. "
                             "model_results/5/merged (all note_events.csv and measures_table.csv under it)")
    parser.add_argument("--pred-notes", type=Path, action="append", default=[],
                        help="predicted note_events.csv (repeatable)")
    parser.add_argument("--pred-measures", type=Path, action="append", default=[],
                        help="predicted measures_table.csv (repeatable)")
    parser.add_argument("--root", type=Path, default=Path("Dataset"),
                        help="dataset folder searched for reference CSVs (default: Dataset)")
    parser.add_argument("--ref-notes", type=Path, action="append", default=[],
                        help="reference note_events.csv (repeatable; default: all under --root)")
    parser.add_argument("--ref-measures", type=Path, action="append", default=[],
                        help="reference measures_table.csv (repeatable; default: all under --root)")
    parser.add_argument("--onset-tolerance", type=float, default=0.125,
                        help="beats allowed between predicted and reference onsets")
    parser.add_argument("--duration-tolerance", type=float, default=0.05,
                        help="beats allowed between predicted and reference durations")
    parser.add_argument("--no-align-offset", action="store_true",
                        help="do not estimate a per-score time offset for predicted notes")
    parser.add_argument("--max-offset", type=float, default=4.0,
                        help="largest per-score offset in beats considered when aligning")
    parser.add_argument("--output", type=Path, help="write the JSON report to a new file")
    args = parser.parse_args()
    if args.onset_tolerance < 0 or args.duration_tolerance < 0:
        parser.error("tolerances must not be negative")
    if args.output and args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    pred_note_paths = list(args.pred_notes)
    pred_measure_paths = list(args.pred_measures)
    if args.pred_dir:
        pred_note_paths += sorted(args.pred_dir.rglob("note_events.csv"))
        pred_measure_paths += sorted(args.pred_dir.rglob("measures_table.csv"))
    if not pred_note_paths or not pred_measure_paths:
        parser.error("provide --pred-dir, or both --pred-notes and --pred-measures")
    predictions = pred_note_paths + pred_measure_paths
    ref_notes = args.ref_notes or find_reference(args.root, "note_events.csv", predictions)
    ref_measures = args.ref_measures or find_reference(args.root, "measures_table.csv", predictions)
    pred_notes, _ = read_notes(pred_note_paths)
    ref_note_rows, note_datasets = read_notes(ref_notes)
    shifts = {}
    if not args.no_align_offset:
        for score in pred_notes:
            if score not in ref_note_rows:
                continue
            shifts[score] = best_shift(pred_notes[score], ref_note_rows[score],
                                       args.onset_tolerance, args.max_offset)
            pred_notes[score] = apply_shift(pred_notes[score], shifts[score])
    pred_measures, _ = read_measures(pred_measure_paths)
    ref_measure_rows, measure_datasets = read_measures(ref_measures)

    note_total, note_by_dataset = evaluate(pred_notes, ref_note_rows, note_datasets, note_counts,
                                           args.onset_tolerance, args.duration_tolerance)
    measure_total, measure_by_dataset = evaluate(pred_measures, ref_measure_rows, measure_datasets,
                                                 measure_counts, args.onset_tolerance,
                                                 args.duration_tolerance)
    report = {
        "onset_tolerance_beats": args.onset_tolerance,
        "duration_tolerance_beats": args.duration_tolerance,
        "note_offset_alignment": {"enabled": not args.no_align_offset,
                                  "scores_shifted": sum(abs(s) > EPS for s in shifts.values()),
                                  "mean_abs_shift_beats": fraction(sum(abs(s) for s in shifts.values()),
                                                                   len(shifts))},
        "notes": {"scores": len(pred_notes), "overall": summarize(note_total),
                  "by_dataset": {key: summarize(value) for key, value in sorted(note_by_dataset.items())}},
        "measures": {"scores": len(pred_measures), "overall": summarize(measure_total),
                     "by_dataset": {key: summarize(value)
                                    for key, value in sorted(measure_by_dataset.items())}},
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
