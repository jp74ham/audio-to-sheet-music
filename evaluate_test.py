"""Evaluate a trained checkpoint on complete test recordings.

Run: python evaluate_test.py checkpoints_train_val/best.pt --root Dataset
python evaluate_test.py checkpoints_train_val/best.pt --root .\Dataset --language non-english --output .\test_non_english_report.json --csv-output .\test_non_english_metrics.csv
python evaluate_test.py checkpoints_train_val/best.pt --root .\Dataset --language english --output .\test_english_report.json --csv-output .\test_english_metrics.csv

"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from dataset import find_arrays
from model import TranscriptionModel
from train import compute_loss
from vocab import alter_classes, dur_classes, pitch_classes


# Read a CSV into dictionaries and reject files missing required columns.
def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}")
        return list(reader)


# Normalize path separators so manifest and target-index WAV paths can match.
def recording_key(path):
    return path.replace("\\", "/").strip()

# Identify English recordings using the language directory in the WAV path.
def is_english_recording(wav):
    normalized = "/" + recording_key(wav).strip("/").lower() + "/"
    return "/singing/english/en_wavs/" in normalized

# Select test WAVs from the manifest and verify the target index agrees.
# Return their paths and an index of all available target rows.
# Select test WAVs from the manifest and verify the target index agrees.
# Return their paths and an index of all available target rows.
def test_rows(root, targets):
    manifest = read_csv(root / "splits.csv", {"wav", "split", "dataset"})
    index = read_csv(targets / "index.csv", {
        "wav", "split", "dataset", "status", "target", "frames", "time_signature",
    })
    manifest_by_wav = {}
    for row in manifest:
        key = recording_key(row["wav"])
        if not key or key in manifest_by_wav:
            raise ValueError(f"Empty or duplicate WAV in splits.csv: {key!r}")
        manifest_by_wav[key] = row

    index_by_wav = {}
    for row in index:
        key = recording_key(row["wav"])
        if not key or key in index_by_wav:
            raise ValueError(f"Empty or duplicate WAV in target index: {key!r}")
        if key not in manifest_by_wav:
            raise ValueError(f"Target index WAV not found in splits.csv: {key}")
        expected = manifest_by_wav[key]
        if row["split"] != expected["split"] or row["dataset"] != expected["dataset"]:
            raise ValueError(f"Target index disagrees with splits.csv for {key}; rebuild targets")
        index_by_wav[key] = row

    test = [key for key, row in manifest_by_wav.items() if row["split"] == "test"]
    if not test:
        raise ValueError("No test recordings in splits.csv")
    return test, index_by_wav


# Calculate the context frames needed on each side of an inference chunk.
def receptive_radius(model):
    # Sum the temporal reach of supported convolutions within a model component.
    def radius(module, conv_type):
        total = 0
        for layer in module.modules():
            if isinstance(layer, conv_type):
                kernel, dilation, stride, padding = (
                    layer.kernel_size[0], layer.dilation[0], layer.stride[0], layer.padding[0]
                )
                width = (kernel - 1) * dilation
                if stride != 1 or width % 2 or padding != width // 2:
                    raise ValueError("Unsupported temporal convolution for chunked evaluation")
                total += width // 2
        return total

    audio = radius(model.audio.freq_enc, torch.nn.Conv2d) + radius(
        model.audio.temporal, torch.nn.Conv1d
    )
    swift = radius(model.swift, torch.nn.Conv1d)
    return max(audio, swift) + radius(model.fusion, torch.nn.Conv1d)


# Run inference across an entire recording in context-overlapping chunks.
# Keep only each chunk's central frames and join the outputs in recording order.
@torch.no_grad()
def predict_recording(model, audio, swift, device, chunk_frames):
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    model.eval()
    context = receptive_radius(model)
    length = len(audio)
    outputs = {}
    for start in range(0, length, chunk_frames):
        end = min(start + chunk_frames, length)
        left, right = max(0, start - context), min(length, end + context)
        x = torch.from_numpy(np.asarray(audio[left:right], dtype=np.float32)).unsqueeze(0).to(device)
        sw = torch.from_numpy(np.asarray(swift[left:right], dtype=np.float32)).unsqueeze(0).to(device)
        for key, value in model(x, sw).items():
            section = value[:, start - left:end - left].detach().cpu()
            if not torch.isfinite(section).all():
                raise ValueError(f"Non-finite model output: {key}")
            outputs.setdefault(key, []).append(section)
    return {key: torch.cat(parts, dim=1) for key, parts in outputs.items()}


# Turn consecutive positive predictions into peaks, then match them to valid
# reference events at most once each within the given frame tolerance.
def event_counts(logits, truth, valid, tolerance=1):
    """Count one-to-one matches of thresholded prediction runs and target frames."""
    positive = (logits > 0) & valid
    starts = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    ends = np.flatnonzero(positive & ~np.r_[positive[1:], False]) + 1
    predicted = [int(a + np.argmax(logits[a:b])) for a, b in zip(starts, ends)]
    expected = np.flatnonzero((truth > 0) & valid)
    i = j = matches = 0
    while i < len(predicted) and j < len(expected):
        if predicted[i] < expected[j] - tolerance:
            i += 1
        elif expected[j] < predicted[i] - tolerance:
            j += 1
        else:
            matches += 1
            i += 1
            j += 1
    return matches, len(predicted), len(expected)


# Return an undefined result as None rather than dividing by zero.
def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


# Save summary metrics, coverage counts, and skip examples as a new CSV file.
def write_results_table(path, report):
    fields = ("metric", "value", "correct", "frames", "matched", "predicted", "reference", "example")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for key in ("checkpoint", "device", "language_selection",
            "test_recordings", "evaluated_recordings",
                    "frames", "labelled_frames", "mean_recording_loss",
                    "measure_eligible_recordings", "event_tolerance_frames"):
            writer.writerow({"metric": key, "value": report[key]})
        writer.writerow({"metric": "skipped_recordings", "value": sum(report["skipped_recordings"].values())})
        for dataset, count in sorted(report["evaluated_by_dataset"].items()):
            writer.writerow({"metric": f"evaluated_{dataset}", "value": count})
        for reason, count in sorted(report["skipped_recordings"].items()):
            writer.writerow({"metric": f"skipped_{reason}", "value": count,
                             "example": report["skipped_examples"][reason]})
        for name, result in report["accuracy"].items():
            writer.writerow({"metric": f"{name}_accuracy", "value": result["value"],
                             "correct": result["correct"], "frames": result["frames"]})
        for name, result in report["events"].items():
            for metric in ("precision", "recall", "f1"):
                writer.writerow({"metric": f"{name}_{metric}", "value": result[metric],
                                 "matched": result["matched"], "predicted": result["predicted"],
                                 "reference": result["reference"]})


# Load one recording's features and targets, then calculate its loss and counts.
# Return a skip reason when a required file is missing; reject malformed data.
def evaluate_recording(model, row, root, targets_root, swift_roots, device, chunk_frames):
    wav = recording_key(row["wav"])
    audio_path, swift_path, _ = find_arrays(root, wav, swift_roots)
    target_path = PurePosixPath(recording_key(row["target"]))
    if target_path.is_absolute() or ".." in target_path.parts or not target_path.parts:
        raise ValueError(f"Invalid target path for {wav}: {row['target']!r}")
    target_path = targets_root.joinpath(*target_path.parts)
    for kind, path in (("logstft", audio_path), ("swift", swift_path), ("target", target_path)):
        if path is None or not path.is_file():
            return None, f"missing_{kind}"

    length = int(row["frames"])
    if length <= 0:
        raise ValueError(f"Invalid frame count for {wav}: {row['frames']!r}")
    audio = np.load(audio_path, mmap_mode="r", allow_pickle=False)
    swift = np.load(swift_path, mmap_mode="r", allow_pickle=False)
    with np.load(target_path, allow_pickle=False) as archive:
        target = {key: archive[key] for key in ("state", "pitch", "alter", "dur", "onset", "offset", "measure")}
    if audio.shape != (length, 144) or swift.shape != (length, 10):
        raise ValueError(f"Feature shape mismatch for {wav}")
    if any(value.shape != (length,) for value in target.values()):
        raise ValueError(f"Target shape mismatch for {wav}")
    if not np.isin(target["state"], [-1, 0, 1]).all():
        raise ValueError(f"Invalid state labels for {wav}")
    if any(not np.isin(target[key], [0, 1]).all() for key in ("onset", "offset", "measure")):
        raise ValueError(f"Invalid event labels for {wav}")

    output = predict_recording(model, audio, swift, device, chunk_frames)
    state = target["state"]
    labels = {
        "pitch": pitch_classes(target["pitch"]),
        "dur": dur_classes(target["dur"]),
        "alter": alter_classes(target["alter"]),
    }
    metered = row["time_signature"] not in ("", "unmetered") and bool(target["measure"].any())
    batch = {
        "state": torch.from_numpy(state.astype(np.int64))[None, :],
        **{key: torch.from_numpy(value.astype(np.int64))[None, :] for key, value in labels.items()},
        **{key: torch.from_numpy(target[key].astype(np.float32))[None, :]
           for key in ("onset", "offset", "measure")},
        "valid": torch.ones((1, length), dtype=torch.bool),
        "metered": torch.tensor([metered]),
    }
    with torch.no_grad():
        loss, _ = compute_loss(output, batch)
    if not math.isfinite(float(loss)):
        raise ValueError(f"Non-finite loss for {wav}")
    result = {"frames": length, "labelled_frames": int((state >= 0).sum()),
              "loss": float(loss), "measure_eligible": metered, "accuracy": {}, "events": {}}
    for key in ("pitch", "dur", "alter"):
        mask = (state == 1) & (labels[key] >= 0)
        pred = output[key].argmax(dim=-1).numpy()[0]
        result["accuracy"][key] = (int(((pred == labels[key]) & mask).sum()), int(mask.sum()))
    mask = state >= 0
    pred = output["rest"].numpy()[0] > 0
    result["accuracy"]["rest"] = (int(((pred == (state == 0)) & mask).sum()), int(mask.sum()))
    for key in ("onset", "offset"):
        result["events"][key] = event_counts(output[key].numpy()[0], target[key], mask)
    if metered:
        result["events"]["measure"] = event_counts(
            output["measure"].numpy()[0], target["measure"], np.ones(length, dtype=bool)
        )
    return result, None


# Load the checkpoint, evaluate usable test recordings, and write reports.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--targets", type=Path, help="default: <root>/targets")
    parser.add_argument("--swift-root", type=Path, action="append", default=[])
    parser.add_argument("--chunk-frames", type=int, default=512)
    parser.add_argument(
    "--language",
    choices=("non-english", "english", "all"),
    default="non-english",
    help="test recordings to evaluate (default: non-english)",
)
    parser.add_argument("--output", type=Path, help="write the JSON report to a new file")
    parser.add_argument("--csv-output", type=Path, default=Path("test_metrics.csv"),
                    help="results table path (default: test_metrics.csv)")
    args = parser.parse_args()
    if args.chunk_frames <= 0:
        parser.error("--chunk-frames must be positive")
    if args.output and args.output.resolve() == args.csv_output.resolve():
        parser.error("--output and --csv-output must name different files")
    for path in (args.output, args.csv_output):
        if path and path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    targets = args.targets or args.root / "targets"
    test, index = test_rows(args.root, targets)

    # Filter the test set by singing language.
    if args.language == "non-english":
        test = [wav for wav in test if not is_english_recording(wav)]
    elif args.language == "english":
        test = [wav for wav in test if is_english_recording(wav)]

    if not test:
        raise RuntimeError(
            f"No test recordings found for language selection: {args.language}"
        )

    print(
        f"Evaluating {len(test)} {args.language} test recordings",
        file=sys.stderr,
        flush=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = TranscriptionModel().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    roots = [args.root, args.root / "swift_arrays", *args.swift_root]
    skipped = Counter()
    samples = {}
    accuracy = {key: [0, 0] for key in ("pitch", "dur", "alter", "rest")}
    events = {key: [0, 0, 0] for key in ("onset", "offset", "measure")}
    frames = labelled = evaluated = measure_clips = 0
    loss_sum = 0.0
    by_dataset = Counter()
    for number, wav in enumerate(test, 1):
        row = index.get(wav)
        if row is None:
            reason = "missing_index"
        elif row["status"] != "ok":
            reason = f"target_status:{row['status']}"
        else:
            result, reason = evaluate_recording(
                model, row, args.root, targets, roots, device, args.chunk_frames
            )
        if reason:
            skipped[reason] += 1
            samples.setdefault(reason, wav)
        else:
            evaluated += 1
            by_dataset[row["dataset"]] += 1
            frames += result["frames"]
            labelled += result["labelled_frames"]
            loss_sum += result["loss"]
            measure_clips += result["measure_eligible"]
            for key, values in result["accuracy"].items():
                accuracy[key] = [a + b for a, b in zip(accuracy[key], values)]
            for key, values in result["events"].items():
                events[key] = [a + b for a, b in zip(events[key], values)]
        if number % 100 == 0:
            print(f"Processed {number}/{len(test)} test recordings", file=sys.stderr, flush=True)
        if not evaluated:
            raise RuntimeError(
                f"No test recordings evaluated for language selection "
                f"'{args.language}'; skipped: {dict(skipped)}"
            )
    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "language_selection": args.language,
        "test_recordings": len(test),
        "evaluated_recordings": evaluated,
        "evaluated_by_dataset": dict(by_dataset),
        "skipped_recordings": dict(skipped), "skipped_examples": samples,
        "frames": frames, "labelled_frames": labelled,
        "mean_recording_loss": loss_sum / evaluated,
        "accuracy": {key: {"correct": c, "frames": n, "value": fraction(c, n)}
                     for key, (c, n) in accuracy.items()},
        "events": {key: {"matched": m, "predicted": p, "reference": r,
                         "precision": fraction(m, p), "recall": fraction(m, r),
                         "f1": fraction(2 * m, p + r)}
                   for key, (m, p, r) in events.items()},
        "measure_eligible_recordings": measure_clips,
        "event_tolerance_frames": 1,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    write_results_table(args.csv_output, report)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    print(f"Results table: {args.csv_output}", file=sys.stderr)
    print(text, end="")


if __name__ == "__main__":
    main()
