
from pathlib import Path
from collections import Counter
import csv

import numpy as np

from vocab import DUR_CLASSES, dur_classes

# --------------------------------------------------
# Paths
# --------------------------------------------------

DATASET_DIR = Path("Dataset")
TARGET_DIR = DATASET_DIR / "targets"
SPLITS_FILE = DATASET_DIR / "splits.csv"

# --------------------------------------------------
# Read training recordings from splits.csv
# --------------------------------------------------

train_stems = set()

with open(SPLITS_FILE, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["split"].strip().lower() != "train":
            continue

        wav_path = Path(row["wav"].replace("\\", "/"))
        train_stems.add(wav_path.stem)

print(f"Training recordings in splits.csv: {len(train_stems):,}")

# --------------------------------------------------
# Index all target files by filename stem
# --------------------------------------------------

target_index = {}

for path in TARGET_DIR.rglob("*.npz"):
    target_index.setdefault(path.stem, []).append(path)

# Find matching training targets
selected_targets = []
missing = []
ambiguous = []

for stem in sorted(train_stems):

    matches = target_index.get(stem, [])

    if len(matches) == 0:
        missing.append(stem)

    elif len(matches) > 1:
        ambiguous.append((stem, matches))

    else:
        selected_targets.append(matches[0])

print(f"Matched training targets: {len(selected_targets):,}")
print(f"Missing targets: {len(missing):,}")
print(f"Ambiguous targets: {len(ambiguous):,}")

if missing:
    print("\nFirst 10 missing targets:")
    for stem in missing[:10]:
        print(" ", stem)

if ambiguous:
    print("\nFirst 10 ambiguous targets:")
    for stem, paths in ambiguous[:10]:
        print(f"  {stem}:")
        for path in paths:
            print(f"    {path}")

if ambiguous:
    raise RuntimeError(
        "Some recording names match multiple target files. "
        "Resolve these before calculating the statistics."
    )

# --------------------------------------------------
# Calculate duration statistics
# --------------------------------------------------

frame_counts = Counter()
note_counts = Counter()

total_note_frames = 0
valid_note_frames = 0
ignored_note_frames = 0

total_notes = 0
valid_notes = 0
ignored_notes = 0

files_processed = 0

for path in selected_targets:

    with np.load(path) as z:

        state = z["state"]
        duration = z["dur"]

        # State == 1 identifies note frames
        note_mask = state == 1

        if not note_mask.any():
            continue

        files_processed += 1

        # Convert durations into the model's duration classes
        classes = dur_classes(duration[note_mask])

        # ------------------------------------------
        # Option B: Frame-level coverage
        # ------------------------------------------

        total_note_frames += len(classes)

        valid_mask = classes >= 0

        valid_note_frames += np.count_nonzero(valid_mask)
        ignored_note_frames += np.count_nonzero(~valid_mask)

        # ------------------------------------------
        # Option A: Frame-level distribution
        # ------------------------------------------

        frame_counts.update(classes[valid_mask].tolist())

        # ------------------------------------------
        # Note-level distribution
        # ------------------------------------------

        onset_mask = (z["onset"] > 0) & note_mask
        note_classes = dur_classes(duration[onset_mask])

        total_notes += len(note_classes)

        valid_note_classes = note_classes[note_classes >= 0]

        valid_notes += len(valid_note_classes)
        ignored_notes += np.count_nonzero(note_classes < 0)

        note_counts.update(valid_note_classes.tolist())


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== OPTION A: DURATION DISTRIBUTION ==========")

print("\nPer-note distribution:")

for i, duration in enumerate(DUR_CLASSES):

    count = note_counts[i]
    percentage = 100 * count / valid_notes if valid_notes else 0

    print(
        f"Class {i:2d} | "
        f"{duration:6.3f} beats | "
        f"{count:8,d} notes | "
        f"{percentage:6.2f}%"
    )

print("\nPer-frame distribution:")

for i, duration in enumerate(DUR_CLASSES):

    count = frame_counts[i]
    percentage = (
        100 * count / valid_note_frames
        if valid_note_frames else 0
    )

    print(
        f"Class {i:2d} | "
        f"{duration:6.3f} beats | "
        f"{count:8,d} frames | "
        f"{percentage:6.2f}%"
    )


print("\n========== OPTION B: DURATION COVERAGE ==========")

print("\nPer-frame coverage:")
print(f"Total note frames:   {total_note_frames:,}")
print(f"Valid note frames:   {valid_note_frames:,}")
print(f"Ignored note frames: {ignored_note_frames:,}")

if total_note_frames:
    print(f"Valid:   {100 * valid_note_frames / total_note_frames:.2f}%")
    print(f"Ignored: {100 * ignored_note_frames / total_note_frames:.2f}%")

print("\nPer-note coverage:")
print(f"Total notes:   {total_notes:,}")
print(f"Valid notes:   {valid_notes:,}")
print(f"Ignored notes: {ignored_notes:,}")

if total_notes:
    print(f"Valid:   {100 * valid_notes / total_notes:.2f}%")
    print(f"Ignored: {100 * ignored_notes / total_notes:.2f}%")

print(f"\nTarget files processed: {files_processed:,}")
