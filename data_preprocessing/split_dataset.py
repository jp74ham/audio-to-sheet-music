import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import re
import sys


SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Recording:
    dataset: str
    piece_id: str
    wav: Path
    logstft: Path
    musicxml: Path
    metadata: Path | None = None


def title_key(title: str) -> str:
    key = "".join(char for char in title.casefold() if char.isalnum())
    if not key:
        raise ValueError(f"Cannot identify a piece from title: {title!r}")
    return f"song:{key}"


def wav_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"WAV directory not found: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".wav")


def collect_recordings(root: Path) -> list[Recording]:
    recordings = []
    singing = root / "singing"
    if not singing.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {singing}")
    languages = sorted(path for path in singing.iterdir() if path.is_dir())
    if not languages:
        raise ValueError(f"No singing language folders found in {singing}")
    for language in languages:
        wav_dirs = sorted(path for path in language.iterdir() if path.is_dir() and path.name.endswith("_wavs"))
        if len(wav_dirs) != 1:
            raise ValueError(f"Expected one *_wavs folder in {language}, found {len(wav_dirs)}")
        wav_dir = wav_dirs[0]
        score_dir = language / f"{wav_dir.name[:-5]}_musicxml"
        feature_dir = language / f"{wav_dir.name}_logstft"
        for wav in wav_files(wav_dir):
            parts = wav.stem.split("_")
            if len(parts) != 5 or not parts[0].isdigit():
                raise ValueError(f"Unrecognized singing filename: {wav}")
            recordings.append(Recording(
                "singing", title_key(parts[3]), wav, feature_dir / f"{wav.stem}.npy",
                score_dir / f"{wav.stem}.musicxml",
            ))

    violin = root / "violin"
    for wav in wav_files(violin / "wav"):
        match = re.fullmatch(r"(\d+)_VN_(dry|hall|studio)", wav.stem, re.IGNORECASE)
        if not match:
            raise ValueError(f"Unrecognized violin filename: {wav}")
        number = match.group(1)
        recordings.append(Recording(
            "violin", f"violin:{number}", wav, violin / "wav_logstft" / f"{wav.stem}.npy",
            violin / "musicxml" / f"{number}_VN.musicxml",
        ))

    wind = root / "wind"
    metadata = wind / "metadata_tracks_with_comments.csv"
    with metadata.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"song_id", "path_audio"}.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {metadata}")
        metadata_rows = list(reader)
    wind_songs = {row["song_id"] for row in metadata_rows}
    original_dir = wind / "musicxml_original"
    adjusted_stems = {
        f"{row['song_id']}_{Path(row['path_audio']).stem}"
        for row in metadata_rows
    }
    for wav in wav_files(wind / "wav"):
        match = re.fullmatch(r"(.+)_(\d+)_(.+)", wav.stem)
        if not match or match.group(1) not in wind_songs:
            raise ValueError(f"Cannot match wind recording to a metadata song_id: {wav}")
        song_id = match.group(1)
        if "_" not in song_id:
            raise ValueError(f"Cannot identify wind song title: {song_id}")
        title = song_id.split("_", 1)[1]
        score = wind / "musicxml" / f"{wav.stem}.musicxml"
        if wav.stem in adjusted_stems and original_dir.exists():
            score = wind / "musicxml" / f"{wav.stem}_adjusted.musicxml"
        recordings.append(Recording(
            "wind", title_key(title), wav, wind / "wav_logstft" / f"{wav.stem}.npy",
            score, metadata,
        ))

    errors = []
    for dataset in ("singing", "violin", "wind"):
        if not any(record.dataset == dataset for record in recordings):
            errors.append(f"No WAV files found in {root / dataset}")
    for record in recordings:
        for kind, path in (("MusicXML", record.musicxml), ("LogSTFT", record.logstft)):
            if not path.is_file():
                errors.append(f"Missing {kind} for {record.wav}: {path}")
    if errors:
        raise ValueError("\n".join(errors))
    return recordings


def assign_splits(recordings: list[Recording], seed: int) -> dict[str, str]:
    assignments = {}
    rng = random.Random(seed)
    for dataset in ("violin", "wind", "singing"):
        pieces = sorted({record.piece_id for record in recordings if record.dataset == dataset})
        if len(pieces) < 3:
            raise ValueError(f"Need at least three distinct {dataset} pieces for three splits")
        validation = max(1, round(len(pieces) * 0.1))
        test = max(1, round(len(pieces) * 0.1))
        targets = {"train": len(pieces) - validation - test, "validation": validation, "test": test}
        remaining = {
            split: targets[split] - sum(assignments.get(piece) == split for piece in pieces)
            for split in SPLITS
        }
        if any(count < 0 for count in remaining.values()):
            raise ValueError(f"Shared pieces prevent the requested {dataset} split proportions")
        unassigned = [piece for piece in pieces if piece not in assignments]
        rng.shuffle(unassigned)
        for split in SPLITS:
            for piece in unassigned[:remaining[split]]:
                assignments[piece] = split
            unassigned = unassigned[remaining[split]:]
        if unassigned:
            raise ValueError(f"Could not assign all {dataset} pieces")
    return assignments


def holdout_english(recordings: list[Recording], assignments: dict[str, str]) -> dict[str, str]:
    pieces = {
        record.piece_id for record in recordings
        if record.dataset == "singing" and record.wav.parent.parent.name.casefold() == "english"
    }
    if not pieces:
        raise ValueError("No English singing pieces found for the test holdout")
    return {piece: "test" if piece in pieces else split for piece, split in assignments.items()}


def write_manifest(root: Path, output: Path, recordings: list[Recording], assignments: dict[str, str]) -> None:
    fields = ("split", "dataset", "piece_id", "wav", "logstft", "musicxml", "metadata")
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in recordings:
            writer.writerow({
                "split": assignments[record.piece_id],
                "dataset": record.dataset,
                "piece_id": record.piece_id,
                "wav": str(record.wav.relative_to(root)),
                "logstft": str(record.logstft.relative_to(root)),
                "musicxml": str(record.musicxml.relative_to(root)),
                "metadata": str(record.metadata.relative_to(root)) if record.metadata else "",
            })


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a piece-grouped train/validation/test manifest.")
    parser.add_argument("dataset_root", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent / "Dataset")
    parser.add_argument("--output", type=Path, help="output CSV path (default: Dataset/splits.csv)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--english-test", action="store_true",
                        help="move English singing pieces and all recordings of those pieces to test")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    output = args.output if args.output is not None else root / "splits.csv"
    try:
        recordings = collect_recordings(root)
        assignments = assign_splits(recordings, args.seed)
        if args.english_test:
            assignments = holdout_english(recordings, assignments)
        write_manifest(root, output, recordings, assignments)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for dataset in ("singing", "violin", "wind"):
        for split in SPLITS:
            subset = [record for record in recordings if record.dataset == dataset and assignments[record.piece_id] == split]
            print(f"{dataset} {split}: {len({record.piece_id for record in subset})} pieces, {len(subset)} recordings")
    print(f"Manifest: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
