import argparse
import os
from pathlib import Path
import sys
import wave


DATASETS = ("singing", "violin", "wind")


def dataset_duration(directory: Path) -> tuple[int, float]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    def raise_walk_error(error: OSError) -> None:
        raise error

    count = 0
    seconds = 0.0
    for root, _, files in os.walk(directory, onerror=raise_walk_error):
        for name in files:
            if Path(name).suffix.lower() != ".wav":
                continue
            path = Path(root) / name
            try:
                with wave.open(str(path), "rb") as audio:
                    seconds += audio.getnframes() / audio.getframerate()
            except (OSError, EOFError, wave.Error) as error:
                raise ValueError(f"Cannot read WAV file {path}: {error}") from error
            count += 1
    return count, seconds


def format_duration(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Total WAV duration for each dataset.")
    parser.add_argument(
        "dataset_root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "Dataset",
        help="directory containing singing, violin, and wind (default: Dataset in the project root)",
    )
    args = parser.parse_args()

    try:
        for name in DATASETS:
            count, seconds = dataset_duration(args.dataset_root / name)
            print(f"{name}: {format_duration(seconds)} ({count} WAV files)")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
