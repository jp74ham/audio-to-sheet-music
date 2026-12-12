import argparse
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .logstft_numpy import N_OCTAVES, BINS_PER_OCTAVE, wav_to_logstft
else:
    from logstft_numpy import N_OCTAVES, BINS_PER_OCTAVE, wav_to_logstft


def find_wavs(root: Path):
    def raise_walk_error(error):
        raise error

    for directory, _, filenames in os.walk(root, onerror=raise_walk_error):
        name = Path(directory).name.lower()
        if name not in ("wav", "wavs") and not name.endswith("_wavs"):
            continue
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() == ".wav":
                yield Path(directory) / filename


def output_path(wav: Path) -> Path:
    return wav.parent.parent / f"{wav.parent.name}_logstft" / f"{wav.stem}.npy"


def process_file(wav: Path, skip_existing: bool = False) -> bool:
    output = output_path(wav)
    if output.exists():
        if not skip_existing:
            raise FileExistsError(f"Output already exists: {output}")
        array = np.load(output, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.ndim != 2 or array.shape[1] != N_OCTAVES * BINS_PER_OCTAVE:
            raise ValueError(f"Existing output has an invalid shape or dtype: {output}")
        return False

    result = wav_to_logstft(wav)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        try:
            np.save(file, result, allow_pickle=False)
        except BaseException:
            file.close()
            output.unlink()
            raise
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LogSTFT arrays for dataset WAV files.")
    parser.add_argument(
        "dataset_root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "Dataset",
        help="directory to scan recursively (default: Dataset in the project root)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="reuse existing arrays after checking their shape and dtype",
    )
    args = parser.parse_args()
    if not args.dataset_root.is_dir():
        parser.error(f"Dataset directory not found: {args.dataset_root}")

    completed = 0
    skipped = 0
    try:
        for wav in find_wavs(args.dataset_root):
            try:
                created = process_file(wav, skip_existing=args.skip_existing)
            except Exception as error:
                raise RuntimeError(f"Failed to process {wav}: {error}") from error
            completed += int(created)
            skipped += int(not created)
            if (completed + skipped) % 100 == 0:
                print(f"Processed {completed}, skipped {skipped}", flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if completed + skipped == 0:
        print(f"Error: no WAV files found in {args.dataset_root}", file=sys.stderr)
        return 1
    print(f"Done: processed {completed}, skipped {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
