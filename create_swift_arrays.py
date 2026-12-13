"""Create Swift feature arrays for every WAV and collect them in one folder.

    python create_swift_arrays.py path/to/Dataset
    python create_swift_arrays.py path/to/Dataset -o swift_arrays --skip-existing

Keep this file next to swift_branch.py (it uses that file's SwiftF0 code).
Requirements: pip install swift-f0 librosa numpy torch

WHICH WAVS
----------
Same rule as create_logstfts.py: every .wav inside a folder named "wav",
"wavs" or "*_wavs" (e.g. ZH_wavs), found anywhere under the dataset folder.
Pass the folder that contains singing/, violin/ and wind/.

WHERE THE RESULTS GO
--------------------
x.wav becomes x.npy. The wav folder name decides the output folder name:
    ZH_wavs -> ZH_swift_arrays      wavs -> swift_arrays      wav -> swift_arrays
and everything above it is copied, so the result looks like:

    swift_arrays/
      singing/
        Chinese/ZH_swift_arrays/x.npy
        English/EN_swift_arrays/x.npy
        ... (French, German, Italian, Japanese, Korean, Spanish)
      violin/swift_arrays/x.npy
      wind/swift_arrays/x.npy

Each array has shape (frames, 10), float32, with the same number of frames as
that clip's LogSTFT. If the clip's LogSTFT file is found next to the wav folder
(<folder>_logstft/x.npy, as made by create_logstfts.py), the frame counts are
compared and a mismatch is reported instead of saved.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from swift_branch import N_SWIFT_FEATS, extract_swift_features, find_wavs, logstft_path


def output_folder_name(wav_folder_name):
    """ZH_wavs -> ZH_swift_arrays;  wavs / wav -> swift_arrays."""
    if wav_folder_name.lower().endswith("_wavs"):
        return wav_folder_name[:-len("_wavs")] + "_swift_arrays"
    return "swift_arrays"


def output_path(wav, dataset_root, output_root):
    folder = wav.parent
    rel = folder.relative_to(dataset_root)
    if rel == Path("."):                       # dataset_root itself is the wav folder
        rel = Path(dataset_root.name)
    return output_root / rel.parent / output_folder_name(folder.name) / f"{wav.stem}.npy"


def save_atomic(out, array):
    """Write to a temporary file, then rename, so a crash leaves no half file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.save(f, array, allow_pickle=False)
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def process_file(wav, dataset_root, output_root, skip_existing=False):
    """Returns True if the array was created, False if it was skipped."""
    out = output_path(wav, dataset_root, output_root)
    if out.exists():
        if not skip_existing:
            raise FileExistsError(f"Output already exists: {out}")
        arr = np.load(out, mmap_mode="r", allow_pickle=False)
        if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != N_SWIFT_FEATS:
            raise ValueError(f"Existing output has an invalid shape or dtype: {out}")
        return False

    feats = extract_swift_features(wav)

    ref = logstft_path(wav)                    # optional frame-count check
    if ref.exists():
        n_ref = np.load(ref, mmap_mode="r", allow_pickle=False).shape[0]
        if n_ref != feats.shape[0]:
            raise ValueError(f"frame mismatch: LogSTFT has {n_ref} frames, "
                             f"Swift features have {feats.shape[0]}")
    save_atomic(out, feats)
    return True


def main():
    ap = argparse.ArgumentParser(description="Generate Swift feature arrays for dataset WAV files.")
    ap.add_argument("dataset_root", nargs="?", type=Path,
                    default=Path(__file__).resolve().parent.parent / "Dataset",
                    help="folder containing singing/, violin/, wind/ (default: Dataset in the project root)")
    ap.add_argument("-o", "--output", type=Path, default=Path("swift_arrays"),
                    help="output folder (default: swift_arrays in the current directory)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse existing arrays after checking their shape and dtype")
    args = ap.parse_args()
    if not args.dataset_root.is_dir():
        ap.error(f"Dataset directory not found: {args.dataset_root}")

    root, out_root = args.dataset_root, args.output
    print(f"Reading wavs from {root.resolve()}\nWriting arrays to {out_root.resolve()}", flush=True)

    done = skipped = 0
    failed = []
    for wav in find_wavs(root):
        try:
            created = process_file(wav, root, out_root, args.skip_existing)
        except Exception as error:              # keep going; report at the end
            print(f"FAILED {wav}: {error}", file=sys.stderr, flush=True)
            failed.append((wav, str(error)))
            continue
        done += int(created)
        skipped += int(not created)
        if (done + skipped) % 100 == 0:
            print(f"Processed {done}, skipped {skipped}", flush=True)

    if done + skipped + len(failed) == 0:
        print(f"Error: no WAV files found in {root}", file=sys.stderr)
        return 1
    print(f"Done: processed {done}, skipped {skipped}, failed {len(failed)}", flush=True)
    if failed:
        out_root.mkdir(parents=True, exist_ok=True)
        log = out_root / "failed.txt"
        log.write_text("\n".join(f"{w}\t{e}" for w, e in failed), encoding="utf-8")
        print(f"Failures listed in {log.resolve()}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())