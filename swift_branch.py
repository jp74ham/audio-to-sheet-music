"""Swift features branch: .wav -> SwiftF0 -> per-frame features aligned to LogSTFT.

    .wav
      -> SwiftF0 (frame-level pitch / confidence / voicing, 62.5 frames/s)
      -> segment_notes (note-level pitch / start / end)
      -> resample both onto the LogSTFT frame grid (43.07 frames/s)
      -> (T, 10) array            <- extract_swift_features(), run ONCE per file
      -> SwiftProjection (1D CNN) <- the only trainable part
      -> (B, T, out_dim)          the "Swift feature sequence"

USING THIS FILE FROM THE COMMAND LINE
-------------------------------------
    python swift_branch.py [dataset_root] [--skip-existing]
        Generates the (T, 10) arrays for every .wav, exactly like
        create_logstfts.py does for LogSTFTs. Each array is saved next to its
        wav folder:
            .../wav/clip.wav
            .../wav_logstft/clip.npy     (made by create_logstfts.py)
            .../wav_swift/clip.npy       (made here)
        If the clip's LogSTFT already exists, the frame counts are compared and
        any mismatch is reported instead of being saved.

    python swift_branch.py --check path/to/clip.wav
        Runs both branches on one file and prints the shapes.

Requirements: pip install swift-f0 librosa numpy torch
Written for swift-f0 0.3.0 (SwiftF0.detect, PitchResult.confidence, Note.pitch_hz);
it also falls back to the older 0.1.x names where they differ.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import librosa
import torch
import torch.nn as nn
from swift_f0 import SwiftF0, segment_notes

# Must match the LogSTFT settings so the frame grids line up.
SR = 22050
HOP = 512
FRAME_DT = HOP / SR            # seconds between LogSTFT frames (~0.0232 s)

FEATURE_NAMES = [
    # frame-level (from SwiftF0 + RMS)
    "midi_pitch", "confidence", "voiced", "loudness", "cents_off",
    # note-level (from segment_notes, painted onto frames)
    "note_pitch", "in_note", "onset", "offset", "note_duration",
]
N_SWIFT_FEATS = len(FEATURE_NAMES)   # 10

# swift-f0 0.3.0 has no voicing flag: a frame counts as voiced when its
# confidence is at least this (the library's own default).
VOICING_THRESHOLD = 0.5

_detector = None


def _get_detector():
    global _detector
    if _detector is None:           # load the ONNX model once, reuse it
        _detector = SwiftF0()
    return _detector


def _detect(y):
    """Run SwiftF0 on a mono array at SR. 0.3.0 calls it detect(); 0.1.x
    called it detect_from_array()."""
    det = _get_detector()
    fn = getattr(det, "detect", None) or det.detect_from_array
    return fn(y, SR)


def _note_midi(nt):
    """Rounded MIDI number of a note. 0.3.0 notes carry pitch_hz; 0.1.x notes
    carried pitch_median / pitch_midi."""
    hz = getattr(nt, "pitch_hz", None) or getattr(nt, "pitch_median", None)
    if hz:
        return int(round(69.0 + 12.0 * np.log2(hz / 440.0)))
    return int(nt.pitch_midi)


def extract_swift_features(path):
    """Return a float32 array of shape (T, 10), T identical to LogSTFT's T."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    T = 1 + len(y) // HOP                       # same as librosa.stft frames
    grid = np.arange(T) * FRAME_DT              # LogSTFT frame centres (s)

    res = _detect(y)

    # --- frame-level: nearest SwiftF0 frame for each LogSTFT frame ---------
    n = len(res.timestamps)
    idx = np.round(np.interp(grid, res.timestamps, np.arange(n))).astype(int)
    idx = np.clip(idx, 0, n - 1)

    conf = res.confidence[idx].astype(np.float32)
    voiced = (conf >= VOICING_THRESHOLD).astype(np.float32)
    hz = np.maximum(res.pitch_hz[idx], 1e-6)
    midi_f = 69.0 + 12.0 * np.log2(hz / 440.0)          # fractional MIDI
    midi_f = np.where(voiced > 0, midi_f, 0.0)          # 0 when unvoiced
    cents = np.where(voiced > 0, 100.0 * (midi_f - np.round(midi_f)), 0.0)

    # Loudness on the exact LogSTFT grid (same n_fft / hop / centering).
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=1.0)
    loud = np.clip((db + 80.0) / 80.0, 0.0, 1.0)        # fixed scale -> [0, 1]

    # --- note-level: paint each note's info onto the frames it covers ------
    notes = segment_notes(res)                  # library defaults
    note_pitch = np.zeros(T, np.float32)
    in_note = np.zeros(T, np.float32)
    onset = np.zeros(T, np.float32)
    offset = np.zeros(T, np.float32)
    dur = np.zeros(T, np.float32)
    for nt in notes:
        a = min(int(round(nt.start / FRAME_DT)), T - 1)
        b = min(max(int(round(nt.end / FRAME_DT)), a + 1), T)
        note_pitch[a:b] = _note_midi(nt) / 127.0
        in_note[a:b] = 1.0
        onset[a] = 1.0
        offset[b - 1] = 1.0
        dur[a:b] = min(nt.end - nt.start, 2.0) / 2.0    # clip at 2 s -> [0, 1]

    feats = np.stack([
        midi_f / 127.0, conf, voiced, loud, cents / 50.0,
        note_pitch, in_note, onset, offset, dur,
    ], axis=1)
    return feats.astype(np.float32)                      # (T, 10)


# ---------------------------------------------------------------------------
# Saving / loading the (T, 10) arrays. Same folder convention as
# create_logstfts.py, so clips with the same file name in different folders
# can never overwrite each other.
# ---------------------------------------------------------------------------

def find_wavs(root):
    """Yield every .wav inside a folder named wav, wavs or *_wavs."""
    def raise_walk_error(error):
        raise error

    for directory, _, filenames in os.walk(root, onerror=raise_walk_error):
        name = Path(directory).name.lower()
        if name not in ("wav", "wavs") and not name.endswith("_wavs"):
            continue
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() == ".wav":
                yield Path(directory) / filename


def swift_path(wav):
    wav = Path(wav)
    return wav.parent.parent / f"{wav.parent.name}_swift" / f"{wav.stem}.npy"


def logstft_path(wav):
    wav = Path(wav)
    return wav.parent.parent / f"{wav.parent.name}_logstft" / f"{wav.stem}.npy"


def save_swift_features(wav, feats):
    """Write atomically, so a crash never leaves a half-written .npy behind."""
    out = swift_path(wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.save(f, feats, allow_pickle=False)
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def cached_swift_features(wav_path):
    """Load the saved (T, 10) array for this wav; compute and save it if missing."""
    out = swift_path(wav_path)
    if out.exists():
        return np.load(out, allow_pickle=False)
    feats = extract_swift_features(wav_path)
    save_swift_features(wav_path, feats)
    return feats


def process_file(wav, skip_existing=False):
    """Create one clip's Swift array. Returns True if created, False if skipped."""
    out = swift_path(wav)
    if out.exists():
        if not skip_existing:
            raise FileExistsError(f"Output already exists: {out}")
        arr = np.load(out, mmap_mode="r", allow_pickle=False)
        if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != N_SWIFT_FEATS:
            raise ValueError(f"Existing output has an invalid shape or dtype: {out}")
        return False

    feats = extract_swift_features(wav)

    ref = logstft_path(wav)                      # frame-count sanity check
    if ref.exists():
        n_ref = np.load(ref, mmap_mode="r", allow_pickle=False).shape[0]
        if n_ref != feats.shape[0]:
            raise ValueError(f"frame mismatch: LogSTFT has {n_ref} frames, "
                             f"Swift features have {feats.shape[0]}")
    save_swift_features(wav, feats)
    return True


def create_all(dataset_root, skip_existing=False):
    done = skipped = 0
    failed = []
    for wav in find_wavs(dataset_root):
        try:
            created = process_file(wav, skip_existing=skip_existing)
        except Exception as error:               # keep going; report at the end
            print(f"FAILED {wav}: {error}", file=sys.stderr, flush=True)
            failed.append((wav, str(error)))
            continue
        done += int(created)
        skipped += int(not created)
        if (done + skipped) % 100 == 0:
            print(f"Processed {done}, skipped {skipped}", flush=True)

    if done + skipped + len(failed) == 0:
        print(f"Error: no WAV files found in {dataset_root}", file=sys.stderr)
        return 1
    print(f"Done: processed {done}, skipped {skipped}, failed {len(failed)}", flush=True)
    if failed:
        log = Path("swift_failed.txt")
        log.write_text("\n".join(f"{w}\t{e}" for w, e in failed), encoding="utf-8")
        print(f"Failures listed in {log.resolve()}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# The trainable part
# ---------------------------------------------------------------------------

class SwiftProjection(nn.Module):
    """(B, T, 10) -> (B, T, out_dim). 1D CNN over time; T is unchanged."""

    def __init__(self, in_dim=N_SWIFT_FEATS, hidden=64, out_dim=64,
                 kernel_size=5, dropout=0.2):
        super().__init__()
        p = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size, padding=p),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, out_dim, kernel_size, padding=p),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def check_one(wav):
    """Run both branches on one wav and print shapes (a quick smoke test)."""
    from audio_branch import AudioBranch
    try:
        from data_preprocessing.logstft_numpy import wav_to_logstft
    except ImportError:
        from logstft_numpy import wav_to_logstft

    sw = torch.from_numpy(cached_swift_features(wav)).unsqueeze(0)
    au = torch.from_numpy(wav_to_logstft(wav)).unsqueeze(0)
    print("logstft:", tuple(au.shape), " swift feats:", tuple(sw.shape))  # same T

    a = AudioBranch()(au)
    s = SwiftProjection()(sw)
    print("audio seq:", tuple(a.shape), " swift seq:", tuple(s.shape))
    print("concat:", tuple(torch.cat([a, s], dim=-1).shape))


def main():
    ap = argparse.ArgumentParser(description="Generate Swift feature arrays for dataset WAV files.")
    ap.add_argument("dataset_root", nargs="?", type=Path,
                    default=Path(__file__).resolve().parent.parent / "Dataset",
                    help="directory to scan recursively (default: Dataset in the project root)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse existing arrays after checking their shape and dtype")
    ap.add_argument("--check", metavar="WAV",
                    help="run both branches on one wav and print shapes, then exit")
    args = ap.parse_args()

    if args.check:
        check_one(args.check)
        return 0
    if not args.dataset_root.is_dir():
        ap.error(f"Dataset directory not found: {args.dataset_root}")
    return create_all(args.dataset_root, args.skip_existing)


if __name__ == "__main__":
    sys.exit(main())