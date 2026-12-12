"""Swift features branch: .wav -> SwiftF0 -> per-frame features aligned to LogSTFT.

    .wav
      -> SwiftF0 (frame-level pitch / confidence / voicing, 62.5 frames/s)
      -> segment_notes (note-level pitch / start / end)
      -> resample both onto the LogSTFT frame grid (43.07 frames/s)
      -> (T, 10) array            <- extract_swift_features(), run ONCE per file
      -> SwiftProjection (1D CNN) <- the only trainable part
      -> (B, T, out_dim)          the "Swift feature sequence"

Requirements: pip install swift-f0 librosa numpy torch
"""
import os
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

_detector = None


def _get_detector():
    global _detector
    if _detector is None:           # load the ONNX model once, reuse it
        _detector = SwiftF0(confidence_threshold=0.9)
    return _detector


def extract_swift_features(path):
    """Return a float32 array of shape (T, 10), T identical to LogSTFT's T."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    T = 1 + len(y) // HOP                       # same as librosa.stft frames
    grid = np.arange(T) * FRAME_DT              # LogSTFT frame centres (s)

    res = _get_detector().detect_from_array(y, SR)

    # --- frame-level: nearest SwiftF0 frame for each LogSTFT frame ---------
    n = len(res.timestamps)
    idx = np.round(np.interp(grid, res.timestamps, np.arange(n))).astype(int)
    idx = np.clip(idx, 0, n - 1)

    voiced = res.voicing[idx].astype(np.float32)
    conf = res.confidence[idx].astype(np.float32)
    hz = np.maximum(res.pitch_hz[idx], 1e-6)
    midi_f = 69.0 + 12.0 * np.log2(hz / 440.0)          # fractional MIDI
    midi_f = np.where(voiced > 0, midi_f, 0.0)          # 0 when unvoiced
    cents = np.where(voiced > 0, 100.0 * (midi_f - np.round(midi_f)), 0.0)

    # Loudness on the exact LogSTFT grid (same n_fft / hop / centering).
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    db = librosa.amplitude_to_db(rms, ref=1.0)
    loud = np.clip((db + 80.0) / 80.0, 0.0, 1.0)        # fixed scale -> [0, 1]

    # --- note-level: paint each note's info onto the frames it covers ------
    notes = segment_notes(res, split_semitone_threshold=0.8,
                          min_note_duration=0.05)
    note_pitch = np.zeros(T, np.float32)
    in_note = np.zeros(T, np.float32)
    onset = np.zeros(T, np.float32)
    offset = np.zeros(T, np.float32)
    dur = np.zeros(T, np.float32)
    for nt in notes:
        a = min(int(round(nt.start / FRAME_DT)), T - 1)
        b = min(max(int(round(nt.end / FRAME_DT)), a + 1), T)
        note_pitch[a:b] = nt.pitch_midi / 127.0
        in_note[a:b] = 1.0
        onset[a] = 1.0
        offset[b - 1] = 1.0
        dur[a:b] = min(nt.end - nt.start, 2.0) / 2.0    # clip at 2 s -> [0, 1]

    feats = np.stack([
        midi_f / 127.0, conf, voiced, loud, cents / 50.0,
        note_pitch, in_note, onset, offset, dur,
    ], axis=1)
    return feats.astype(np.float32)                      # (T, 10)


def cached_swift_features(wav_path, cache_dir="cache_swift"):
    """Run SwiftF0 once per file and reuse the saved result every epoch."""
    os.makedirs(cache_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(wav_path))[0] + ".npy"
    out = os.path.join(cache_dir, name)
    if os.path.exists(out):
        return np.load(out)
    feats = extract_swift_features(wav_path)
    np.save(out, feats)
    return feats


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


if __name__ == "__main__":
    import sys
    from audio_branch import AudioBranch
    from data_preprocessing.logstft_numpy import wav_to_logstft

    wav = sys.argv[1]
    sw = torch.from_numpy(cached_swift_features(wav)).unsqueeze(0)
    au = torch.from_numpy(wav_to_logstft(wav)).unsqueeze(0)
    print("logstft:", au.shape, " swift feats:", sw.shape)   # same T

    a = AudioBranch()(au)
    s = SwiftProjection()(sw)
    print("audio seq:", a.shape, " swift seq:", s.shape)
    print("concat:", torch.cat([a, s], dim=-1).shape)