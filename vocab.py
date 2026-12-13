"""Class vocabularies shared by dataset.py, model.py and train.py.

Chosen from your vocab.json (10,547 recordings, about 194,000 notes):

PITCH      MIDI 36..96 (C2..C7), 61 classes. Your scores run from 39 to 95; one
           note has pitch 0 (bad data) and is ignored.
NOTE VALUE The durations in your note_events contain rounding noise (for
           example 125001/250000 is really 1/2, and 999993/1000000 is 1), so
           each duration is SNAPPED to the nearest value below if it is within
           0.02 beats. Anything farther away (about 1/6, 2/7, odd tuplets,
           very long notes) gets no class and is skipped by the loss.
ACCIDENTAL The written alteration: flat (-1), natural (0), sharp (+1). A
           double sharp (+2) occurs 9 times and is skipped. Note that 40% of
           your notes are sharps and only 0.6% are flats, so this head mostly
           learns "black key = sharp".
"""
import numpy as np

MIDI_MIN, MIDI_MAX = 36, 96
N_PITCH = MIDI_MAX - MIDI_MIN + 1

DUR_CLASSES = (1 / 8, 1 / 4, 1 / 3, 1 / 2, 3 / 4, 1, 5 / 4, 3 / 2, 7 / 4, 2,
               9 / 4, 5 / 2, 11 / 4, 3, 13 / 4, 7 / 2, 15 / 4, 4)
N_DUR = len(DUR_CLASSES)
DUR_TOL = 0.02

ALTERS = (-1, 0, 1)
N_ALTER = len(ALTERS)
NO_ALTER = 100            # value stored by build_targets.py for "no label"


def pitch_classes(midi):
    """MIDI numbers -> class 0..N_PITCH-1, or -1 if outside the range."""
    midi = np.asarray(midi)
    c = midi.astype(np.int32) - MIDI_MIN
    return np.where((midi >= MIDI_MIN) & (midi <= MIDI_MAX), c, -1).astype(np.int16)


def dur_classes(dur):
    """Durations in beats -> class 0..N_DUR-1 (snapped), or -1 if not close to any."""
    d = np.asarray(dur, dtype=np.float32)
    grid = np.array(DUR_CLASSES, dtype=np.float32)
    diff = np.abs(d[..., None] - grid)
    ok = (diff.min(-1) <= DUR_TOL) & (d > 0)
    return np.where(ok, diff.argmin(-1), -1).astype(np.int8)


def alter_classes(alter):
    """Written alteration (-1, 0, +1) -> class 0, 1, 2; anything else -> -1."""
    a = np.asarray(alter)
    out = np.full(a.shape, -1, np.int8)
    out[a == -1], out[a == 0], out[a == 1] = 0, 1, 2
    return out