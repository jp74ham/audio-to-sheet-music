"""LogSTFT without madmom

WHAT THIS FILE DOES
-------------------
Turns a .wav file into a "picture" (a 2D array) that a CNN can read.
The picture has time along one axis and 144 pitch rows along the other
(24 rows per octave, 6 octaves, starting at the note C2).

THE PIPELINE (see wav_to_logstft near the bottom)
-------------------------------------------------
  .wav file
    -> load, make mono, resample to 22,050 Hz
    -> STFT: cut into short overlapping windows, Fourier transform each one
    -> magnitude: keep only the strength of each frequency
    -> log-spaced filter bank: regroup evenly spaced frequency rows into
       144 rows spaced by musical pitch
    -> log1p: squash loud values so peaks don't swamp quiet ones
    -> standardize: shift/scale values to a consistent range
    -> result: array of shape (frames, 144)

ABOUT THE FILTER BANK
---------------------
This is my own numpy re-implementation of the IDEA behind madmom's
LogarithmicFilterbank (triangular filters on the FFT-bin grid, log-spaced
centres, each filter scaled to sum to 1). It is NOT a copy of madmom's code,
so small differences are possible, especially in the lowest rows.

Requirements: pip install numpy librosa
"""
import numpy as np
import librosa

# ---------------------------------------------------------------------------
# SETTINGS (follow the 2020 Roman et al. paper). Change them for every file
# or for none: all your data must go through the SAME settings.
# ---------------------------------------------------------------------------
SR = 22050              # every file is converted to 22,050 samples per second,
                        # whatever its original rate (44.1k, 48k, ...). Do NOT
                        # edit this per file: the filter bank below assumes it.
N_FFT = 2048            # window length in samples (~0.093 s at 22,050 Hz)
HOP = 512               # a new window starts every 512 samples (~0.023 s)
FMIN = librosa.note_to_hz("C2")   # lowest filter centre: C2, about 65.41 Hz
N_OCTAVES = 6           # how many octaves above C2 the filter bank covers
BINS_PER_OCTAVE = 24    # filter rows per octave (paper: 24; the 2019 repo
                        # configs used 48). 6 octaves x 24 = 144 rows total.


def log_filterbank(sr=SR, n_fft=N_FFT, fmin=FMIN, n_octaves=N_OCTAVES,
                   bins_per_octave=BINS_PER_OCTAVE, norm=True):
    """Build the filter-bank matrix. Needs no audio; runs once at import time.

    Returns a matrix of shape (n_fft // 2, n_octaves * bins_per_octave),
    i.e. (1024, 144). Each COLUMN is one triangular filter: it holds the
    weights saying how much each of the 1,024 evenly spaced FFT frequency
    bins contributes to ONE output row. Multiplying a spectrogram by this
    matrix regroups its rows from 1,024 evenly spaced ones into 144
    pitch-spaced ones.
    """
    # The FFT gives n_fft // 2 + 1 = 1025 frequency bins. Like madmom, we drop
    # the very last one (the Nyquist bin, exactly half the sample rate), which
    # leaves 1024. This is why the shapes below say 1024, not 1025.
    n_bins = n_fft // 2

    # Distance in Hz between neighbouring FFT bins: 22050 / 2048 ~ 10.77 Hz.
    bin_hz = sr / n_fft

    # Total number of output rows: 6 octaves x 24 = 144.
    n_rows = n_octaves * bins_per_octave

    # Log-spaced centre frequencies. Each is 2**(1/24) times the previous one,
    # so every 24 steps the frequency exactly doubles (one octave). Row j is
    # centred on fmin * 2**(j/24). arange starts at -1 and ends one past the
    # last row so each row also has a "previous" and "next" centre; its
    # triangle will run from the previous centre to the next centre.
    centres_hz = fmin * 2.0 ** (np.arange(-1, n_rows + 1) / bins_per_octave)

    # Convert each centre frequency from Hz to the nearest FFT bin NUMBER
    # (round to the closest bin), and keep it inside the valid range 0..1023.
    # Because bins are ~10.77 Hz apart, several low-pitch centres (which are
    # only ~2-3 Hz apart near C2) land on the SAME bin.
    cb = np.clip(np.round(centres_hz / bin_hz).astype(int), 0, n_bins - 1)

    # Start with an all-zero matrix: 1024 FFT bins (rows) x 144 filters (cols).
    fb = np.zeros((n_bins, n_rows), dtype=np.float32)

    # Fill in one triangle per output row j.
    for j in range(n_rows):
        # Triangle corners, as FFT bin numbers: it starts at the previous
        # row's centre, peaks at this row's centre, and ends at the next
        # row's centre. (cb is shifted by one because of the extra entry at
        # the front, hence j, j+1, j+2.)
        start, centre, stop = cb[j], cb[j + 1], cb[j + 2]

        if stop - start < 2:
            # The triangle is narrower than one FFT bin (happens at low
            # pitches), so there is nothing to draw a slope on. Use that single
            # bin with full weight. Several neighbouring low rows can end up
            # copying the same bin; that is expected.
            fb[start, j] = 1.0
        else:
            # Rising edge: weight goes from 0 at `start` up towards 1 at
            # `centre`. max(..., 1) avoids dividing by zero.
            for b in range(start, centre):
                fb[b, j] = (b - start) / max(centre - start, 1)
            # Falling edge: weight goes from 1 at `centre` down towards 0 at
            # `stop`.
            for b in range(centre, stop):
                fb[b, j] = (stop - b) / max(stop - centre, 1)

        if norm and fb[:, j].sum() > 0:
            # Area normalization: scale this triangle so its weights add up
            # to 1. Then each output value is a weighted AVERAGE of nearby
            # FFT bins, so wide high-pitch filters don't read louder than
            # narrow low-pitch ones just because they add up more bins.
            fb[:, j] /= fb[:, j].sum()
    return fb


# Build the filter bank once, when this file is imported, and reuse it for
# every audio file. Shape: (1024, 144).
_FB = log_filterbank()


def wav_to_logstft(path, normalize=True):
    """Convert one .wav file into a LogSTFT array.

    Input : path to a .wav file (any sample rate, mono or stereo).
    Output: float32 array of shape (frames, 144), same layout as the
            original repo's loader. Transpose (.T) if your model expects
            (144, frames), and add a channel dimension for a 2D CNN.
    """
    # STEP 1. Load the audio.
    #  - sr=SR   : resample to 22,050 Hz. This is how 44.1 kHz and 48 kHz files
    #              are handled: after this line they look identical to the rest
    #              of the code.
    #  - mono=True: average stereo channels into one.
    # y is a 1D array: one number per audio sample (loudness at that instant).
    y, _ = librosa.load(path, sr=SR, mono=True)           # resample + mono

    # STEP 2 + 3. STFT, then magnitude.
    #  - librosa.stft cuts y into overlapping windows of N_FFT samples (a new
    #    one every HOP samples), multiplies each by a Hamming window (smooths
    #    the edges), and runs a Fourier transform on each.
    #    Result: complex numbers, shape (1025, frames), rows = evenly spaced
    #    frequencies from 0 to 11,025 Hz, columns = time.
    #  - np.abs keeps only the strength of each frequency and discards the
    #    phase (timing offset). This is the "magnitude spectrogram".
    mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hamming"))

    # Drop the last (Nyquist) row so the shape matches the filter bank:
    # (1025, frames) -> (1024, frames).
    mag = mag[: N_FFT // 2]                                # drop Nyquist row

    # STEP 4. Apply the log-spaced filter bank.
    # mag.T is (frames, 1024); _FB is (1024, 144). The matrix product is
    # (frames, 144): for every time frame, 144 weighted averages of FFT bins,
    # one per pitch row. This single line is the "Log" in LogSTFT.
    spect = mag.T @ _FB                                    # (T, 1024) @ (1024, 144)

    # STEP 5a. log1p(x) = log(1 + x). Compresses large values so a few very
    # loud peaks don't dominate, while keeping silence at 0 (the +1 avoids
    # log(0)). The paper doesn't mention this step but the 2019 repo applies
    # it to every input type.
    spect = np.log1p(spect)

    # STEP 5b. Standardize: subtract the mean and divide by the standard
    # deviation, so values for this file are centred on 0 with a spread of ~1.
    # The tiny 1e-8 prevents dividing by zero on an all-silent file.
    # This is per-file; the repo does the same.
    if normalize:
        spect = (spect - spect.mean()) / (spect.std() + 1e-8)

    # Return as float32 (what PyTorch models expect). Shape: (frames, 144).
    return spect.astype(np.float32)


if __name__ == "__main__":
    # Quick self-check that needs no audio file:
    # should print (1024, 144).
    print("filterbank:", _FB.shape)   # (1024, 144)

    # Optional check against madmom (if you manage to install it). Uncomment
    # to compare this file's matrix with madmom's own filter bank; the
    # maximum difference printed shows how closely they agree.
    #   import madmom
    #   f = madmom.audio.stft.fft_frequencies(N_FFT // 2, SR)
    #   ref = madmom.audio.filters.LogarithmicFilterbank(
    #       f, unique_filters=False, norm_filters=True,
    #       num_bands=BINS_PER_OCTAVE, fmin=FMIN, fmax=FMIN * 2**N_OCTAVES)
    #   print(np.asarray(ref).shape, np.abs(np.asarray(ref) - _FB[:, :ref.shape[1]]).max())