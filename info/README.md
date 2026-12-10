# audio-to-sheet-music
super fun cool project

## Generate LogSTFT features

Install NumPy and librosa, then run `python create_logstfts.py`. The script
recursively finds WAV files under `Dataset` and writes each float32 array to
an `.npy` file in a sibling folder named after the source folder plus
`_logstft` (for example, `wav_logstft` or `EN_wavs_logstft`). The arrays have
shape `(frames, 144)` and use the settings in `logstft_numpy.py`.

Pass another dataset directory as an argument if needed. To resume an
interrupted run with the same transform settings, use
`python create_logstfts.py --skip-existing`. Existing arrays are checked for
shape and dtype, but their source and transform settings are not verified.
Without that flag, existing outputs are not overwritten.
