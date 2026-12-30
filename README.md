# Audio autoencoder

Groups short audio clips without labels. A convolutional autoencoder learns to rebuild pieces of spectrogram through a 16-number bottleneck. Those numbers describe each clip, and k-means groups the clips.

The project measures the result on clips the model has never seen, next to two methods that need no neural network.

## Results

Synthetic clips in three classes: steady tones, pulsing tones and sirens. Pitch, loudness, phase and noise are random in every class. Each run trains on 240 clips and scores 120 others. Labels are used only for the score.

| Seed | Autoencoder | PCA of the same pieces | Average spectrum |
|---|---|---|---|
| 10 | 0.74 | **0.78** | 0.68 |
| 11 | 0.82 | **0.88** | 0.69 |
| 12 | **0.82** | 0.71 | 0.65 |
| 13 | **0.89** | 0.49 | 0.68 |
| 14 | **0.87** | 0.76 | 0.65 |
| Mean | **0.83** | 0.72 | 0.67 |

Accuracy after matching clusters to classes; chance is 0.33. The autoencoder is better on average and steadier, but PCA wins two runs out of five. These numbers say nothing about real recordings. The settings were chosen on other seeds.

Two choices matter more than the network. In preliminary runs without them the autoencoder scored about 0.4:

- **Pitch alignment.** Each spectrogram is shifted so that its strongest band sits at a fixed height. Otherwise the clips group by pitch.
- **Mean and deviation.** A clip is described by the average of its pieces and by how much they vary. The average alone hides movement.

Reproduce a row with `python -m audioae demo --seed 10`. It takes under a minute on a laptop CPU. Digits can change slightly between PyTorch versions.

## Install

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

## Use your own recordings

Put WAV, FLAC or OGG files in one folder per class. Folder names are used only for scoring.

```sh
python -m audioae train    --data mine/train --run runs/mine
python -m audioae evaluate --train mine/train --test mine/test --run runs/mine
```

Use `--keep-pitch` when pitch is what tells the classes apart. The number of groups equals the number of folders.

## How it works

1. **Audio** is mixed to mono, resampled to 16 kHz and turned into a 64-band log-mel spectrogram. The mel filters are written out in [`audio.py`](src/audioae/audio.py).
2. **Normalization** removes loudness, keeps the loudest 35 dB and aligns pitch.
3. **Pieces** of 32 frames, about half a second, feed the network: three strided convolutions, 16 numbers, three transposed convolutions.
4. **Training** minimizes the squared reconstruction error with Adam. Validation clips are kept apart whole, training stops when they stop improving, and the best weights are saved.
5. **Grouping** fits k-means on the training clips and assigns the held-out ones.

`make test` checks each step, including aliasing in the resampler, invariance to loudness and pitch, and a small run from audio files to scores.

## License

MIT, see [LICENSE](LICENSE).
