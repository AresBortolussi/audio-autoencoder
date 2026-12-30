# Audio autoencoder

Give it a folder of short sounds and it sorts them into groups, without being told what they are.

A small neural network learns to rebuild pieces of each sound after squeezing them down to 16 numbers. Sounds with similar numbers end up together (the grouping is plain k-means). I wanted to know whether the network was worth the trouble, so I test it on sounds it has never heard and compare it with two methods that don't use one.

## Does it work?

I generate three kinds of sound: steady tones, pulsing tones and sirens. Pitch, volume and noise change at random, so none of them gives the answer away. Each run learns from 240 clips and is scored on another 120.

| Seed | Autoencoder | PCA of the same pieces | Average spectrum |
|---|---|---|---|
| 10 | 0.74 | **0.78** | 0.68 |
| 11 | 0.82 | **0.88** | 0.69 |
| 12 | **0.82** | 0.71 | 0.65 |
| 13 | **0.89** | 0.49 | 0.68 |
| 14 | **0.87** | 0.76 | 0.65 |
| Mean | **0.83** | 0.72 | 0.67 |

Guessing would score 0.33. On average the network does best, and it is steadier, but plain PCA beat it twice out of five. I picked the settings on other seeds, not on these. And they are synthetic sounds: I can't say how it would do on real recordings.

Two things matter more than the network itself. Without them it stayed around 0.4 in my first tries:

- I move every spectrogram so that its strongest band sits at the same height. Otherwise the clips simply group by pitch.
- I describe a clip by the average of its pieces and by how much they vary. The average alone can't tell a siren from a steady tone.

To try a row yourself, run `python -m audioae demo --seed 10`. It takes less than a minute on a laptop. The digits can move a little between PyTorch versions.

## Install

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

## Use your own recordings

Put WAV, FLAC or OGG files in one folder per class. The folder names are only used to keep score.

```sh
python -m audioae train    --data mine/train --run runs/mine
python -m audioae evaluate --train mine/train --test mine/test --run runs/mine
```

If pitch is what tells your sounds apart, add `--keep-pitch`. You get as many groups as there are folders.

## How it works

1. Each file is mixed to mono, resampled to 16 kHz and turned into a 64-band log-mel spectrogram. The mel filters are in [`audio.py`](src/audioae/audio.py), without an audio library behind them.
2. Volume is removed, anything more than 35 dB below the peak is dropped, and pitch is aligned.
3. The spectrogram is cut into pieces of about half a second. The network squeezes each one through three convolutions and rebuilds it with three more.
4. Training stops when the clips kept aside for validation no longer improve, and the best weights are saved.
5. k-means finds the groups on the training clips, then assigns the new ones.

`make test` checks each step, down to whether changing volume or pitch really leaves the result alone.

## Where it comes from

August 2024, Berlin. I was away for more than a month while taking an exam in machine learning and deep learning, and the first version was written there.

In 2026 I rebuilt it with the help of AI, code included. It now makes its own sounds, so anyone can repeat the test.

## Licence

The code is here to be read. To use it, copy it or build on it, [ask me first](LICENSE).
