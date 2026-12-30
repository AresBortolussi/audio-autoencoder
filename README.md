# audioae — audio autoencoder + clustering

Unsupervised grouping of audio clips. A convolutional autoencoder learns a
compact representation of log-mel spectrogram fragments; each clip is embedded
as the mean of its fragment latents; k-means then groups the clips. When
labels are available they are used only to *score* the clustering (they never
touch training), so the method applies to unlabelled collections too.

The pipeline is self-contained: with no data of your own, a synthetic
generator produces a separable 3-class set so every command runs out of the
box.

## Method

1. **Features** — `load WAV → log-mel spectrogram → fixed-length fragments`
   (`audio.py`). Mel filterbank and STFT are implemented on top of `torch`/
   `numpy`, with no `torchaudio` dependency.
2. **Model** — a symmetric conv autoencoder: three stride-2 encoder blocks →
   linear bottleneck (`latent_dim`) → three transpose-conv decoder blocks,
   output cropped back to the input size (`model.py`). Trained with MSE
   reconstruction loss.
3. **Training** — Adam, per-clip train/validation split (no fragment leakage),
   early stopping on validation loss, best-epoch checkpoint and resumable
   feature stats (`train.py`).
4. **Embedding** — average the fragment latents per clip (`embed.py`).
5. **Clustering** — k-means on clip embeddings, scored against labels with
   Hungarian-matched accuracy, ARI and NMI (`cluster.py`).

## Install

```bash
pip install -r requirements.txt        # or: make dev  (editable + test deps)
```

CPU is enough. For a CUDA build, install the matching `torch` wheel first.

## Quick start

```bash
# end-to-end on synthetic data (generate → train → cluster)
python -m audioae demo

# or step by step
python -m audioae synth data --classes 3 --per-class 40
python -m audioae train --data data --run runs/exp1 --epochs 40
python -m audioae cluster --data data --run runs/exp1
```

On the synthetic set the clustering recovers the three classes essentially
perfectly (accuracy / ARI / NMI ≈ 1.0).

## Using your own audio

Arrange clips as one subfolder per class (labels are the folder names, used
for scoring only):

```
mydata/
  speech/   *.wav
  music/    *.wav
  noise/    *.wav
```

```bash
python -m audioae train   --data mydata --run runs/mine --epochs 60
python -m audioae cluster --data mydata --run runs/mine
```

Classes need not be balanced; `k` defaults to the number of folders and can be
overridden in code. For a truly unlabelled set, put everything under a single
folder — training and embedding still work; only the label-based scores become
meaningless.

## Configuration

All knobs live in `Config` (`config.py`): sample rate, FFT/hop, mel bands,
fragment length, latent dim, channel width, epochs, batch size, learning rate,
validation fraction, patience, seed. The active config is saved next to each
run as `config.json`.

## Tests

```bash
make test      # pytest: feature shapes, autoencoder round-trip, end-to-end recovery
```

## Layout

```
src/audioae/
  config.py      hyperparameters (dataclass, JSON (de)serialisable)
  audio.py       WAV loading, mel filterbank, log-mel, fragmentation
  model.py       ConvAutoencoder (encode / decode / forward)
  data.py        dataset indexing, per-clip split, fragment dataset
  synthetic.py   self-contained synthetic dataset generator
  train.py       training loop, early stopping, checkpoints
  embed.py       per-clip embeddings from a trained model
  cluster.py     k-means + Hungarian-matched metrics
  __main__.py    CLI: synth / train / cluster / demo
tests/           pytest suite
```

## License

MIT — see [LICENSE](LICENSE).
