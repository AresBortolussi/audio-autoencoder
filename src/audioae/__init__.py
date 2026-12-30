"""Audio autoencoder: learn embeddings from mel-spectrograms, then cluster them."""

from .cluster import ClusterResult, cluster
from .config import Config
from .embed import embed_dir
from .model import ConvAutoencoder
from .train import History, train

__all__ = [
    "Config", "ConvAutoencoder", "History", "train", "embed_dir",
    "cluster", "ClusterResult",
]
