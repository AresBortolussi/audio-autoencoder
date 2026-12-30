"""Group clips with k-means and score the groups on clips never seen before."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from .data import Clip
from .embed import pool


@dataclass
class ClusterResult:
    accuracy: float            # after the best one-to-one cluster/label matching
    ari: float                 # adjusted Rand index
    nmi: float                 # normalized mutual information
    assignments: np.ndarray    # cluster of each held-out clip


def cluster(train: np.ndarray, test: np.ndarray, labels: np.ndarray,
            k: int | None = None, seed: int = 0) -> ClusterResult:
    """Fit on ``train`` without labels; score the clusters given to ``test``."""
    classes, index = np.unique(labels, return_inverse=True)
    k = k or len(classes)
    scaler = StandardScaler().fit(train)
    means = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(scaler.transform(train))
    assignments = means.predict(scaler.transform(test))
    counts = np.zeros((k, len(classes)), dtype=int)
    np.add.at(counts, (assignments, index), 1)
    rows, columns = linear_sum_assignment(-counts)
    return ClusterResult(
        accuracy=float(counts[rows, columns].sum() / len(labels)),
        ari=float(adjusted_rand_score(labels, assignments)),
        nmi=float(normalized_mutual_info_score(labels, assignments)),
        assignments=assignments,
    )


def baselines(train: list[Clip], test: list[Clip], size: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Descriptions that need no neural network, from the same fragments."""
    def flat(clip: Clip) -> np.ndarray:
        return clip.frags.reshape(len(clip.frags), -1)

    everything = np.concatenate([flat(clip) for clip in train])
    pca = PCA(min(size, *everything.shape), random_state=0).fit(everything)
    return {
        "PCA of the fragments": tuple(np.stack([pool(pca.transform(flat(c))) for c in part]) for part in (train, test)),
        "average spectrum": tuple(np.stack([c.frags.mean(axis=(0, 1, 3)) for c in part]) for part in (train, test)),
    }
