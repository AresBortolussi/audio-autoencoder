"""Cluster clip embeddings with k-means and score them against the labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


@dataclass
class ClusterResult:
    accuracy: float            # after best cluster->label matching
    ari: float                 # adjusted Rand index
    nmi: float                 # normalized mutual information
    assignments: np.ndarray    # cluster id per clip
    mapping: dict              # cluster id -> matched label


def _match_accuracy(labels: np.ndarray, clusters: np.ndarray, k: int):
    """Best cluster->label assignment (Hungarian) and the resulting accuracy."""
    cost = np.zeros((k, k), dtype=np.int64)
    for lab, clu in zip(labels, clusters):
        cost[clu, lab] += 1
    rows, cols = linear_sum_assignment(-cost)
    mapping = {int(r): int(c) for r, c in zip(rows, cols)}
    correct = sum(cost[r, c] for r, c in zip(rows, cols))
    return correct / len(labels), mapping


def cluster(embeddings: np.ndarray, labels: np.ndarray,
            k: int | None = None, seed: int = 0) -> ClusterResult:
    k = k or int(len(np.unique(labels)))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    assignments = km.fit_predict(embeddings)
    accuracy, mapping = _match_accuracy(labels, assignments, k)
    return ClusterResult(
        accuracy=accuracy,
        ari=float(adjusted_rand_score(labels, assignments)),
        nmi=float(normalized_mutual_info_score(labels, assignments)),
        assignments=assignments,
        mapping=mapping,
    )
