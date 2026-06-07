"""KMeans temporal meta-clustering analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Sequence, Optional, Tuple, Dict, Any, Union
import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from scipy.sparse.csgraph import laplacian as csgraph_laplacian
from scipy.linalg import eigvalsh
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
from scipy.spatial.distance import pdist
import joblib
import json
import os

try:  # Matplotlib is only needed if the user requests a saved plot.
	import matplotlib.pyplot as plt  # type: ignore
	_HAVE_PLT = True
except Exception:  # pragma: no cover - optional dependency at runtime
	_HAVE_PLT = False


@dataclass
class MetaClusteringConfig:
	n_clusters: int
	random_state: Optional[int] = None
	# Eigengap search window parameters mirroring notebook logic (start=4, end = n_clusters/4)
	eigengap_start: int = 4
	eigengap_end_fraction: int = 4  # denominator for n_clusters / fraction
	min_metaclusters: int = 2
	max_metaclusters: Optional[int] = None  # default resolved to n_clusters in code
	kmeans_kwargs: Optional[Dict[str, Any]] = None
	spectral_kwargs: Optional[Dict[str, Any]] = None


class KMeansTemporalMetaClustering:
	"""Encapsulates the two-level (cluster -> meta-cluster) temporal analysis.

	Core public attributes after fit():
		kmeans: fitted sklearn KMeans instance
		cluster_centers_: ndarray (n_clusters, d)
		mean_temporal_adjacency_: ndarray (n_clusters, n_clusters)
		n_metaclusters_: int
		meta_clusters_raw_: ndarray (n_clusters,) meta cluster id before ordering
		meta_clusters_ordered_: ndarray (n_clusters,) ordered meta cluster id (dense 0..n_metaclusters-1)
		meta_ordering_: ndarray (n_metaclusters,) order indices
		meta_adjacency_: ndarray (n_metaclusters, n_metaclusters) averaged meta-level adjacency

	Only logic present in notebook core cells is implemented.
	"""

	MODEL_VERSION = "1.0"

	def __init__(self, config: MetaClusteringConfig):
		self.config = config
		self.kmeans: Optional[KMeans] = None
		# Learned artifacts
		self.cluster_centers_: Optional[np.ndarray] = None
		self.mean_temporal_adjacency_: Optional[np.ndarray] = None
		self.n_metaclusters_: Optional[int] = None
		self.meta_clusters_raw_: Optional[np.ndarray] = None
		self.meta_clusters_ordered_: Optional[np.ndarray] = None
		self.meta_ordering_: Optional[np.ndarray] = None
		self.meta_adjacency_: Optional[np.ndarray] = None
		# Internal bookkeeping (optional)
		self._sequence_lengths: Optional[np.ndarray] = None

	# ----------------------------- Utility functions ----------------------------- #
	@staticmethod
	def _temporal_adjacency(labels: np.ndarray, n_clusters: int) -> np.ndarray:
		"""Row-normalized temporal adjacency (matches get_temp_adj in notebook).

		Args:
			labels: (T,) array of cluster ids
			n_clusters: total number of clusters
		Returns:
			(n_clusters, n_clusters) row-normalized adjacency matrix.
		"""
		onehot = np.zeros((labels.shape[0], n_clusters), dtype=np.float32)
		onehot[np.arange(labels.shape[0]), labels] = 1.0
		# transitions: from t to t+1 (exclude last token as start, exclude first as end)
		adj = onehot[:-1].T @ onehot[1:]
		adj = adj / (adj.sum(axis=1, keepdims=True) + 1e-8)
		return adj

	@staticmethod
	def _meta_adjacency(meta_labels: np.ndarray, n_metaclusters: int) -> np.ndarray:
		onehot = np.zeros((meta_labels.shape[0], n_metaclusters), dtype=np.float32)
		onehot[np.arange(meta_labels.shape[0]), meta_labels] = 1.0
		adj = onehot[:-1].T @ onehot[1:]
		adj = adj / (adj.sum(axis=1, keepdims=True) + 1e-8)
		return adj

	def _determine_n_metaclusters(self, eigenvalues: np.ndarray) -> int:
		cfg = self.config
		start = cfg.eigengap_start
		end_limit = max(start + 1, int(cfg.n_clusters / cfg.eigengap_end_fraction))
		diffs = eigenvalues[1:] - eigenvalues[:-1]
		window = diffs[start:end_limit]
		if window.size == 0:
			# Fallback: minimal number
			tentative = cfg.min_metaclusters
		else:
			tentative = int(np.argmax(window) + 1 + start)
		# Clamp to allowed range
		max_allowed = cfg.max_metaclusters or cfg.n_clusters
		tentative = max(cfg.min_metaclusters, min(tentative, max_allowed))
		return tentative

	# ----------------------------- Fitting pipeline ----------------------------- #
	def fit(
		self,
		sequences: Sequence[np.ndarray],
		adjacency_plot_path: Optional[str] = None,
	) -> "KMeansTemporalMetaClustering":
		"""Fit full model on list of sequences.

		Args:
			sequences: list/sequence of arrays (T_i, D)
			adjacency_plot_path: optional filepath to save sorted mean adjacency figure (.png recommended)
		Returns:
			self
		"""
		if len(sequences) == 0:
			raise ValueError("No sequences provided.")
		n_clusters = self.config.n_clusters

		# Concatenate for KMeans fit
		concatenated = np.concatenate(sequences, axis=0)
		kmeans_kwargs = dict(n_clusters=n_clusters)
		if self.config.kmeans_kwargs:
			kmeans_kwargs.update(self.config.kmeans_kwargs)
		if self.config.random_state is not None:
			kmeans_kwargs.setdefault("random_state", self.config.random_state)
		self.kmeans = KMeans(**kmeans_kwargs)
		self.kmeans.fit(concatenated)
		self.cluster_centers_ = self.kmeans.cluster_centers_

		# Cluster labels per sequence & temporal adjacency matrices
		cluster_labels_list = [self.kmeans.predict(seq) for seq in sequences]
		adjs = [self._temporal_adjacency(lbls, n_clusters) for lbls in cluster_labels_list]
		lengths = np.array([seq.shape[0] for seq in sequences], dtype=np.float64)
		weights = lengths / lengths.sum()
		mean_adj = np.sum([w * a for w, a in zip(weights, adjs)], axis=0)
		self.mean_temporal_adjacency_ = mean_adj
		self._sequence_lengths = lengths

		# Symmetrize & spectral clustering for meta-clusters
		A_sym = (mean_adj + mean_adj.T) / 2.0
		L = csgraph_laplacian(A_sym, normed=True)
		eigenvalues = eigvalsh(L)
		n_metaclusters = self._determine_n_metaclusters(eigenvalues)
		self.n_metaclusters_ = n_metaclusters

		spectral_kwargs = dict(affinity="precomputed")
		if self.config.spectral_kwargs:
			spectral_kwargs.update(self.config.spectral_kwargs)
		if self.config.random_state is not None:
			spectral_kwargs.setdefault("random_state", self.config.random_state)
		sc = SpectralClustering(n_clusters=n_metaclusters, **spectral_kwargs)
		meta_clusters_raw = sc.fit_predict(A_sym)
		self.meta_clusters_raw_ = meta_clusters_raw

		# Meta adjacency (average over sequences of meta-label transitions)
		meta_labels_list = [meta_clusters_raw[cl] for cl in cluster_labels_list]
		meta_adjs = [self._meta_adjacency(lbls, n_metaclusters) for lbls in meta_labels_list]
		self.meta_adjacency_ = np.mean(np.stack(meta_adjs, axis=0), axis=0)

		# Ordering of meta-clusters via hierarchical clustering (if >1)
		if n_metaclusters > 1:
			sym_meta_adj = (self.meta_adjacency_ + self.meta_adjacency_.T) / 2.0
			dist = pdist(sym_meta_adj, metric="euclidean")
			Z = linkage(dist, method="ward")
			Z_opt = optimal_leaf_ordering(Z, dist)
			ordering = leaves_list(Z_opt)
		else:
			ordering = np.array([0])
		self.meta_ordering_ = ordering
		# Map raw meta cluster id -> ordered id (dense)
		ordered_meta_clusters = np.array([np.argwhere(ordering == i).item() for i in meta_clusters_raw])
		self.meta_clusters_ordered_ = ordered_meta_clusters

		# Optionally create & save sorted adjacency plot (cluster-level, sorted by ordered meta-clusters)
		if adjacency_plot_path is not None:
			if not _HAVE_PLT:
				raise RuntimeError("matplotlib not available; cannot save adjacency plot.")
			self._save_sorted_adjacency_plot(adjacency_plot_path)

		return self

	# ----------------------------- Inference ----------------------------- #
	def infer(self, sequence: np.ndarray, ordered: bool = True) -> Tuple[np.ndarray, np.ndarray]:
		"""Infer cluster & meta-cluster labels for a new sequence.

		Args:
			sequence: (T, D) representation sequence
			ordered: if True return ordered meta-cluster ids; else raw ids.
		Returns:
			(cluster_labels, meta_cluster_labels)
		"""
		self._require_fitted()
		cluster_labels = self.kmeans.predict(sequence)  # type: ignore[arg-type]
		if ordered:
			meta_map = self.meta_clusters_ordered_
		else:
			meta_map = self.meta_clusters_raw_
		assert meta_map is not None
		meta_labels = meta_map[cluster_labels]
		return cluster_labels, meta_labels

	def get_sorted_temporal_adjacency(self) -> np.ndarray:
		"""Return mean temporal adjacency matrix sorted by ordered meta-cluster assignment."""
		self._require_fitted()
		ordered_meta = self.meta_clusters_ordered_
		assert self.mean_temporal_adjacency_ is not None
		indices = np.argsort(ordered_meta)
		return self.mean_temporal_adjacency_[indices][:, indices]

	# ----------------------------- Saving & Loading ----------------------------- #
	def save(self, path: str) -> None:
		"""Save model to directory (created if missing)."""
		self._require_fitted()
		os.makedirs(path, exist_ok=True)
		artifacts = {
			"cluster_centers_": self.cluster_centers_,
			"mean_temporal_adjacency_": self.mean_temporal_adjacency_,
			"n_metaclusters_": self.n_metaclusters_,
			"meta_clusters_raw_": self.meta_clusters_raw_,
			"meta_clusters_ordered_": self.meta_clusters_ordered_,
			"meta_ordering_": self.meta_ordering_,
			"meta_adjacency_": self.meta_adjacency_,
			"_sequence_lengths": self._sequence_lengths,
			"kmeans": self.kmeans,
		}
		joblib.dump(artifacts, os.path.join(path, "model.joblib"))
		with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
			json.dump({"version": self.MODEL_VERSION, "config": asdict(self.config)}, f, indent=2)

	@classmethod
	def load(cls, path: str) -> "KMeansTemporalMetaClustering":
		with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
			data = json.load(f)
		config = MetaClusteringConfig(**data["config"])  # type: ignore[arg-type]
		instance = cls(config)
		artifacts = joblib.load(os.path.join(path, "model.joblib"))
		instance.cluster_centers_ = artifacts["cluster_centers_"]
		instance.mean_temporal_adjacency_ = artifacts["mean_temporal_adjacency_"]
		instance.n_metaclusters_ = artifacts["n_metaclusters_"]
		instance.meta_clusters_raw_ = artifacts["meta_clusters_raw_"]
		instance.meta_clusters_ordered_ = artifacts["meta_clusters_ordered_"]
		instance.meta_ordering_ = artifacts["meta_ordering_"]
		instance.meta_adjacency_ = artifacts["meta_adjacency_"]
		instance._sequence_lengths = artifacts["_sequence_lengths"]
		instance.kmeans = artifacts["kmeans"]
		return instance

	# ----------------------------- Helpers ----------------------------- #
	def _require_fitted(self) -> None:
		if self.kmeans is None or self.meta_clusters_ordered_ is None:
			raise RuntimeError("Model not fitted. Call fit() first.")

	def _save_sorted_adjacency_plot(self, filepath: str) -> None:
		"""Save the sorted adjacency matrix as an image (mirrors plotting logic)."""
		if not _HAVE_PLT:  # pragma: no cover
			return
		sorted_adj = self.get_sorted_temporal_adjacency()
		ordered_meta = self.meta_clusters_ordered_
		assert ordered_meta is not None
		fig, ax = plt.subplots(figsize=(10, 8))
		im = ax.matshow(sorted_adj, cmap="viridis")

		unique_meta = np.unique(ordered_meta)
		boundaries = []
		current_pos = 0
		for mc in unique_meta:
			cnt = np.sum(ordered_meta == mc)
			boundaries.append(current_pos + cnt / 2)
			current_pos += cnt
			if current_pos < len(ordered_meta):
				ax.axhline(current_pos - 0.5, color="white", linewidth=1)
				ax.axvline(current_pos - 0.5, color="white", linewidth=1)
		ax.set_xticks(boundaries)
		ax.set_yticks(boundaries)
		ax.set_xticklabels([f"Meta-{i}" for i in unique_meta])
		ax.set_yticklabels([f"Meta-{i}" for i in unique_meta])
		plt.colorbar(im, ax=ax)
		ax.set_title("Temporal Adjacency Matrix Sorted by Meta-Clusters")
		plt.tight_layout()
		fig.savefig(filepath)
		plt.close(fig)


# ----------------------------- Minimal usage example ----------------------------- #
if __name__ == "__main__": 
	rng = np.random.default_rng(0)
	sequences = [rng.normal(size=(100, 16)) for _ in range(5)]
	config = MetaClusteringConfig(n_clusters=10, random_state=0)
	model = KMeansTemporalMetaClustering(config).fit(sequences)
	test_seq = rng.normal(size=(25, 16))
	clusters, meta = model.infer(test_seq)
	save_dir = "_km_meta_model"
	model.save(save_dir)
	reloaded = KMeansTemporalMetaClustering.load(save_dir)
	clusters2, meta2 = reloaded.infer(test_seq)
	assert np.all(clusters == clusters2) and np.all(meta == meta2)

