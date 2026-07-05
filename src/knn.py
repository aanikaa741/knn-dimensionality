"""
knn.py
k-Nearest Neighbors classifier implemented from scratch.
No sklearn, no external ML libraries — only NumPy for array operations.

THEORY:
-------
k-NN is a non-parametric classification algorithm. To classify a new
point x:
  1. Compute the distance from x to every point in the training set
  2. Find the k closest training points (the "k nearest neighbors")
  3. Return the majority class among those k neighbors

Distance metric: we use Euclidean distance (L2 norm) throughout, which
is the standard choice and the one most sensitive to the curse of
dimensionality.

TIME COMPLEXITY:
  Training:    O(1) — k-NN is a lazy learner; it just stores the data
  Prediction:  O(n * d) per query point, where n = training set size
               and d = number of dimensions
  This O(n * d) cost per prediction is exactly why dimensionality
  matters: as d grows, every distance computation becomes more expensive
  AND (crucially) less meaningful.

CURSE OF DIMENSIONALITY:
  As d increases, Euclidean distances between points tend to converge —
  the ratio of the maximum to minimum distance approaches 1. This means
  "nearest neighbors" in high dimensions are barely closer than random
  points, making the neighborhood concept meaningless and causing
  classification accuracy to degrade.
"""

import numpy as np
from collections import Counter


class KNNClassifier:

    def __init__(self, k=3):
        """
        Args:
            k: number of nearest neighbors to consider (default 3)
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k
        self._X_train = None
        self._y_train = None

    def fit(self, X, y):
        """
        Store training data. k-NN does no actual computation at training
        time (lazy learning).

        Args:
            X: array of shape (n_samples, n_features)
            y: array of shape (n_samples,) — integer class labels
        """
        self._X_train = np.array(X, dtype=float)
        self._y_train = np.array(y)
        return self

    def _euclidean_distances(self, x):
        """
        Compute Euclidean distance from point x to every training point.

        Args:
            x: array of shape (n_features,)

        Returns:
            distances: array of shape (n_train_samples,)
        """
        diff = self._X_train - x          # (n, d) broadcast
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict_one(self, x):
        """Predict the class label for a single point x."""
        distances  = self._euclidean_distances(x)
        k_indices  = np.argsort(distances)[:self.k]
        k_labels   = self._y_train[k_indices]
        most_common, _ = Counter(k_labels).most_common(1)[0]
        return most_common

    def predict(self, X):
        """
        Predict class labels for an array of points.

        Args:
            X: array of shape (n_samples, n_features)

        Returns:
            predictions: array of shape (n_samples,)
        """
        X = np.array(X, dtype=float)
        return np.array([self.predict_one(x) for x in X])

    def score(self, X, y):
        """Return classification accuracy on (X, y)."""
        predictions = self.predict(X)
        return np.mean(predictions == np.array(y))
