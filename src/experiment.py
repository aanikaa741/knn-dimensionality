"""
experiment.py
Empirically demonstrates the curse of dimensionality by measuring
how k-NN classification accuracy and runtime degrade as feature
dimensionality increases, while keeping all other factors fixed.

EXPERIMENTAL DESIGN:
  - We generate synthetic classification data where the true decision
    boundary depends on only the first 2 features. All additional
    features beyond those 2 are pure noise (random Gaussian, class-
    independent). This isolates the effect of dimensionality: more
    dimensions = more noise = harder for k-NN to find true neighbors.
  - k=5 throughout (a standard default). n=400 train, 100 test.
  - We vary d from 2 to 200 and measure:
      * Classification accuracy on a held-out test set
      * Wall-clock prediction time per query point
  

WHY THIS SHOWS THE CURSE:
  In low dimensions (d=2), the 2 informative features dominate distance
  computations and k-NN finds true neighbors reliably → high accuracy.
  As d grows, the 200-d noise dimensions swamp the 2 signal dimensions
  in Euclidean distance. Distances between all points converge, neighbors
  become meaningless, and accuracy degrades toward chance level (50%
  for 2 classes).
"""

import numpy as np
import time
import json
import os


def generate_data(n_samples, n_dims, seed=42):
    """
    Generate synthetic binary classification data.

    The true decision boundary depends only on features 0 and 1:
      class = 1 if feature_0 + feature_1 > 0, else 0

    All features beyond index 1 are independent Gaussian noise,
    class-independent. These are the "curse" dimensions.

    Args:
        n_samples: total number of samples
        n_dims:    total number of features (including noise dimensions)
        seed:      random seed for reproducibility

    Returns:
        X: array of shape (n_samples, n_dims)
        y: array of shape (n_samples,) with labels 0 or 1
    """
    rng = np.random.RandomState(seed)
    X   = rng.randn(n_samples, n_dims)       # all dims are Gaussian noise initially
    y   = (X[:, 0] + X[:, 1] > 0).astype(int)  # true label depends only on dims 0 and 1
    return X, y


def run_experiment(
    dimensions  = None,
    n_train     = 400,
    n_test      = 100,
    k           = 5,
    seed        = 42,
):
    """
    Run the curse of dimensionality experiment.

    Args:
        dimensions: list of dimensionality values to test
        n_train:    training set size (fixed across all dimensions)
        n_test:     test set size
        k:          number of neighbors for k-NN
        seed:       random seed

    Returns:
        results: list of dicts with keys: dim, accuracy, time_per_query_ms
    """
    if dimensions is None:
        dimensions = [2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, 200]

    from knn import KNNClassifier

    results = []
    max_dim = max(dimensions)

    # generate data at max dimensionality once, then slice to get lower dims
    # this ensures the first 2 informative features are identical across all runs
    X_all, y_all = generate_data(n_train + n_test, max_dim, seed=seed)
    X_train_full, y_train = X_all[:n_train], y_all[:n_train]
    X_test_full,  y_test  = X_all[n_train:], y_all[n_train:]

    print(f"Experiment: k-NN (k={k}), {n_train} train / {n_test} test samples")
    print(f"Varying dimensions: {dimensions}\n")
    print(f"{'Dims':>6}  {'Accuracy':>10}  {'Time/query (ms)':>16}")
    print("─" * 38)

    for d in dimensions:
        X_train = X_train_full[:, :d]
        X_test  = X_test_full[:, :d]

        clf = KNNClassifier(k=k)
        clf.fit(X_train, y_train)

        # time the prediction pass
        start    = time.perf_counter()
        preds    = clf.predict(X_test)
        elapsed  = time.perf_counter() - start

        accuracy        = float(np.mean(preds == y_test))
        time_per_query  = (elapsed / n_test) * 1000   # ms per query

        print(f"{d:>6}  {accuracy:>9.1%}  {time_per_query:>14.4f} ms")
        results.append({
            "dim":              d,
            "accuracy":         round(accuracy, 4),
            "time_per_query_ms": round(time_per_query, 6),
        })

    return results


def save_results(results, path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "..", "data", "results.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    results = run_experiment()
    save_results(results)
