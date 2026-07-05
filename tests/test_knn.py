"""
test_knn.py
Unit tests for knn.py and experiment.py

Run with: python3 -m pytest tests/ -v
"""

import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from knn import KNNClassifier
from experiment import generate_data


# ── KNNClassifier tests ───────────────────────────────────────────────────────

def test_perfectly_separable_data():
    """
    Two clearly separated clusters should be classified with 100% accuracy.
    """
    X_train = [[0, 0], [0.1, 0], [0, 0.1],   # class 0 cluster
               [10, 10], [10.1, 10], [10, 10.1]]  # class 1 cluster
    y_train = [0, 0, 0, 1, 1, 1]

    clf = KNNClassifier(k=3)
    clf.fit(X_train, y_train)

    X_test = [[0.05, 0.05], [10.05, 10.05]]
    y_test = [0, 1]
    assert clf.score(X_test, y_test) == 1.0


def test_single_neighbor():
    """k=1 always predicts the label of the single closest point."""
    X_train = [[0], [5], [10]]
    y_train = [0, 1, 2]
    clf = KNNClassifier(k=1)
    clf.fit(X_train, y_train)
    assert clf.predict_one([0.1]) == 0
    assert clf.predict_one([4.9]) == 1
    assert clf.predict_one([9.9]) == 2


def test_majority_vote():
    """With k=3, the majority class among 3 neighbors wins."""
    X_train = [[0], [1], [2], [10]]
    y_train = [0, 0, 1, 1]
    clf = KNNClassifier(k=3)
    clf.fit(X_train, y_train)
    # point at 1.5: nearest 3 are [0,1,2] with labels [0,0,1] → majority = 0
    assert clf.predict_one([1.5]) == 0


def test_score_returns_float_between_0_and_1():
    X = [[i] for i in range(20)]
    y = [i % 2 for i in range(20)]
    clf = KNNClassifier(k=3).fit(X, y)
    score = clf.score(X, y)
    assert 0.0 <= score <= 1.0


def test_predict_returns_correct_shape():
    X_train = np.random.randn(50, 5)
    y_train = np.random.randint(0, 2, 50)
    X_test  = np.random.randn(20, 5)
    clf = KNNClassifier(k=3).fit(X_train, y_train)
    preds = clf.predict(X_test)
    assert preds.shape == (20,)


def test_invalid_k_raises():
    try:
        KNNClassifier(k=0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_high_accuracy_low_dimensions():
    """
    At d=2, with a clear linear boundary, accuracy should be high (>=90%).
    This is the baseline the curse of dimensionality erodes.
    """
    X, y = generate_data(n_samples=500, n_dims=2, seed=0)
    X_train, y_train = X[:400], y[:400]
    X_test,  y_test  = X[400:], y[400:]
    clf = KNNClassifier(k=5).fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    assert acc >= 0.90, f"Expected >= 90% accuracy at d=2, got {acc:.1%}"


def test_lower_accuracy_high_dimensions():
    """
    At d=200 with only 2 informative features, accuracy should drop
    significantly vs d=2 — this is the curse of dimensionality.
    """
    X2,   y = generate_data(n_samples=500, n_dims=200, seed=0)
    X_train, y_train = X2[:400], y[:400]
    X_test,  y_test  = X2[400:], y[400:]

    clf_low  = KNNClassifier(k=5).fit(X_train[:, :2], y_train)
    clf_high = KNNClassifier(k=5).fit(X_train, y_train)

    acc_low  = clf_low.score(X_test[:, :2],  y_test)
    acc_high = clf_high.score(X_test, y_test)

    assert acc_low > acc_high, (
        f"Expected accuracy to drop with more dims, "
        f"got d=2: {acc_low:.1%}, d=200: {acc_high:.1%}"
    )


def test_generate_data_shape():
    X, y = generate_data(n_samples=100, n_dims=10, seed=0)
    assert X.shape == (100, 10)
    assert y.shape == (100,)
    assert set(np.unique(y)) == {0, 1}


def test_generate_data_labels_from_first_two_features():
    """
    Labels should be determined by features 0 and 1 only:
    y = 1 if X[:,0] + X[:,1] > 0, else 0
    """
    X, y = generate_data(n_samples=200, n_dims=5, seed=99)
    expected = (X[:, 0] + X[:, 1] > 0).astype(int)
    assert np.all(y == expected)


if __name__ == "__main__":
    test_fns = [
        test_perfectly_separable_data,
        test_single_neighbor,
        test_majority_vote,
        test_score_returns_float_between_0_and_1,
        test_predict_returns_correct_shape,
        test_invalid_k_raises,
        test_high_accuracy_low_dimensions,
        test_lower_accuracy_high_dimensions,
        test_generate_data_shape,
        test_generate_data_labels_from_first_two_features,
    ]
    passed = 0
    for fn in test_fns:
        try:
            fn()
            print(f"PASS: {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {fn.__name__} -- {e}")
    print(f"\n{passed}/{len(test_fns)} tests passed")
