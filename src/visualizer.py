"""
visualizer.py
Generates figures for the curse of dimensionality experiment:
  1. Accuracy vs dimensionality
  2. Prediction time vs dimensionality
  3. Combined dual-axis plot (the main figure)
  4. Distance concentration plot (theoretical illustration)

Saves all figures to data/figures/
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_results():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "results.json")
    with open(path) as f:
        return json.load(f)


# ── Figure 1: Accuracy vs dimensionality ─────────────────────────────────────

def plot_accuracy(results):
    dims = [r["dim"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dims, accs, "o-", color="#457B9D", linewidth=2.5, markersize=7)
    ax.axhline(50, color="#E63946", linestyle="--", linewidth=1.5,
               label="Random chance (50% for 2 classes)")
    ax.fill_between(dims, accs, 50, where=[a > 50 for a in accs],
                    alpha=0.12, color="#457B9D", label="Accuracy above chance")

    ax.set_xlabel("Number of dimensions (d)", fontsize=12)
    ax.set_ylabel("Classification accuracy (%)", fontsize=12)
    ax.set_title("k-NN Accuracy vs Dimensionality\n"
                 "(k=5, 400 train / 100 test, only 2 informative features)",
                 fontsize=12, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax.annotate(f"d=2: {accs[0]:.0f}%", xy=(dims[0], accs[0]),
                xytext=(10, accs[0] - 8),
                arrowprops=dict(arrowstyle="->", color="#457B9D"),
                fontsize=9, color="#457B9D")
    ax.annotate(f"d={dims[-1]}: {accs[-1]:.0f}%", xy=(dims[-1], accs[-1]),
                xytext=(dims[-1] - 60, accs[-1] + 10),
                arrowprops=dict(arrowstyle="->", color="#E63946"),
                fontsize=9, color="#E63946")

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "accuracy_vs_dims.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── Figure 2: Runtime vs dimensionality ──────────────────────────────────────

def plot_runtime(results):
    dims  = [r["dim"] for r in results]
    times = [r["time_per_query_ms"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dims, times, "s-", color="#2A9D8F", linewidth=2.5, markersize=7)
    ax.set_xlabel("Number of dimensions (d)", fontsize=12)
    ax.set_ylabel("Prediction time per query (ms)", fontsize=12)
    ax.set_title("k-NN Prediction Time vs Dimensionality\n"
                 "(each distance computation grows O(d) with dimensionality)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "runtime_vs_dims.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── Figure 3: Combined dual-axis (main figure) ────────────────────────────────

def plot_combined(results):
    dims  = [r["dim"] for r in results]
    accs  = [r["accuracy"] * 100 for r in results]
    times = [r["time_per_query_ms"] for r in results]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    l1, = ax1.plot(dims, accs,  "o-", color="#457B9D",
                   linewidth=2.5, markersize=7, label="Accuracy (%)")
    l2, = ax2.plot(dims, times, "s--", color="#E9C46A",
                   linewidth=2.5, markersize=7, label="Time per query (ms)")
    ax1.axhline(50, color="#E63946", linestyle=":", linewidth=1.5,
                label="Random chance (50%)")

    ax1.set_xlabel("Number of dimensions (d)", fontsize=12)
    ax1.set_ylabel("Classification accuracy (%)", fontsize=12, color="#457B9D")
    ax2.set_ylabel("Prediction time per query (ms)", fontsize=12, color="#E9C46A")
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis="y", labelcolor="#457B9D")
    ax2.tick_params(axis="y", labelcolor="#E9C46A")

    ax1.set_title("Curse of Dimensionality: k-NN Accuracy and Runtime vs Dimensions\n"
                  "(k=5, 400 train / 100 test, only 2 of d features are informative)",
                  fontsize=12, fontweight="bold")

    lines  = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, fontsize=10, loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "combined_accuracy_runtime.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── Figure 4: Distance concentration ─────────────────────────────────────────

def plot_distance_concentration():
    """
    Illustrates why k-NN breaks in high dimensions: as d grows, the ratio
    of max-to-min distance among random points converges to 1, meaning
    all points become equidistant and 'nearest neighbor' loses meaning.
    """
    rng  = np.random.RandomState(0)
    dims = [2, 5, 10, 20, 50, 100, 200, 500]
    n    = 500
    ratios = []

    for d in dims:
        X    = rng.randn(n, d)
        ref  = rng.randn(1, d)
        dists = np.sqrt(np.sum((X - ref) ** 2, axis=1))
        ratios.append(float(np.max(dists) / (np.min(dists) + 1e-10)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dims, ratios, "o-", color="#F4A261", linewidth=2.5, markersize=7)
    ax.axhline(1.0, color="#E63946", linestyle="--", linewidth=1.5,
               label="Ratio = 1 (all points equidistant — k-NN meaningless)")

    ax.set_xlabel("Number of dimensions (d)", fontsize=12)
    ax.set_ylabel("max_dist / min_dist", fontsize=12)
    ax.set_title("Distance Concentration: max/min Distance Ratio vs Dimensionality\n"
                 "(500 random points; ratio → 1 means neighbors are indistinguishable)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "distance_concentration.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = load_results()
    plot_accuracy(results)
    plot_runtime(results)
    plot_combined(results)
    plot_distance_concentration()
    print("\nAll figures saved to data/figures/")
