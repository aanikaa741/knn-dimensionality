# k-NN from Scratch: Curse of Dimensionality Demo

Implements k-Nearest Neighbors classification from scratch (no sklearn) and empirically demonstrates the **curse of dimensionality** — showing how accuracy degrades and distances lose meaning as feature dimensionality grows.

## What it shows

The experiment generates synthetic binary classification data where the true decision boundary depends on **only 2 features**. All additional features are pure Gaussian noise. As dimensionality increases:

- **Accuracy collapses** — from 99% at d=2 toward random chance (~50%) at d=200
- **Runtime grows linearly** — each distance computation is O(d), so prediction time scales directly with dimensions
- **Distances concentrate** — the ratio of max-to-min distance between random points converges to 1, meaning "nearest neighbors" become indistinguishable from random points

## Key results

| Dimensions (d) | Accuracy | Time per query |
|:---:|:---:|:---:|
| 2 | 99.0% | 0.037 ms |
| 10 | 83.0% | 0.038 ms |
| 30 | 72.0% | 0.055 ms |
| 100 | 68.0% | 0.286 ms |
| 200 | 58.0% | 0.578 ms |

k=5, 400 training samples, 100 test samples, same random seed throughout.

## Figures

**Accuracy and runtime vs dimensionality:**

![Combined](data/figures/combined_accuracy_runtime.png)

**Accuracy degradation:**

![Accuracy](data/figures/accuracy_vs_dims.png)

**Distance concentration (why k-NN breaks):**

![Distance concentration](data/figures/distance_concentration.png)

## Project structure

```
knn-dimensionality/
├── src/
│   ├── knn.py          # k-NN classifier from scratch (NumPy only)
│   ├── experiment.py   # dimensionality experiment + results output
│   └── visualizer.py   # generates all figures
├── tests/
│   └── test_knn.py     # 10 unit tests
├── data/
│   ├── results.json
│   └── figures/
└── README.md
```

## Setup & usage

```bash
pip install numpy matplotlib
python3 src/experiment.py    # run experiment, saves results.json
python3 src/visualizer.py    # generate all figures
python3 -m pytest tests/ -v  # run 10 unit tests
```

## Why it matters

The curse of dimensionality is one of the central challenges in machine learning — it explains why naive distance-based methods fail in high-dimensional spaces and motivates dimensionality reduction techniques like PCA. This project makes the effect concrete and measurable rather than just a textbook claim.

## License
MIT
