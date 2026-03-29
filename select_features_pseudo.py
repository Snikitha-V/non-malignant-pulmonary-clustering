#!/usr/bin/env python3
"""Feature selection using pseudo-label MI and optional combined MI."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def compute_entropy(img: np.ndarray) -> float:
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist = hist / (hist.sum() + 1e-8)
    hist = hist + 1e-8
    return float(-(hist * np.log2(hist)).sum())


def block_normalize(X: np.ndarray, base_dim: int = 368) -> np.ndarray:
    # First 5 blocks are spatial pyramid regions of length base_dim each
    blocks = []
    for i in range(5):
        b = X[:, i * base_dim : (i + 1) * base_dim]
        b = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-8)
        blocks.append(b)

    rest = X[:, 5 * base_dim :]
    if rest.size:
        rest = (rest - rest.mean(axis=1, keepdims=True)) / (rest.std(axis=1, keepdims=True) + 1e-8)
        blocks.append(rest)

    return np.concatenate(blocks, axis=1)


def main() -> int:
    base = r"c:\Users\sniki\OneDrive\Desktop\PatternRecognition"
    X = np.load(os.path.join(base, "features_balanced.npy"))

    # Optional block normalization for spatial features
    X_norm = block_normalize(X)

    # Pseudo-labels from KMeans on PCA features
    X_pca = PCA(n_components=50, random_state=42).fit_transform(X_norm)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    pseudo_labels = kmeans.fit_predict(X_pca)

    # MI with pseudo-labels
    mi_cluster = mutual_info_classif(X_norm, pseudo_labels)

    # Entropy MI (optional combined)
    image_names = pd.read_csv(os.path.join(base, "image_names_balanced.csv"))["image"].tolist()
    img_dir = os.path.join(base, "processed_images")
    entropy_list = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        entropy_list.append(0.0 if img is None else compute_entropy(img))
    entropy_arr = np.array(entropy_list)
    mi_entropy = mutual_info_regression(X_norm, entropy_arr)

    mi_combined = 0.5 * mi_entropy + 0.5 * mi_cluster

    k = 200
    top_idx = np.argsort(mi_combined)[-k:]
    X_selected = X_norm[:, top_idx]

    np.save(os.path.join(base, "features_selected.npy"), X_selected)
    pd.DataFrame(
        {
            "feature_index": top_idx,
            "mi_entropy": mi_entropy[top_idx],
            "mi_cluster": mi_cluster[top_idx],
            "mi_combined": mi_combined[top_idx],
        }
    ).to_csv(os.path.join(base, "selected_features.csv"), index=False)

    print("X_selected shape:", X_selected.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
