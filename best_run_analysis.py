#!/usr/bin/env python3
"""Best-run analysis: crosstab, plots, and alternative evaluations."""
from __future__ import annotations

import os

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main() -> int:
    base = r"c:\Users\sniki\OneDrive\Desktop\PatternRecognition"
    X = np.load(os.path.join(base, "features_selected.npy"))
    y = pd.read_csv(os.path.join(base, "labels_balanced.csv"))["label"]

    # Best config from refine
    n_neighbors = 100
    min_dist = 0.0
    umap_metric = "euclidean"
    n_components = 30

    # Gabor boost
    Xw = X.copy()
    Xw[:, :120] *= 1.5

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        metric=umap_metric,
        random_state=42,
    )
    X_umap = reducer.fit_transform(Xw)

    # HDBSCAN baseline
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=3, metric="euclidean")
    labels_best = clusterer.fit_predict(X_umap)
    ari = adjusted_rand_score(y, labels_best)
    nmi = normalized_mutual_info_score(y, labels_best)

    # Crosstab
    df_eval = pd.DataFrame({"true": y, "cluster": labels_best})
    crosstab = pd.crosstab(df_eval["cluster"], df_eval["true"])
    crosstab_path = os.path.join(base, "best_crosstab.csv")
    crosstab.to_csv(crosstab_path)

    # UMAP cluster plot
    plt.figure(figsize=(6, 5))
    plt.scatter(X_umap[:, 0], X_umap[:, 1], c=labels_best, cmap="tab10", s=10)
    plt.title("UMAP + HDBSCAN Clusters (Best)")
    umap_cluster_path = os.path.join(base, "umap_clusters.png")
    plt.savefig(umap_cluster_path, dpi=300, bbox_inches="tight")

    # Ground truth plot
    label_map = {"Normal": 0, "Atelectasis": 1, "Pneumonia": 2, "Edema": 3}
    y_num = y.map(label_map)
    plt.figure(figsize=(6, 5))
    plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y_num, cmap="tab10", s=10)
    plt.title("Ground Truth Distribution")
    umap_gt_path = os.path.join(base, "umap_groundtruth.png")
    plt.savefig(umap_gt_path, dpi=300, bbox_inches="tight")

    # Noise reduction option
    clusterer_eps = hdbscan.HDBSCAN(
        min_cluster_size=10, min_samples=3, cluster_selection_epsilon=0.3, metric="euclidean"
    )
    labels_eps = clusterer_eps.fit_predict(X_umap)
    ari_eps = adjusted_rand_score(y, labels_eps)
    nmi_eps = normalized_mutual_info_score(y, labels_eps)
    noise_eps = int(np.sum(labels_eps == -1))

    # High-confidence evaluation
    prob = clusterer.probabilities_
    mask = prob > 0.7
    ari_conf = adjusted_rand_score(y[mask], labels_best[mask]) if mask.any() else 0.0
    nmi_conf = normalized_mutual_info_score(y[mask], labels_best[mask]) if mask.any() else 0.0

    # KMeans on UMAP
    labels_km = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_umap)
    ari_km = adjusted_rand_score(y, labels_km)
    nmi_km = normalized_mutual_info_score(y, labels_km)

    # Save summary
    summary = {
        "baseline_ari": ari,
        "baseline_nmi": nmi,
        "baseline_noise": int(np.sum(labels_best == -1)),
        "epsilon_ari": ari_eps,
        "epsilon_nmi": nmi_eps,
        "epsilon_noise": noise_eps,
        "conf_ari": ari_conf,
        "conf_nmi": nmi_conf,
        "km_ari": ari_km,
        "km_nmi": nmi_km,
    }
    summary_path = os.path.join(base, "best_run_summary.csv")
    pd.DataFrame([summary]).to_csv(summary_path, index=False)

    print("Saved:", crosstab_path)
    print("Saved:", umap_cluster_path)
    print("Saved:", umap_gt_path)
    print("Saved:", summary_path)

    print("Baseline ARI/NMI:", ari, nmi)
    print("Noise-reduced ARI/NMI:", ari_eps, nmi_eps, "noise", noise_eps)
    print("Confident ARI/NMI:", ari_conf, nmi_conf)
    print("KMeans ARI/NMI:", ari_km, nmi_km)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
