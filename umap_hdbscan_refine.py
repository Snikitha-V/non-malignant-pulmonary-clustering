#!/usr/bin/env python3
"""Refined UMAP + clustering evaluation on selected features."""
from __future__ import annotations

import os

import hdbscan
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main() -> int:
    base = r"c:\Users\sniki\OneDrive\Desktop\PatternRecognition"
    X = np.load(os.path.join(base, "features_selected.npy"))
    y = pd.read_csv(os.path.join(base, "labels_balanced.csv"))["label"].values

    rows = []
    for n_neighbors in [60, 80, 100]:
        for min_dist in [0.0, 0.05, 0.1]:
            for metric in ["euclidean", "cosine"]:
                reducer = umap.UMAP(
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    n_components=30,
                    metric=metric,
                    random_state=42,
                )
                X_umap = reducer.fit_transform(X)

                # HDBSCAN sweep
                for mcs in [10, 15, 20, 30]:
                    for ms in [3, 5, 8]:
                        clusterer = hdbscan.HDBSCAN(
                            min_cluster_size=mcs,
                            min_samples=ms,
                            metric="euclidean",
                        )
                        labels = clusterer.fit_predict(X_umap)
                        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                        noise = int(np.sum(labels == -1))
                        if n_clusters < 2:
                            continue
                        ari = adjusted_rand_score(y, labels)
                        nmi = normalized_mutual_info_score(y, labels)
                        rows.append(
                            [
                                n_neighbors,
                                min_dist,
                                metric,
                                mcs,
                                ms,
                                n_clusters,
                                noise,
                                ari,
                                nmi,
                                "HDBSCAN",
                            ]
                        )

                # KMeans forced 4 clusters
                km = KMeans(n_clusters=4, random_state=42, n_init=10)
                labels_km = km.fit_predict(X_umap)
                ari_km = adjusted_rand_score(y, labels_km)
                nmi_km = normalized_mutual_info_score(y, labels_km)
                rows.append(
                    [
                        n_neighbors,
                        min_dist,
                        metric,
                        4,
                        0,
                        4,
                        0,
                        ari_km,
                        nmi_km,
                        "KMeans",
                    ]
                )

    df = pd.DataFrame(
        rows,
        columns=[
            "n_neighbors",
            "min_dist",
            "umap_metric",
            "min_cluster_size",
            "min_samples",
            "clusters",
            "noise",
            "ARI",
            "NMI",
            "method",
        ],
    )

    df = df.sort_values(by="NMI", ascending=False)
    out = os.path.join(base, "umap_hdbscan_refine.csv")
    df.to_csv(out, index=False)
    print(df.head(10))
    print("Saved:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
