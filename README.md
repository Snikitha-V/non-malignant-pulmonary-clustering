# Final methodology pipeline

This repository is cleaned to keep only the current working methodology.

## Kept scripts
- [build_balanced_subset.py](build_balanced_subset.py)
- [preprocess_images.py](preprocess_images.py)
- [extract_features.py](extract_features.py)
- [select_features_pseudo.py](select_features_pseudo.py)
- [umap_hdbscan_refine.py](umap_hdbscan_refine.py)
- [best_run_analysis.py](best_run_analysis.py)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run order

1) Build balanced labels from raw images

```powershell
python build_balanced_subset.py --csv metadata/Data_Entry_2017_v2020.csv --img-dir Images --out labels_balanced.csv --per-class 150
```

2) Preprocess only the balanced subset

```powershell
python preprocess_images.py --csv metadata/Data_Entry_2017_v2020.csv --img-dir Images --out-dir processed_images --views PA,AP --image-list labels_balanced.csv
```

3) Extract spatial features (standardized)

```powershell
python extract_features.py --image-dir processed_images --image-list labels_balanced.csv --features-out features_balanced.npy --names-out image_names_balanced.csv --standardize --spatial
```

4) Select top features (pseudo-label + combined MI)

```powershell
python select_features_pseudo.py
```

5) UMAP + HDBSCAN/KMeans refinement grid

```powershell
python umap_hdbscan_refine.py
```

6) Best-run tables/plots

```powershell
python best_run_analysis.py
```
# non-malignant-pulmonary-clustering
