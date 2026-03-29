#!/usr/bin/env python3
"""Extract Gabor, HOG, Wavelet, and LBP features from preprocessed images."""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd
import pywt
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


def gabor_features(img: np.ndarray) -> np.ndarray:
    features = []
    ksize = 21
    sigmas = [1, 3, 5, 7, 9]
    thetas = np.linspace(0, np.pi, 8, endpoint=False)

    for theta in thetas:
        for sigma in sigmas:
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, 10, 0.5)
            filtered = cv2.filter2D(img, cv2.CV_32F, kernel)
            features.append(filtered.mean())
            features.append(filtered.max())
            features.append(np.sum(filtered ** 2))

    return np.array(features, dtype=np.float32)


def hog_features(img: np.ndarray) -> np.ndarray:
    img_small = cv2.resize(img, (64, 64))
    features = hog(
        img_small,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(1, 1),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def wavelet_features(img: np.ndarray) -> np.ndarray:
    features = []
    coeffs = pywt.wavedec2(img, "db4", level=3)
    subbands = [coeffs[0]]
    for level in coeffs[1:]:
        if isinstance(level, tuple):
            subbands.extend(level)
    for subband in subbands:
        energy = np.mean(subband ** 2)
        var = np.var(subband)
        mean = np.mean(subband)
        median = np.median(subband)
        entropy = -np.sum(subband * np.log2(np.abs(subband) + 1e-8))
        features.extend([energy, var, mean, median, entropy])
    return np.array(features, dtype=np.float32)


def lbp_features(img: np.ndarray) -> np.ndarray:
    hists = []
    for radius in (1, 2, 3):
        n_points = 8 * radius
        lbp = local_binary_pattern(img, n_points, radius, method="uniform")
        hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, n_points + 3),
            range=(0, n_points + 2),
        )
        hist = hist.astype("float32")
        hist /= (hist.sum() + 1e-8)
        hists.append(hist)
    return np.concatenate(hists)


def spatial_stats(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    left = img[:, : w // 2].mean()
    right = img[:, w // 2 :].mean()
    top = img[: h // 2, :].mean()
    bottom = img[h // 2 :, :].mean()
    return np.array([left, right, top, bottom], dtype=np.float32)


def symmetry_feature(img: np.ndarray) -> np.ndarray:
    flipped = np.fliplr(img)
    return np.array([np.mean(np.abs(img.astype(np.float32) - flipped.astype(np.float32)))], dtype=np.float32)


def base_features(img: np.ndarray) -> np.ndarray:
    gabor = gabor_features(img)
    hog_f = hog_features(img)
    wavelet = wavelet_features(img)
    lbp = lbp_features(img)
    return np.concatenate([gabor, hog_f, wavelet, lbp]).astype(np.float32)


def extract_features(img: np.ndarray, spatial: bool = False) -> np.ndarray:
    if not spatial:
        return base_features(img)

    h, w = img.shape
    h2, w2 = h // 2, w // 2
    regions = [
        img,
        img[0:h2, 0:w2],
        img[0:h2, w2:w],
        img[h2:h, 0:w2],
        img[h2:h, w2:w],
    ]

    feats = [base_features(r) for r in regions]
    feats.append(spatial_stats(img))
    feats.append(symmetry_feature(img))
    return np.concatenate(feats).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Feature extraction from processed images")
    p.add_argument("--image-dir", default="processed_images")
    p.add_argument("--image-list", default="", help="CSV with column 'Image Index' or 'image'")
    p.add_argument("--limit", type=int, default=1000, help="Number of images to process")
    p.add_argument("--features-out", default="features.npy")
    p.add_argument("--names-out", default="image_names.csv")
    p.add_argument("--standardize", action="store_true", help="Standardize features (z-score)")
    p.add_argument("--spatial", action="store_true", help="Use spatial pyramid + spatial stats")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.image_list:
        df_list = pd.read_csv(args.image_list)
        if "Image Index" in df_list.columns:
            image_names = df_list["Image Index"].tolist()
        elif "image" in df_list.columns:
            image_names = df_list["image"].tolist()
        else:
            raise ValueError("image list CSV must contain 'Image Index' or 'image' column")
    else:
        image_names = sorted(os.listdir(args.image_dir))
    if args.limit > 0:
        image_names = image_names[: args.limit]

    X = []
    kept_names = []

    for img_name in tqdm(image_names, total=len(image_names)):
        path = os.path.join(args.image_dir, img_name)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        feats = extract_features(img, spatial=args.spatial)
        X.append(feats)
        kept_names.append(img_name)

    X = np.asarray(X, dtype=np.float32)
    if args.standardize and X.size:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    np.save(args.features_out, X)
    pd.DataFrame({"image": kept_names}).to_csv(args.names_out, index=False)
    print(f"Feature matrix shape: {X.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
