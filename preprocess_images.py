#!/usr/bin/env python3
"""CXR preprocessing pipeline (frontal filter, CLAHE, normalization, etc.)."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


@dataclass
class Config:
    csv_path: str
    img_dir: str
    out_dir: str
    view_positions: Tuple[str, ...]
    limit: int
    image_list: str
    resize: int
    clahe_clip: float
    clahe_grid: int
    denoise_kernel: int
    border_threshold: int
    outlier_min_size: int
    outlier_min_std: float
    outlier_min_mean: float
    outlier_max_mean: float
    lung_crop: bool


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="CXR preprocessing pipeline")
    p.add_argument("--csv", default="metadata/Data_Entry_2017_v2020.csv")
    p.add_argument("--img-dir", default="Images")
    p.add_argument("--out-dir", default="processed_images")
    p.add_argument("--views", default="PA", help="Comma-separated view positions (e.g., PA or PA,AP)")
    p.add_argument("--limit", type=int, default=0, help="Limit number of images to process (0 = all)")
    p.add_argument("--image-list", default="", help="CSV with column 'Image Index' or 'image'")
    p.add_argument("--resize", type=int, default=224)
    p.add_argument("--clahe-clip", type=float, default=2.0)
    p.add_argument("--clahe-grid", type=int, default=8)
    p.add_argument("--denoise-kernel", type=int, default=3)
    p.add_argument("--border-threshold", type=int, default=5)
    p.add_argument("--outlier-min-size", type=int, default=128)
    p.add_argument("--outlier-min-std", type=float, default=0.02)
    p.add_argument("--outlier-min-mean", type=float, default=0.05)
    p.add_argument("--outlier-max-mean", type=float, default=0.95)
    p.add_argument("--lung-crop", action="store_true", help="Enable simple lung field cropping")
    args = p.parse_args()

    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    return Config(
        csv_path=args.csv,
        img_dir=args.img_dir,
        out_dir=args.out_dir,
        view_positions=views,
        limit=args.limit,
        image_list=args.image_list,
        resize=args.resize,
        clahe_clip=args.clahe_clip,
        clahe_grid=args.clahe_grid,
        denoise_kernel=args.denoise_kernel,
        border_threshold=args.border_threshold,
        outlier_min_size=args.outlier_min_size,
        outlier_min_std=args.outlier_min_std,
        outlier_min_mean=args.outlier_min_mean,
        outlier_max_mean=args.outlier_max_mean,
        lung_crop=args.lung_crop,
    )


def remove_borders(img: np.ndarray, threshold: int) -> np.ndarray:
    coords = np.column_stack(np.where(img > threshold))
    if coords.size == 0:
        return img
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    return img[y0:y1 + 1, x0:x1 + 1]


def normalize_intensity(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    return (img - img.min()) / (img.max() - img.min() + 1e-8)


def apply_clahe(img: np.ndarray, clip: float, grid: int) -> np.ndarray:
    img_uint8 = (img * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return clahe.apply(img_uint8)


def denoise(img: np.ndarray, k: int) -> np.ndarray:
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(img, (k, k), 0)


def lung_field_crop(img: np.ndarray) -> np.ndarray:
    # Simple heuristic crop using Otsu threshold and largest contour
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Invert if needed (lungs often darker)
    if mask.mean() > 127:
        mask = 255 - mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    if w < 32 or h < 32:
        return img
    return img[y:y + h, x:x + w]


def is_outlier(img: np.ndarray, min_size: int, min_std: float, min_mean: float, max_mean: float) -> bool:
    h, w = img.shape[:2]
    if h < min_size or w < min_size:
        return True
    img_f = img.astype(np.float32)
    std = img_f.std() / 255.0
    mean = img_f.mean() / 255.0
    if std < min_std:
        return True
    if mean < min_mean or mean > max_mean:
        return True
    return False


def preprocess_one(path: str, cfg: Config) -> Optional[np.ndarray]:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    if is_outlier(img, cfg.outlier_min_size, cfg.outlier_min_std, cfg.outlier_min_mean, cfg.outlier_max_mean):
        return None

    img = remove_borders(img, cfg.border_threshold)
    img = normalize_intensity(img)
    img = apply_clahe(img, cfg.clahe_clip, cfg.clahe_grid)
    img = denoise(img, cfg.denoise_kernel)
    if cfg.lung_crop:
        img = lung_field_crop(img)
    img = cv2.resize(img, (cfg.resize, cfg.resize))
    return img


def main() -> int:
    cfg = parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)

    df = pd.read_csv(cfg.csv_path)
    df = df[df["View Position"].isin(cfg.view_positions)]
    if cfg.resize <= 0:
        raise ValueError("--resize must be positive")
    if cfg.image_list:
        df_list = pd.read_csv(cfg.image_list)
        if "Image Index" in df_list.columns:
            keep = set(df_list["Image Index"].tolist())
        elif "image" in df_list.columns:
            keep = set(df_list["image"].tolist())
        else:
            raise ValueError("image list CSV must contain 'Image Index' or 'image' column")
        df = df[df["Image Index"].isin(keep)]
    if cfg.limit > 0:
        df = df.head(cfg.limit)
    print(f"Frontal images: {len(df)}")

    processed = 0
    skipped = 0
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_name = row["Image Index"]
        img_path = os.path.join(cfg.img_dir, img_name)
        if not os.path.exists(img_path):
            skipped += 1
            continue
        out_img = preprocess_one(img_path, cfg)
        if out_img is None:
            skipped += 1
            continue
        save_path = os.path.join(cfg.out_dir, img_name)
        cv2.imwrite(save_path, out_img)
        processed += 1

    print(f"Processed images: {processed}")
    print(f"Skipped images: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
