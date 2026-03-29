#!/usr/bin/env python3
"""Build a balanced phenotype subset for clustering evaluation."""
from __future__ import annotations

import argparse
import os

import pandas as pd


def map_label(finding: str) -> str | None:
    if "Pneumonia" in finding:
        return "Pneumonia"
    if "Atelectasis" in finding:
        return "Atelectasis"
    if "Edema" in finding:
        return "Edema"
    if finding == "No Finding":
        return "Normal"
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build balanced phenotype subset")
    p.add_argument("--csv", default="metadata/Data_Entry_2017_v2020.csv")
    p.add_argument("--img-dir", default="Images", help="Raw images folder to check existence")
    p.add_argument("--out", default="labels_balanced.csv")
    p.add_argument("--per-class", type=int, default=150)
    p.add_argument("--replace", action="store_true", help="Sample with replacement when class is small")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    df = pd.read_csv(args.csv)

    df["label"] = df["Finding Labels"].apply(map_label)
    df = df.dropna(subset=["label"])
    df = df[~df["Finding Labels"].str.contains("\\|")]

    df = df[df["Image Index"].apply(lambda x: os.path.exists(os.path.join(args.img_dir, x)))]

    counts = df["label"].value_counts()
    print("Full pool counts:\n", counts)

    required = {"Normal", "Atelectasis", "Pneumonia", "Edema"}
    missing = required.difference(counts.index)
    if missing:
        print(f"Missing classes in pool: {sorted(missing)}")
        print("Download/extract more images to include missing classes.")
        return 1

    n = args.per_class
    df_balanced = df.groupby("label", group_keys=False).sample(
        n=n,
        replace=args.replace,
        random_state=args.seed,
    ).reset_index(drop=True)
    df_balanced[["Image Index", "label"]].to_csv(args.out, index=False)

    print("Balanced counts:\n", df_balanced["label"].value_counts())
    print(f"Saved balanced labels: {args.out} (n={len(df_balanced)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
