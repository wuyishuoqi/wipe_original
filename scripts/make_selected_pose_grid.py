#!/usr/bin/env python3
"""Combine previously generated aligned samples into one comparison grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from visualize_pose_comparison import METHODS, ROOT, make_pose_comparison_grid


def _sample_directory(dataset: str, sample_index: int) -> Path:
  root = ROOT / "out" / "visualization" / dataset
  matches = list(root.glob(f"sample_*_index_{sample_index}"))
  if len(matches) != 1:
    raise FileNotFoundError(
      f"expected one generated {dataset} sample #{sample_index}, found {len(matches)}"
    )
  return matches[0]


def _load_sample(dataset: str, sample_index: int, row: int) -> dict:
  sample_dir = _sample_directory(dataset, sample_index)
  with open(sample_dir / "metadata.json", encoding="utf-8") as file:
    metadata = json.load(file)
  image = Image.open(sample_dir / "rgb.png").convert("RGB")
  keypoints = {
    method: np.load(
      sample_dir / f"{method.lower().replace(' ', '_')}.keypoints.npy"
    )
    for method in METHODS
  }
  return {
    "sample_index": sample_index,
    "sample_label": f"Sample {row}\n#{sample_index}",
    "dataset": dataset,
    "image": image,
    "visibility": np.ones(17, dtype=bool),
    "metadata": metadata,
    **keypoints,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--sample",
    action="append",
    required=True,
    metavar="DATASET:INDEX",
    help="Previously generated sample, in the required row order.",
  )
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()

  samples = []
  for row, value in enumerate(args.sample, start=1):
    dataset, separator, index = value.partition(":")
    if not separator:
      parser.error(f"invalid --sample value: {value}")
    samples.append(_load_sample(dataset, int(index), row))
  make_pose_comparison_grid(samples, args.output)


if __name__ == "__main__":
  main()
