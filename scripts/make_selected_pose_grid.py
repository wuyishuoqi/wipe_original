#!/usr/bin/env python3
"""Combine previously generated aligned samples into one comparison grid."""

from __future__ import annotations

import argparse
import json
import os
from io import BytesIO
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wipe-matplotlib-cache")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from visualize_pose_comparison import (
  METHODS,
  ROOT,
  draw_pose_on_black_canvas,
  draw_pose_on_image,
)


METHOD_ORDER = tuple(METHODS)

plt.rcParams.update({
  "font.family": "Arial",
  "font.size": 13,
  "axes.titlesize": 15,
  "pdf.fonttype": 42,
  "ps.fonttype": 42,
})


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


def make_method_grid(samples: list[dict], save_path: Path) -> None:
  n_methods = len(METHOD_ORDER)
  figure, axes = plt.subplots(
    len(samples),
    n_methods * 2,
    figsize=(4.4 * n_methods, 1.35 * len(samples) + 0.45),
    squeeze=False,
  )
  for sample_idx, sample in enumerate(samples):
    image = sample["image"]
    visibility = sample["visibility"]
    for method_col, method in enumerate(METHOD_ORDER):
      keypoints = sample[method]
      overlay = draw_pose_on_image(image, keypoints, visibility)
      skeleton = draw_pose_on_black_canvas(
        keypoints, image.width, image.height, visibility
      )
      left_axis = axes[sample_idx, method_col * 2]
      right_axis = axes[sample_idx, method_col * 2 + 1]
      left_axis.imshow(overlay)
      right_axis.imshow(skeleton)
      for axis in (left_axis, right_axis):
        axis.set_axis_off()

  figure.subplots_adjust(
    left=0.045,
    right=0.995,
    top=0.92,
    bottom=0.02,
    wspace=0.02,
    hspace=0.06,
  )
  for method_col, method in enumerate(METHOD_ORDER):
    left = axes[0, method_col * 2].get_position()
    right = axes[0, method_col * 2 + 1].get_position()
    figure.text(
      (left.x0 + right.x1) / 2,
      left.y1 + 0.015,
      method,
      ha="center",
      va="bottom",
      fontsize=16,
      fontfamily="Arial",
    )
  for sample_idx, sample in enumerate(samples):
    pos = axes[sample_idx, 0].get_position()
    figure.text(
      0.024,
      (pos.y0 + pos.y1) / 2,
      sample["sample_label"],
      ha="center",
      va="center",
      rotation=90,
      fontsize=12,
      fontfamily="Arial",
    )

  save_path.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(save_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
  figure.savefig(save_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
  plt.close(figure)


def _image_stream(image: Image.Image) -> BytesIO:
  stream = BytesIO()
  image.save(stream, format="PNG")
  stream.seek(0)
  return stream


def _add_textbox(
  slide,
  text: str,
  left: float,
  top: float,
  width: float,
  height: float,
  font_size: int,
  rotation: int = 0,
) -> None:
  shape = slide.shapes.add_textbox(
    Inches(left), Inches(top), Inches(width), Inches(height)
  )
  shape.rotation = rotation
  frame = shape.text_frame
  frame.clear()
  frame.margin_left = 0
  frame.margin_right = 0
  frame.margin_top = 0
  frame.margin_bottom = 0
  frame.vertical_anchor = MSO_ANCHOR.MIDDLE
  paragraph = frame.paragraphs[0]
  paragraph.text = text
  paragraph.alignment = PP_ALIGN.CENTER
  run = paragraph.runs[0]
  run.font.name = "Arial"
  run.font.size = Pt(font_size)


def make_powerpoint(samples: list[dict], save_path: Path) -> None:
  n_methods = len(METHOD_ORDER)
  left_margin = 0.56
  inner_gap = 0.04
  method_gap = 0.12
  column_width = 1.44
  pair_width = column_width * 2 + inner_gap
  image_height = column_width * 9 / 16
  title_height = 0.30
  row_gap = 0.10
  top_margin = 0.08
  bottom_margin = 0.08
  right_margin = 0.08

  slide_width = (
    left_margin
    + n_methods * pair_width
    + (n_methods - 1) * method_gap
    + right_margin
  )
  slide_height = (
    top_margin
    + title_height
    + len(samples) * image_height
    + max(0, len(samples) - 1) * row_gap
    + bottom_margin
  )

  presentation = Presentation()
  presentation.slide_width = Inches(slide_width)
  presentation.slide_height = Inches(slide_height)
  slide = presentation.slides.add_slide(presentation.slide_layouts[6])

  for method_col, method in enumerate(METHOD_ORDER):
    pair_left = left_margin + method_col * (pair_width + method_gap)
    _add_textbox(
      slide,
      method,
      pair_left,
      top_margin,
      pair_width,
      title_height,
      14,
    )

  for sample_idx, sample in enumerate(samples):
    sample_top = top_margin + title_height + sample_idx * (image_height + row_gap)
    _add_textbox(
      slide,
      sample["sample_label"],
      0.04,
      sample_top,
      0.46,
      image_height,
      11,
      rotation=270,
    )
    image = sample["image"]
    visibility = sample["visibility"]
    for method_col, method in enumerate(METHOD_ORDER):
      pair_left = left_margin + method_col * (pair_width + method_gap)
      keypoints = sample[method]
      pictures = (
        draw_pose_on_image(image, keypoints, visibility),
        draw_pose_on_black_canvas(
          keypoints, image.width, image.height, visibility
        ),
      )
      for view_idx, picture in enumerate(pictures):
        picture_left = pair_left + view_idx * (column_width + inner_gap)
        slide.shapes.add_picture(
          _image_stream(picture),
          Inches(picture_left),
          Inches(sample_top),
          width=Inches(column_width),
          height=Inches(image_height),
        )

  presentation.save(save_path.with_suffix(".pptx"))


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
  make_method_grid(samples, args.output)
  make_powerpoint(samples, args.output)


if __name__ == "__main__":
  main()
