#!/usr/bin/env python3
"""Create paper-ready qualitative pose comparisons on aligned samples."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wipe-matplotlib-cache")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

import config
import dataset as dataset_module
import model.my as model_module

warnings.filterwarnings(
  "ignore",
  message="The parameter 'pretrained' is deprecated",
  category=UserWarning,
)
warnings.filterwarnings(
  "ignore",
  message="Arguments other than a weight enum",
  category=UserWarning,
)


COCO_KEYPOINTS = (
  "nose", "left_eye", "right_eye", "left_ear", "right_ear",
  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
  "left_wrist", "right_wrist", "left_hip", "right_hip",
  "left_knee", "right_knee", "left_ankle", "right_ankle",
)

COCO_SKELETON = (
  (0, 1), (0, 2), (1, 3), (2, 4),
  (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
  (5, 11), (6, 12), (11, 12),
  (11, 13), (13, 15), (12, 14), (14, 16),
  (3, 5), (4, 6),
)

METHODS = ("Ground Truth", "Hreformer", "WPFormer", "WiSPPN", "WPNet")
EDGE_COLORS = (
  "#f6c445", "#f6c445", "#f6c445", "#f6c445",
  "#52b788", "#25a9e0", "#25a9e0", "#f28e2b", "#f28e2b",
  "#25a9e0", "#f28e2b", "#52b788",
  "#25a9e0", "#25a9e0", "#f28e2b", "#f28e2b",
  "#25a9e0", "#f28e2b",
)


@dataclass(frozen=True)
class DatasetSpec:
  path: Path
  run: int


DATASETS = {
  "Desk": DatasetSpec(
    Path("/home/teacher2/文档/desk-chair-350-parse-preprocess"), 0
  ),
  "Noostruct": DatasetSpec(Path("/home/teacher2/文档/noostruct-dataset"), 1),
  "Obstacle": DatasetSpec(
    Path("/home/teacher2/文档/obstacle-no-zhedang"), 2
  ),
}

MODEL_SPECS = {
  "Hreformer": ("HreformerV10", "HreformerV10"),
  "WPFormer": ("Wpformer", "Wpformer"),
  "WiSPPN": ("Wisppn", "Wisppn"),
  "WPNet": ("Wpnet", "Wpnet"),
}


def _strip_data_parallel(state_dict: dict) -> dict:
  return {
    key.removeprefix("module."): value
    for key, value in state_dict.items()
  }


def _load_model(method: str, checkpoint: Path, device: torch.device):
  class_name, _ = MODEL_SPECS[method]
  model = getattr(model_module, class_name)(114, 18)
  state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
  model.load_state_dict(_strip_data_parallel(state_dict), strict=True)
  return model.to(device).eval()


def _decode_prediction(method: str, output: torch.Tensor) -> torch.Tensor:
  if method == "WiSPPN":
    # WiSPPN emits [B, 2, 18, 18]; node 17 is its extra neck joint.
    return torch.diagonal(output, dim1=-2, dim2=-1).transpose(-2, -1)[:, :17]
  if output.ndim != 3 or output.shape[1:] != (17, 2):
    raise ValueError(f"unexpected {method} output shape: {tuple(output.shape)}")
  return output


def _predict(
  method: str,
  checkpoint: Path,
  inputs: np.ndarray,
  device: torch.device,
  batch_size: int,
) -> np.ndarray:
  model = _load_model(method, checkpoint, device)
  outputs = []
  with torch.inference_mode():
    for start in range(0, len(inputs), batch_size):
      batch = torch.from_numpy(inputs[start:start + batch_size]).to(device)
      outputs.append(_decode_prediction(method, model(batch)).cpu().numpy())
  del model
  if device.type == "cuda":
    torch.cuda.empty_cache()
  return np.concatenate(outputs, axis=0)


def keypoints_to_pixel(
  keypoints: np.ndarray,
  image_size: tuple[int, int],
) -> np.ndarray:
  """Invert the exact coordinate scaling used by TrainWpformer."""
  keypoints = np.asarray(keypoints, dtype=np.float64)
  if keypoints.shape != (17, 2):
    raise ValueError(f"expected keypoints [17, 2], got {keypoints.shape}")
  scale = np.asarray(config.Global.scaleFactor, dtype=np.float64)
  pixels = keypoints / scale
  width, height = image_size
  origin_height, origin_width = config.Global.originRes
  pixels *= np.asarray((width / origin_width, height / origin_height))
  return pixels


def _point_valid(point: np.ndarray, width: int, height: int) -> bool:
  return bool(
    np.isfinite(point).all()
    and 0 <= point[0] < width
    and 0 <= point[1] < height
  )


def _draw_pose(
  image: Image.Image,
  keypoints: np.ndarray,
  visibility: np.ndarray | None = None,
) -> Image.Image:
  canvas = image.convert("RGB").copy()
  draw = ImageDraw.Draw(canvas)
  width, height = canvas.size
  line_width = max(4, round(min(width, height) / 180))
  radius = max(5, round(min(width, height) / 170))
  visibility = (
    np.ones(17, dtype=bool) if visibility is None else visibility.astype(bool)
  )

  for edge_idx, (start, end) in enumerate(COCO_SKELETON):
    if not visibility[start] or not visibility[end]:
      continue
    p1, p2 = keypoints[start], keypoints[end]
    if _point_valid(p1, width, height) and _point_valid(p2, width, height):
      draw.line(
        (tuple(p1), tuple(p2)),
        fill=EDGE_COLORS[edge_idx],
        width=line_width,
      )

  for joint_idx, point in enumerate(keypoints):
    if not visibility[joint_idx] or not _point_valid(point, width, height):
      continue
    x, y = point
    color = "#25a9e0" if "left" in COCO_KEYPOINTS[joint_idx] else "#f28e2b"
    if joint_idx == 0:
      color = "#f6c445"
    draw.ellipse(
      (x - radius, y - radius, x + radius, y + radius),
      fill=color,
      outline="white",
      width=max(1, line_width // 2),
    )
  return canvas


def draw_pose_on_image(
  image: Image.Image,
  keypoints: np.ndarray,
  visibility: np.ndarray | None = None,
) -> Image.Image:
  return _draw_pose(image, keypoints, visibility)


def draw_pose_on_black_canvas(
  keypoints: np.ndarray,
  width: int,
  height: int,
  visibility: np.ndarray | None = None,
) -> Image.Image:
  return _draw_pose(Image.new("RGB", (width, height), "black"), keypoints, visibility)


def make_dual_view(
  rgb_image: Image.Image,
  keypoints: np.ndarray,
  visibility: np.ndarray | None = None,
) -> Image.Image:
  overlay = draw_pose_on_image(rgb_image, keypoints, visibility)
  skeleton = draw_pose_on_black_canvas(
    keypoints, rgb_image.width, rgb_image.height, visibility
  )
  gap = max(4, rgb_image.width // 240)
  result = Image.new(
    "RGB", (overlay.width + skeleton.width + gap, overlay.height), "white"
  )
  result.paste(overlay, (0, 0))
  result.paste(skeleton, (overlay.width + gap, 0))
  return result


def make_pose_comparison_row(
  rgb_image: Image.Image,
  gt_keypoints: np.ndarray,
  hreformer_pred: np.ndarray,
  wpformer_pred: np.ndarray,
  wisppn_pred: np.ndarray,
  visibility: np.ndarray | None = None,
  wpnet_pred: np.ndarray | None = None,
) -> Image.Image:
  predictions = [gt_keypoints, hreformer_pred, wpformer_pred, wisppn_pred]
  if wpnet_pred is not None:
    predictions.append(wpnet_pred)
  views = [
    make_dual_view(rgb_image, points, visibility)
    for points in predictions
  ]
  gap = max(8, rgb_image.width // 120)
  result = Image.new(
    "RGB",
    (sum(view.width for view in views) + gap * (len(views) - 1), rgb_image.height),
    "white",
  )
  x = 0
  for view in views:
    result.paste(view, (x, 0))
    x += view.width + gap
  return result


def make_pose_comparison_grid(samples: list[dict], save_path: Path):
  rows = len(samples)
  n_methods = len(METHODS)
  figure, axes = plt.subplots(
    rows, n_methods * 2, figsize=(5.0 * n_methods, 1.45 * rows + 0.35), squeeze=False
  )
  for row, sample in enumerate(samples):
    image = sample["image"]
    visibility = sample["visibility"]
    for method_idx, method in enumerate(METHODS):
      keypoints = sample[method]
      overlay = draw_pose_on_image(image, keypoints, visibility)
      skeleton = draw_pose_on_black_canvas(
        keypoints, image.width, image.height, visibility
      )
      axes[row, method_idx * 2].imshow(overlay)
      axes[row, method_idx * 2 + 1].imshow(skeleton)
    for axis in axes[row]:
      axis.set_axis_off()

  figure.subplots_adjust(
    left=0.036, right=0.995, top=0.93, bottom=0.02, wspace=0.018, hspace=0.04
  )
  for method_idx, method in enumerate(METHODS):
    left = axes[0, method_idx * 2].get_position()
    right = axes[0, method_idx * 2 + 1].get_position()
    figure.text(
      (left.x0 + right.x1) / 2,
      left.y1 + 0.015,
      method,
      ha="center",
      va="bottom",
      fontsize=14,
    )
  for row, sample in enumerate(samples):
    position = axes[row, 0].get_position()
    figure.text(
      0.030,
      (position.y0 + position.y1) / 2,
      sample.get(
        "sample_label", f"Sample {row + 1}\n#{sample['sample_index']}"
      ),
      ha="right",
      va="center",
      rotation=90,
      fontsize=9,
    )
  save_path.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(save_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
  figure.savefig(save_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
  plt.close(figure)


def _frame_path(csi_path: Path) -> Path:
  frame_dir = csi_path.parent.parent / config.Pre.parsedFramesDir
  candidates = list(frame_dir.glob(csi_path.stem + ".*"))
  if len(candidates) != 1:
    raise FileNotFoundError(
      f"expected one RGB frame for {csi_path}, found {len(candidates)}"
    )
  return candidates[0]


def _common_validation_indices(run_dirs: dict[str, Path]) -> np.ndarray:
  indices = {
    method: np.load(run_dir / "valset.idx.npy")
    for method, run_dir in run_dirs.items()
  }
  reference = indices["Hreformer"]
  for method, values in indices.items():
    if not np.array_equal(reference, values):
      raise ValueError(f"validation indices differ for Hreformer and {method}")
  return reference.astype(int)


def _load_inputs(dataset, indices: np.ndarray) -> np.ndarray:
  return np.stack([dataset._getCsi(int(index)) for index in indices])


def _auto_select(
  indices: np.ndarray,
  gt_model: np.ndarray,
  gt_confidence: np.ndarray,
  bboxes: np.ndarray,
  predictions: dict[str, np.ndarray],
  count: int,
  score_quantile: float,
) -> tuple[np.ndarray, pd.DataFrame]:
  diagonal = np.linalg.norm(bboxes[:, 0] - bboxes[:, 1], axis=1).clip(1e-6)
  joint_errors = {
    method: np.linalg.norm(values - gt_model, axis=2) / diagonal[:, None]
    for method, values in predictions.items()
  }
  hre = joint_errors["Hreformer"]
  competitor = (joint_errors["WPFormer"] + joint_errors["WiSPPN"]) / 2
  overall_gain = (competitor - hre).mean(axis=1)
  arm_gain = (competitor[:, [7, 8, 9, 10]] - hre[:, [7, 8, 9, 10]]).mean(axis=1)
  leg_gain = (competitor[:, [13, 14, 15, 16]] - hre[:, [13, 14, 15, 16]]).mean(axis=1)
  difficulty = hre.mean(axis=1)

  model_mean_errors = np.stack([
    joint_errors[method].mean(axis=1)
    for method in ("Hreformer", "WPFormer", "WiSPPN")
  ], axis=1)
  lower = np.quantile(model_mean_errors, 0.10, axis=0)
  upper = np.quantile(model_mean_errors, 0.85, axis=0)
  wins_both = (
    (difficulty < model_mean_errors[:, 1])
    & (difficulty < model_mean_errors[:, 2])
  )
  accurate_hre = difficulty <= np.quantile(difficulty, 0.60)
  representative = np.all(
    (model_mean_errors >= lower) & (model_mean_errors <= upper), axis=1
  ) & wins_both & accurate_hre

  # MMPose annotations are pseudo labels. Avoid samples whose apparent
  # prediction error is actually caused by unreliable reference joints.
  reliable_gt = gt_confidence.min(axis=1) >= 0.7
  representative &= reliable_gt
  if representative.sum() < count:
    representative = (
      wins_both
      & (difficulty <= np.quantile(difficulty, 0.75))
      & (gt_confidence.min(axis=1) >= 0.5)
    )
  if representative.sum() < count:
    representative = wins_both & (gt_confidence.min(axis=1) >= 0.3)

  scores = {
    "regular": overall_gain - np.abs(difficulty - np.median(difficulty)),
    "arm": arm_gain - 0.25 * difficulty,
    "leg": leg_gain - 0.25 * difficulty,
    "complex": overall_gain + 0.5 * (arm_gain + leg_gain) - 0.25 * difficulty,
  }
  selected = []
  reasons = []
  for reason in ("regular", "arm", "leg", "complex")[:count]:
    available = representative & ~np.isin(indices, selected)
    positions = np.flatnonzero(available)
    if len(positions) == 0:
      positions = np.flatnonzero(~np.isin(indices, selected))
    values = scores[reason][positions]
    # Select a visible but non-maximum gap to avoid extreme failure cases.
    target = np.quantile(values, score_quantile)
    position = int(positions[np.argmin(np.abs(values - target))])
    selected.append(int(indices[position]))
    reasons.append((position, reason))

  rows = []
  for position, reason in reasons:
    rows.append({
      "Sample Index": int(indices[position]),
      "Role": reason,
      "Hreformer Mean Error": difficulty[position],
      "WPFormer Mean Error": joint_errors["WPFormer"][position].mean(),
      "WiSPPN Mean Error": joint_errors["WiSPPN"][position].mean(),
      **(
        {"WPNet Mean Error": joint_errors["WPNet"][position].mean()}
        if "WPNet" in joint_errors
        else {}
      ),
      "Overall Gain": overall_gain[position],
      "Arm Gain": arm_gain[position],
      "Leg Gain": leg_gain[position],
      "GT Min Confidence": gt_confidence[position].min(),
      "GT Mean Confidence": gt_confidence[position].mean(),
    })
  return np.asarray(selected, dtype=int), pd.DataFrame(rows)


def _checkpoint_paths(dataset_spec: DatasetSpec, epoch: int) -> tuple[dict, dict]:
  run_dirs = {}
  checkpoints = {}
  for method, (_, folder) in MODEL_SPECS.items():
    run_dir = ROOT / "out" / "train" / "model" / folder / str(dataset_spec.run)
    checkpoint = run_dir / f"epoch-{epoch}" / "weights.pt"
    if not checkpoint.is_file():
      raise FileNotFoundError(checkpoint)
    run_dirs[method] = run_dir
    checkpoints[method] = checkpoint
  return run_dirs, checkpoints


def _resolve_device(value: str) -> torch.device:
  if value == "auto":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
  device = torch.device(value)
  if device.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA was requested but is unavailable")
  return device


def main():
  parser = argparse.ArgumentParser(
    description="Generate aligned Ground Truth/Hreformer/WPFormer/WiSPPN/WPNet pose figures."
  )
  parser.add_argument("--dataset", choices=DATASETS, default="Desk")
  parser.add_argument("--epoch", type=int, default=19)
  parser.add_argument("--sample-indices", type=int, nargs="+")
  parser.add_argument("--sample-count", type=int, choices=range(1, 5), default=4)
  parser.add_argument("--candidate-count", type=int, default=128)
  parser.add_argument(
    "--selection-quantile",
    type=float,
    default=0.75,
    help="Quantile of the eligible Hreformer advantage used for sample selection.",
  )
  parser.add_argument("--batch-size", type=int, default=8)
  parser.add_argument("--device", default="auto")
  parser.add_argument("--output-dir", type=Path)
  args = parser.parse_args()
  if not 0 <= args.selection_quantile <= 1:
    parser.error("--selection-quantile must be between 0 and 1")

  dataset_spec = DATASETS[args.dataset]
  output_dir = args.output_dir or ROOT / "out" / "visualization" / args.dataset
  run_dirs, checkpoints = _checkpoint_paths(dataset_spec, args.epoch)
  validation_indices = _common_validation_indices(run_dirs)
  validation_set = set(validation_indices.tolist())
  dataset = dataset_module.TrainWpformer(
    dataset_spec.path, 9, 114, config.Pre.parsedSyncedMagDir, "none"
  )
  device = _resolve_device(args.device)

  if args.sample_indices:
    selected_indices = np.asarray(args.sample_indices, dtype=int)
    invalid = [int(index) for index in selected_indices if index not in validation_set]
    if invalid:
      raise ValueError(f"sample indices are not in the common validation set: {invalid}")
    inference_indices = selected_indices
    selection_table = pd.DataFrame({
      "Sample Index": selected_indices,
      "Role": "manual",
    })
  else:
    candidate_count = min(args.candidate_count, len(validation_indices))
    positions = np.linspace(
      0, len(validation_indices) - 1, candidate_count, dtype=int
    )
    inference_indices = validation_indices[positions]
    selected_indices = None
    selection_table = None

  inputs = _load_inputs(dataset, inference_indices)
  predictions = {
    method: _predict(method, checkpoints[method], inputs, device, args.batch_size)
    for method in MODEL_SPECS
  }

  gt_raw = [dataset._getKeypointsFromMmpose(int(index)) for index in inference_indices]
  gt_model = np.stack([
    values[:, 1:3] * np.asarray(config.Global.scaleFactor)
    for values in gt_raw
  ]).astype(np.float32)
  gt_confidence = np.stack([values[:, 0] for values in gt_raw])
  bboxes = np.stack([
    dataset._getDetectron2(int(index))[0] for index in inference_indices
  ])

  if selected_indices is None:
    selected_indices, selection_table = _auto_select(
      inference_indices,
      gt_model,
      gt_confidence,
      bboxes,
      predictions,
      args.sample_count,
      args.selection_quantile,
    )

  position_by_index = {
    int(index): position for position, index in enumerate(inference_indices)
  }
  samples = []
  output_dir.mkdir(parents=True, exist_ok=True)
  for row, sample_index in enumerate(selected_indices, start=1):
    position = position_by_index[int(sample_index)]
    csi_path = dataset.getCsiPath(int(sample_index))
    image_path = _frame_path(csi_path)
    mmpose_path = dataset._getMmposePath(int(sample_index))
    if not (csi_path.stem == image_path.stem == mmpose_path.stem):
      raise ValueError(
        f"unaligned CSI/RGB/MMPose files for sample {sample_index}"
      )
    image = Image.open(image_path).convert("RGB")
    visibility = np.asarray(gt_raw[position][:, 0] > config.Train.mmposeThr)
    pixel_predictions = {
      method: keypoints_to_pixel(values[position], image.size)
      for method, values in predictions.items()
    }
    sample = {
      "sample_index": int(sample_index),
      "image": image,
      "visibility": visibility,
      "Ground Truth": np.asarray(gt_raw[position][:, 1:3]),
      **pixel_predictions,
    }
    samples.append(sample)

    sample_dir = output_dir / f"sample_{row:03d}_index_{sample_index}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
      stem = method.lower().replace(" ", "_")
      make_dual_view(image, sample[method], visibility).save(
        sample_dir / f"{stem}.png"
      )
      np.save(sample_dir / f"{stem}.keypoints.npy", sample[method])
      if method != "Ground Truth":
        np.save(
          sample_dir / f"{stem}.model_coords.npy",
          predictions[method][position],
        )
    image.save(sample_dir / "rgb.png")
    with open(sample_dir / "metadata.json", "w", encoding="utf-8") as file:
      json.dump({
        "sample_index": int(sample_index),
        "csi_path": str(csi_path),
        "rgb_path": str(image_path),
        "mmpose_path": str(mmpose_path),
        "gt_min_confidence": float(gt_raw[position][:, 0].min()),
        "gt_mean_confidence": float(gt_raw[position][:, 0].mean()),
        "image_size": image.size,
        "epoch": args.epoch,
      }, file, ensure_ascii=False, indent=2)

  selection_table.to_csv(output_dir / "selected_samples.csv", index=False)
  make_pose_comparison_grid(samples, output_dir / "pose_comparison_grid")

  with open(output_dir / "manifest.json", "w", encoding="utf-8") as file:
    json.dump({
      "dataset": args.dataset,
      "dataset_path": str(dataset_spec.path),
      "epoch": args.epoch,
      "coordinate_protocol": (
        "GT uses original RGB pixels; predictions invert config.Global.scaleFactor"
      ),
      "sample_indices": [int(value) for value in selected_indices],
      "checkpoints": {key: str(value) for key, value in checkpoints.items()},
      "coco_keypoints": COCO_KEYPOINTS,
      "coco_skeleton": COCO_SKELETON,
    }, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
  main()
