#!/usr/bin/env python3
"""Zero-shot antenna robustness evaluation for Hreformer (RAF vs w/o RAF).

Follows the exact terminology and evaluation protocol of the Hreformer paper:
  - Models: "Hreformer" (full model with RAF) and "w/o RAF" (equal averaging)
  - Dataset: Desk validation split (26,239 samples)
  - Receive antennas: Rx 1, Rx 2, Rx 3 (1-indexed)
  - Primary metrics: PCK@0.20 and PCK@0.05 (5 decimal places), plus PCK@0.10
    and PCK@0.30, and relative drop (%) = (clean - corrupt) / clean * 100%.
  - Mechanism logging: RAF sample-dependent reliability weights alpha_i.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import config
import dataset as MyDataset
from model.hreformer_v10 import HreformerV10
from model.hreformer_v10_no_raf import HreformerV10NoRAF


MODEL_FULL = "Hreformer"
MODEL_NO_RAF = "w/o RAF"

THRESHOLDS = (0.05, 0.10, 0.20, 0.30)

JOINT_NAMES = (
  "Nose",
  "L.Eye",
  "R.Eye",
  "L.Ear",
  "R.Ear",
  "L.Shoulder",
  "R.Shoulder",
  "L.Elbow",
  "R.Elbow",
  "L.Wrist",
  "R.Wrist",
  "L.Hip",
  "R.Hip",
  "L.Knee",
  "R.Knee",
  "L.Ankle",
  "R.Ankle",
)


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  cleaned = {}
  for k, v in state_dict.items():
    if k.startswith("module."):
      cleaned[k[len("module.") :]] = v
    else:
      cleaned[k] = v
  return cleaned


def load_model(model_cls, weights_path: Path, device: torch.device) -> torch.nn.Module:
  model = model_cls(9, 17).to(device)
  state_dict = torch.load(weights_path, map_location="cpu")
  model.load_state_dict(strip_module_prefix(state_dict), strict=True)
  model.eval()
  return model


def preload_validation_data(
  dataset_dir: Path,
  val_idx_path: Path,
  n_timestep: int = 9,
  n_subcarrier: int = 114,
  csi_sub_dir: str = "mags",
  fusion: str = "none",
  num_workers: int = 8,
  stride: int = 1,
  max_samples: int | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
  """Load Desk validation CSI (Tx=0 slice), keypoints, and bbox norms into RAM."""
  full_dataset = MyDataset.TrainWpformer(
    dataset_dir,
    n_timestep,
    n_subcarrier,
    csi_sub_dir,
    fusion,
  )
  val_indices = np.load(val_idx_path)
  if stride > 1:
    val_indices = val_indices[::stride]
  if max_samples is not None and max_samples < len(val_indices):
    val_indices = val_indices[:max_samples]

  subset = Subset(full_dataset, val_indices)
  loader = DataLoader(
    subset,
    batch_size=128,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=False,
  )

  csi_chunks = []
  kp_chunks = []
  norm_chunks = []

  for x, keypoints_t, bbox in tqdm(loader, desc="Preloading Desk valset", leave=False):
    # Keep Tx=0 slice: [B, 9, 114, 1, 3] so x[:, :, :, 0, :] matches Hreformer.
    csi_chunks.append(x[:, :, :, 0:1, :].contiguous())
    kp_chunks.append(keypoints_t.numpy())
    bbox_np = bbox.numpy()
    norm = np.linalg.norm(bbox_np[:, 0] - bbox_np[:, 1], axis=1)
    norm = np.ones((bbox_np.shape[0], config.Global.nJoints), dtype=np.float32) * norm[:, np.newaxis]
    norm[norm == 0] = -1.0
    norm_chunks.append(norm)

  csi_all = torch.cat(csi_chunks, dim=0)
  kp_all = np.concatenate(kp_chunks, axis=0)
  norm_all = np.concatenate(norm_chunks, axis=0)
  return csi_all, kp_all, norm_all


def apply_input_corruption(
  x: torch.Tensor,
  mode: str,
  severity: float,
  antenna_idx: int,
  generator: torch.Generator,
) -> torch.Tensor:
  """Apply single-antenna corruption to `x[:, :, :, 0, antenna_idx]`."""
  if mode == "clean":
    return x

  out = x.clone()
  ant = out[:, :, :, 0, antenna_idx]  # [B, 9, 114]
  B, T, F = ant.shape

  if mode == "awgn":
    std = ant.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    noise = torch.randn(ant.shape, generator=generator, dtype=ant.dtype) * (severity * std)
    out[:, :, :, 0, antenna_idx] = ant + noise

  elif mode == "attenuation":
    # severity = signal gain factor g in [0, 1]; g=0 is antenna removal.
    out[:, :, :, 0, antenna_idx] = ant * severity

  elif mode == "subcarrier_mask":
    n_mask = max(1, int(round(F * severity)))
    starts = torch.randint(0, F - n_mask + 1, (B,), generator=generator)
    for b in range(B):
      s = int(starts[b].item())
      out[b, :, s : s + n_mask, 0, antenna_idx] = 0.0

  elif mode == "time_mask":
    n_mask = max(1, min(T, int(round(severity))))
    starts = torch.randint(0, T - n_mask + 1, (B,), generator=generator)
    for b in range(B):
      s = int(starts[b].item())
      out[b, s : s + n_mask, :, 0, antenna_idx] = 0.0

  else:
    raise ValueError(f"Unknown input corruption mode: {mode}")

  return out


def make_feature_corruption_hook(
  mode: str,
  severity: float,
  antenna_idx: int,
  generator: torch.Generator,
) -> Callable:
  """Forward pre-hook on `antenna_fusion` to perturb [B, 3, C, H, W] directly."""

  def hook(_module, inputs):
    (features,) = inputs
    out = features.clone()
    ant = out[:, antenna_idx]
    if mode == "feat_attenuation":
      out[:, antenna_idx] = ant * severity
    elif mode == "feat_awgn":
      std = ant.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
      noise = torch.randn(
        ant.shape, generator=generator, device="cpu", dtype=ant.dtype
      ).to(ant.device)
      out[:, antenna_idx] = ant + noise * (severity * std)
    else:
      raise ValueError(f"Unknown feature corruption mode: {mode}")
    return (out,)

  return hook


@torch.no_grad()
def evaluate_condition(
  model: torch.nn.Module,
  csi_all: torch.Tensor,
  kp_all: np.ndarray,
  norm_all: np.ndarray,
  device: torch.device,
  mode: str,
  severity: float,
  antenna_idx: int,
  batch_size: int = 256,
  seed: int = 2026,
  pck_thrs: tuple[float, ...] = THRESHOLDS,
  log_raf_weights: bool = False,
  use_amp: bool = False,
) -> dict:
  """Evaluate one model under one (mode, severity, antenna_idx) condition."""
  n_samples = csi_all.shape[0]
  gen = torch.Generator(device="cpu")
  gen.manual_seed(seed + antenna_idx * 9973)

  is_feature_mode = mode.startswith("feat_")
  handles = []

  raf_weight_sum = np.zeros(3, dtype=np.float64)
  raf_weight_count = 0

  if is_feature_mode:
    handles.append(
      model.antenna_fusion.register_forward_pre_hook(
        make_feature_corruption_hook(mode, severity, antenna_idx, gen)
      )
    )

  if log_raf_weights and hasattr(model.antenna_fusion, "antenna_weights"):
    def weight_hook(module, inputs):
      nonlocal raf_weight_sum, raf_weight_count
      (features,) = inputs
      w = module.antenna_weights(features).detach().float().cpu().numpy()
      raf_weight_sum += w.sum(axis=0)
      raf_weight_count += w.shape[0]

    handles.append(model.antenna_fusion.register_forward_pre_hook(weight_hook))

  correct_counts = {thr: np.zeros(config.Global.nJoints, dtype=np.int64) for thr in pck_thrs}
  valid_counts = np.zeros(config.Global.nJoints, dtype=np.int64)

  try:
    for start in range(0, n_samples, batch_size):
      end = min(start + batch_size, n_samples)
      x_batch = csi_all[start:end]
      if not is_feature_mode and mode != "clean":
        x_batch = apply_input_corruption(x_batch, mode, severity, antenna_idx, gen)

      if use_amp and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
          preds_t = model(x_batch.to(device, non_blocking=True))
      else:
        preds_t = model(x_batch.to(device, non_blocking=True))
      preds = preds_t.float().cpu().numpy()

      targets = kp_all[start:end]
      norm = norm_all[start:end]

      dists = np.linalg.norm(preds - targets, axis=2) / norm
      mask = dists >= 0
      valid_counts += mask.sum(axis=0)
      for thr in pck_thrs:
        correct_counts[thr] += (mask & (dists < thr)).sum(axis=0)
  finally:
    for h in handles:
      h.remove()

  metrics = {}
  per_joint_metrics = {}
  for thr in pck_thrs:
    key = f"PCK@{thr:.2f}"
    per_joint = correct_counts[thr] / np.maximum(valid_counts, 1)
    metrics[key] = float(per_joint.mean())
    per_joint_metrics[key] = {
      name: float(per_joint[j]) for j, name in enumerate(JOINT_NAMES)
    }

  result = {
    "metrics": metrics,
    "per_joint": per_joint_metrics,
  }
  if raf_weight_count > 0:
    result["alpha"] = (raf_weight_sum / raf_weight_count).tolist()
  return result


def build_conditions(preset: str = "paper") -> list[tuple[str, str, str, float]]:
  """Return list of (condition_id, display_name, mode, severity)."""
  if preset == "paper":
    return [
      ("clean", "Clean (unperturbed)", "clean", 0.0),
      # Single-antenna AWGN
      ("awgn_0.2", "AWGN (σ = 0.2)", "awgn", 0.2),
      ("awgn_0.5", "AWGN (σ = 0.5)", "awgn", 0.5),
      ("awgn_1.0", "AWGN (σ = 1.0)", "awgn", 1.0),
      # Single-antenna signal attenuation & channel removal
      ("atten_0.8", "Attenuation (g = 0.8)", "attenuation", 0.8),
      ("atten_0.5", "Attenuation (g = 0.5)", "attenuation", 0.5),
      ("atten_0.2", "Attenuation (g = 0.2)", "attenuation", 0.2),
      ("removal", "Antenna removal (g = 0.0)", "attenuation", 0.0),
      # Structured frequency/time corruptions
      ("subc_mask_30", "Subcarrier masking (30%)", "subcarrier_mask", 0.3),
      ("time_mask_3", "Temporal masking (3/9 frames)", "time_mask", 3.0),
      # Feature-level antenna removal (isolating RAF from DualToken)
      ("feat_removal", "Feature-level antenna removal", "feat_attenuation", 0.0),
    ]
  raise ValueError(f"Unknown preset: {preset}")


def rel_drop_pct(clean_val: float, corrupt_val: float) -> float:
  return (clean_val - corrupt_val) / clean_val * 100.0


def main():
  parser = argparse.ArgumentParser(description="Hreformer RAF vs w/o RAF robustness evaluation on Desk")
  parser.add_argument(
    "--dataset-dir",
    type=Path,
    default=Path("/home/teacher2/文档/desk-chair-350-parse-preprocess"),
  )
  parser.add_argument(
    "--raf-weights",
    type=Path,
    default=Path("out/train/model/HreformerV10/0/epoch-19/weights.pt"),
  )
  parser.add_argument(
    "--noraf-weights",
    type=Path,
    default=Path("out/train/model/HreformerV10NoRAF/0/epoch-19/weights.pt"),
  )
  parser.add_argument(
    "--val-idx",
    type=Path,
    default=Path("out/train/model/HreformerV10/0/valset.idx.npy"),
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path("out/stats/raf_robustness"),
  )
  parser.add_argument("--batch-size", type=int, default=256)
  parser.add_argument("--num-workers", type=int, default=8)
  parser.add_argument("--stride", type=int, default=1)
  parser.add_argument("--preset", choices=("paper",), default="paper")
  parser.add_argument("--amp", action="store_true", help="Use CUDA bfloat16 autocast")
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

  precision_tag = "bf16" if args.amp else "fp32"
  print(f"Dataset: Desk | Device: {device} | Precision: {precision_tag} | Stride: {args.stride}", flush=True)
  csi_all, kp_all, norm_all = preload_validation_data(
    dataset_dir=args.dataset_dir,
    val_idx_path=args.val_idx,
    num_workers=args.num_workers,
    stride=args.stride,
  )
  print(f"Loaded {csi_all.shape[0]} Desk validation samples, CSI shape={tuple(csi_all.shape)}", flush=True)

  models = {
    MODEL_FULL: load_model(HreformerV10, args.raf_weights, device),
    MODEL_NO_RAF: load_model(HreformerV10NoRAF, args.noraf_weights, device),
  }

  conditions = build_conditions(args.preset)
  full_results: dict = {
    "meta": {
      "dataset": "Desk",
      "dataset_dir": str(args.dataset_dir),
      "models": {
        MODEL_FULL: str(args.raf_weights),
        MODEL_NO_RAF: str(args.noraf_weights),
      },
      "val_idx": str(args.val_idx),
      "precision": precision_tag,
      "stride": int(args.stride),
      "preset": args.preset,
      "n_samples": int(csi_all.shape[0]),
      "antennas": ["Rx 1", "Rx 2", "Rx 3"],
    },
    "conditions": {},
  }

  summary_rows = []
  clean_ref: dict[str, dict[str, float]] = {}

  stem = f"desk_raf_robustness_{args.preset}_{precision_tag}_n{csi_all.shape[0]}"
  json_path = args.out_dir / f"{stem}.json"
  csv_path = args.out_dir / f"{stem}.csv"

  for cond_id, display_name, mode, severity in conditions:
    antennas = [0] if mode == "clean" else [0, 1, 2]
    full_results["conditions"][cond_id] = {
      "display_name": display_name,
      "mode": mode,
      "severity": severity,
      "models": {},
    }

    for model_name, model in models.items():
      per_ant = {}
      for ant in antennas:
        ant_label = "Clean" if mode == "clean" else f"Rx {ant + 1}"
        res = evaluate_condition(
          model=model,
          csi_all=csi_all,
          kp_all=kp_all,
          norm_all=norm_all,
          device=device,
          mode=mode,
          severity=severity,
          antenna_idx=ant,
          batch_size=args.batch_size,
          log_raf_weights=(model_name == MODEL_FULL),
          use_amp=args.amp,
        )
        per_ant[ant_label] = res

      first_key = next(iter(per_ant))
      agg_metrics = {}
      for metric_name in per_ant[first_key]["metrics"]:
        vals = [per_ant[k]["metrics"][metric_name] for k in per_ant]
        agg_metrics[metric_name] = {
          "mean": float(np.mean(vals)),
          "std": float(np.std(vals)),
        }

      # Aggregate per-joint PCK across the 3 corrupted receive paths
      agg_joint = {}
      for metric_name in per_ant[first_key]["per_joint"]:
        agg_joint[metric_name] = {
          jname: float(np.mean([per_ant[k]["per_joint"][metric_name][jname] for k in per_ant]))
          for jname in JOINT_NAMES
        }

      agg_alpha = None
      if model_name == MODEL_FULL:
        if mode == "clean":
          a_clean = per_ant["Clean"]["alpha"]
          agg_alpha = {
            "clean_alpha": {"Rx 1": a_clean[0], "Rx 2": a_clean[1], "Rx 3": a_clean[2]},
            "corrupted_alpha_mean": float(np.mean(a_clean)),
            "healthy_alpha_mean": float(np.mean(a_clean)),
          }
        else:
          corrupt_ws = []
          healthy_ws = []
          per_ant_alpha = {}
          for ant in antennas:
            ant_label = f"Rx {ant + 1}"
            w = per_ant[ant_label]["alpha"]
            per_ant_alpha[ant_label] = {"Rx 1": w[0], "Rx 2": w[1], "Rx 3": w[2]}
            corrupt_ws.append(w[ant])
            healthy_ws.extend([w[j] for j in range(3) if j != ant])
          agg_alpha = {
            "per_corrupted_antenna": per_ant_alpha,
            "corrupted_alpha_mean": float(np.mean(corrupt_ws)),
            "healthy_alpha_mean": float(np.mean(healthy_ws)),
          }

      if mode == "clean":
        clean_ref[model_name] = {k: v["mean"] for k, v in agg_metrics.items()}

      full_results["conditions"][cond_id]["models"][model_name] = {
        "per_antenna": per_ant,
        "aggregate": agg_metrics,
        "aggregate_per_joint": agg_joint,
        "raf_alpha": agg_alpha,
      }

    raf_agg = full_results["conditions"][cond_id]["models"][MODEL_FULL]["aggregate"]
    noraf_agg = full_results["conditions"][cond_id]["models"][MODEL_NO_RAF]["aggregate"]
    raf_alpha = full_results["conditions"][cond_id]["models"][MODEL_FULL]["raf_alpha"]

    row = {
      "Condition ID": cond_id,
      "Condition": display_name,
      "Hreformer PCK@0.20": raf_agg["PCK@0.20"]["mean"],
      "Hreformer PCK@0.20 relative drop (%)": rel_drop_pct(
        clean_ref[MODEL_FULL]["PCK@0.20"], raf_agg["PCK@0.20"]["mean"]
      ),
      "w/o RAF PCK@0.20": noraf_agg["PCK@0.20"]["mean"],
      "w/o RAF PCK@0.20 relative drop (%)": rel_drop_pct(
        clean_ref[MODEL_NO_RAF]["PCK@0.20"], noraf_agg["PCK@0.20"]["mean"]
      ),
      "Hreformer PCK@0.05": raf_agg["PCK@0.05"]["mean"],
      "Hreformer PCK@0.05 relative drop (%)": rel_drop_pct(
        clean_ref[MODEL_FULL]["PCK@0.05"], raf_agg["PCK@0.05"]["mean"]
      ),
      "w/o RAF PCK@0.05": noraf_agg["PCK@0.05"]["mean"],
      "w/o RAF PCK@0.05 relative drop (%)": rel_drop_pct(
        clean_ref[MODEL_NO_RAF]["PCK@0.05"], noraf_agg["PCK@0.05"]["mean"]
      ),
      "Hreformer PCK@0.10": raf_agg["PCK@0.10"]["mean"],
      "w/o RAF PCK@0.10": noraf_agg["PCK@0.10"]["mean"],
      "Hreformer PCK@0.30": raf_agg["PCK@0.30"]["mean"],
      "w/o RAF PCK@0.30": noraf_agg["PCK@0.30"]["mean"],
      "RAF alpha_corrupted": raf_alpha["corrupted_alpha_mean"],
      "RAF alpha_healthy": raf_alpha["healthy_alpha_mean"],
    }
    summary_rows.append(row)

    print(
      f"[{display_name:30s}] "
      f"PCK@0.20: Hreformer {row['Hreformer PCK@0.20']:.5f} (-{row['Hreformer PCK@0.20 relative drop (%)']:.2f}%) | "
      f"w/o RAF {row['w/o RAF PCK@0.20']:.5f} (-{row['w/o RAF PCK@0.20 relative drop (%)']:.2f}%) || "
      f"PCK@0.05: Hreformer {row['Hreformer PCK@0.05']:.5f} (-{row['Hreformer PCK@0.05 relative drop (%)']:.2f}%) | "
      f"w/o RAF {row['w/o RAF PCK@0.05']:.5f} (-{row['w/o RAF PCK@0.05 relative drop (%)']:.2f}%) || "
      f"alpha_bad={row['RAF alpha_corrupted']:.3f}, alpha_ok={row['RAF alpha_healthy']:.3f}",
      flush=True,
    )

    with open(json_path, "w", encoding="utf-8") as f:
      json.dump(full_results, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
      writer.writeheader()
      writer.writerows(summary_rows)

  print(f"\nSaved full JSON to {json_path}", flush=True)
  print(f"Saved summary CSV to {csv_path}", flush=True)


if __name__ == "__main__":
  main()
