#!/usr/bin/env python3
"""Generate IEEE-style figures and LaTeX table for Hreformer RAF robustness.

Matches the exact naming, typography, colors, and formatting of the Hreformer
manuscript (Table III, Fig. 5, and Fig. 6):
  - Models: Hreformer (full model, #c62828) vs w/o RAF (equal averaging, #1565c0)
  - Dataset: Desk (26,239 validation samples)
  - Metrics: PCK@0.20 and PCK@0.05 (5 decimals in tables; % ticks in figures)
  - Antennas: Rx 1, Rx 2, Rx 3 (1-indexed), RAF weights: alpha_1, alpha_2, alpha_3
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/wipe-matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np


plt.rcParams.update({
  "font.family": "Arial",
  "font.size": 11,
  "axes.labelsize": 12,
  "axes.titlesize": 12.5,
  "xtick.labelsize": 10.5,
  "ytick.labelsize": 10.5,
  "legend.fontsize": 10.5,
  "pdf.fonttype": 42,
  "ps.fonttype": 42,
})

COLOR_FULL = "#c62828"
COLOR_NORAF = "#1565c0"
COLOR_HEALTHY = "#2e7d32"
COLOR_CORRUPT = "#c62828"


def rel_drop(clean: float, val: float) -> float:
  return (clean - val) / clean * 100.0


def plot_degradation_curves(data: dict, out_dir: Path):
  conds = data["conditions"]

  # Attenuation / removal sequence
  atten_ids = ["clean", "atten_0.8", "atten_0.5", "atten_0.2", "removal"]
  atten_labels = ["1.0\n(Clean)", "0.8", "0.5", "0.2", "0.0\n(Removed)"]
  atten_x = np.arange(len(atten_ids))

  # AWGN sequence
  awgn_ids = ["clean", "awgn_0.2", "awgn_0.5", "awgn_1.0"]
  awgn_labels = ["0.0\n(Clean)", "0.2", "0.5", "1.0"]
  awgn_x = np.arange(len(awgn_ids))

  fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), dpi=300)

  panels = [
    (axes[0, 0], atten_x, atten_ids, atten_labels, "PCK@0.20", "Gain factor $g$", "(a) Signal attenuation & removal: PCK@0.20"),
    (axes[0, 1], atten_x, atten_ids, atten_labels, "PCK@0.05", "Gain factor $g$", "(b) Signal attenuation & removal: PCK@0.05"),
    (axes[1, 0], awgn_x, awgn_ids, awgn_labels, "PCK@0.20", r"Noise level $\sigma$", "(c) Single-antenna AWGN: PCK@0.20"),
    (axes[1, 1], awgn_x, awgn_ids, awgn_labels, "PCK@0.05", r"Noise level $\sigma$", "(d) Single-antenna AWGN: PCK@0.05"),
  ]

  for ax, x, ids, labels, metric, xlabel, title in panels:
    y_full = [conds[cid]["models"]["Hreformer"]["aggregate"][metric]["mean"] * 100.0 for cid in ids]
    y_noraf = [conds[cid]["models"]["w/o RAF"]["aggregate"][metric]["mean"] * 100.0 for cid in ids]

    ax.plot(
      x, y_full, color=COLOR_FULL, linestyle="-", marker="o",
      linewidth=2.0, markersize=5.5, label="Hreformer (Ours)"
    )
    ax.plot(
      x, y_noraf, color=COLOR_NORAF, linestyle="--", marker="s",
      linewidth=2.0, markersize=5.5, label="w/o RAF"
    )

    # Annotate end point cleanly without touching curve
    for xi, yf, yn in [(x[-1], y_full[-1], y_noraf[-1])]:
      ax.annotate(
        f"{yf:.2f}%", (xi, yf), textcoords="offset points", xytext=(0, 9),
        ha="right", fontsize=9.5, color=COLOR_FULL, fontweight="bold"
      )
      ax.annotate(
        f"{yn:.2f}%", (xi, yn), textcoords="offset points", xytext=(0, -14),
        ha="right", fontsize=9.5, color=COLOR_NORAF
      )

    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ymin = min(min(y_full), min(y_noraf))
    ymax = max(max(y_full), max(y_noraf))
    pad = max(0.8, (ymax - ymin) * 0.25)
    lo = max(0.0, ymin - pad)
    hi = min(100.2, ymax + pad * 0.85)
    ax.set_ylim(lo, hi)
    decimals = 1 if (hi - lo) < 4.5 else 0
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=decimals))
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

  fig.tight_layout(w_pad=2.2, h_pad=2.2)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"desk_raf_robustness_curves.{ext}", bbox_inches="tight")
  plt.close(fig)


def plot_reliability_weights(data: dict, out_dir: Path):
  conds = data["conditions"]

  bar_ids = [
    ("clean", "Clean"),
    ("awgn_0.5", "AWGN\n(σ=0.5)"),
    ("awgn_1.0", "AWGN\n(σ=1.0)"),
    ("atten_0.5", "Atten.\n(g=0.5)"),
    ("removal", "Antenna\nremoved"),
    ("subc_mask_30", "Subcarrier\nmask 30%"),
    ("time_mask_3", "Temporal\nmask 3/9"),
  ]

  x = np.arange(len(bar_ids))
  w_bad = [conds[cid]["models"]["Hreformer"]["raf_alpha"]["corrupted_alpha_mean"] for cid, _ in bar_ids]
  w_ok = [conds[cid]["models"]["Hreformer"]["raf_alpha"]["healthy_alpha_mean"] for cid, _ in bar_ids]

  fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11.0, 4.0), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]}
  )

  width = 0.35
  b1 = ax1.bar(
    x - width / 2, w_bad, width=width, color=COLOR_CORRUPT, alpha=0.88,
    label=r"Corrupted antenna ($\bar{\alpha}_{\mathrm{corrupt}}$)"
  )
  b2 = ax1.bar(
    x + width / 2, w_ok, width=width, color=COLOR_HEALTHY, alpha=0.88,
    label=r"Unperturbed antennas ($\bar{\alpha}_{\mathrm{healthy}}$)"
  )
  ax1.axhline(1.0 / 3.0, color="#555555", linestyle="--", linewidth=1.2, label="Equal weight (1/3)")

  for idx_bar in range(len(bar_ids)):
    if idx_bar == 0:
      ax1.text(
        x[0], w_ok[0] + 0.008, f"{w_ok[0]:.3f}",
        ha="center", va="bottom", fontsize=8.5
      )
    else:
      for rect in (b1[idx_bar], b2[idx_bar]):
        h = rect.get_height()
        ax1.text(
          rect.get_x() + rect.get_width() / 2, h + 0.007, f"{h:.3f}",
          ha="center", va="bottom", fontsize=8.2
        )

  ax1.set_title(r"(a) Adaptive RAF reliability weights $\alpha_i$ under perturbations", pad=8)
  ax1.set_ylabel(r"Mean reliability weight $\alpha_i$")
  ax1.set_xticks(x)
  ax1.set_xticklabels([lbl for _, lbl in bar_ids], fontsize=9.2)
  ax1.set_ylim(0.0, 0.54)
  ax1.grid(axis="y", linestyle=":", alpha=0.55)
  ax1.legend(
    frameon=True, facecolor="white", framealpha=0.94,
    loc="upper center", ncol=2, fontsize=8.8, columnspacing=1.0
  )

  # Heatmap: Clean + Rx 1/2/3 removed
  clean_a = conds["clean"]["models"]["Hreformer"]["raf_alpha"]["clean_alpha"]
  rem_a = conds["removal"]["models"]["Hreformer"]["raf_alpha"]["per_corrupted_antenna"]
  matrix = np.array([
    [clean_a["Rx 1"], clean_a["Rx 2"], clean_a["Rx 3"]],
    [rem_a["Rx 1"]["Rx 1"], rem_a["Rx 1"]["Rx 2"], rem_a["Rx 1"]["Rx 3"]],
    [rem_a["Rx 2"]["Rx 1"], rem_a["Rx 2"]["Rx 2"], rem_a["Rx 2"]["Rx 3"]],
    [rem_a["Rx 3"]["Rx 1"], rem_a["Rx 3"]["Rx 2"], rem_a["Rx 3"]["Rx 3"]],
  ])

  im = ax2.imshow(matrix, cmap="RdYlGn", vmin=0.18, vmax=0.44, aspect="auto")
  row_labels = ["Clean", "Rx 1 removed", "Rx 2 removed", "Rx 3 removed"]
  col_labels = [r"$\alpha_1$ (Rx 1)", r"$\alpha_2$ (Rx 2)", r"$\alpha_3$ (Rx 3)"]
  ax2.set_xticks(range(3))
  ax2.set_xticklabels(col_labels)
  ax2.set_yticks(range(4))
  ax2.set_yticklabels(row_labels)
  ax2.set_title(r"(b) Per-antenna $\alpha_i$ under channel removal", pad=8)

  for i in range(4):
    for j in range(3):
      val = matrix[i, j]
      is_removed = (i > 0 and i - 1 == j)
      ax2.text(
        j, i, f"{val:.3f}", ha="center", va="center",
        fontsize=10.5,
        fontweight="bold" if is_removed else "normal",
        color="white" if val < 0.24 else "black",
      )

  cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
  cbar.set_label(r"Weight $\alpha_i$", fontsize=10)

  fig.tight_layout(w_pad=2.0)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"desk_raf_reliability_weights.{ext}", bbox_inches="tight")
  plt.close(fig)


def write_latex_table(data: dict, out_dir: Path):
  conds = data["conditions"]
  clean_full_20 = conds["clean"]["models"]["Hreformer"]["aggregate"]["PCK@0.20"]["mean"]
  clean_full_05 = conds["clean"]["models"]["Hreformer"]["aggregate"]["PCK@0.05"]["mean"]
  clean_no_20 = conds["clean"]["models"]["w/o RAF"]["aggregate"]["PCK@0.20"]["mean"]
  clean_no_05 = conds["clean"]["models"]["w/o RAF"]["aggregate"]["PCK@0.05"]["mean"]

  table_ids = [
    "clean",
    "awgn_0.2",
    "awgn_0.5",
    "awgn_1.0",
    "atten_0.8",
    "atten_0.5",
    "atten_0.2",
    "removal",
    "subc_mask_30",
    "time_mask_3",
  ]

  lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Robustness comparison between Hreformer and w/o RAF on the Desk validation split under single-antenna perturbations and channel removal (averaged over Rx~1, Rx~2, and Rx~3). Relative drop is computed with respect to each model's unperturbed baseline. $\bar{\alpha}_{\mathrm{corrupt}}$ denotes the mean RAF reliability weight assigned to the perturbed receive antenna.}",
    r"\label{tab:raf_robustness}",
    r"\begin{tabular}{lccccccccc}",
    r"\hline",
    r"\textbf{Perturbation setting} & \multicolumn{2}{c}{\textbf{PCK@0.20}} & \multicolumn{2}{c}{\textbf{PCK@0.20 rel. drop}} & \multicolumn{2}{c}{\textbf{PCK@0.05}} & \multicolumn{2}{c}{\textbf{PCK@0.05 rel. drop}} & \textbf{RAF} \\",
    r" & \textbf{Hreformer} & \textbf{w/o RAF} & \textbf{Hreformer} & \textbf{w/o RAF} & \textbf{Hreformer} & \textbf{w/o RAF} & \textbf{Hreformer} & \textbf{w/o RAF} & $\bar{\alpha}_{\mathrm{corrupt}}$ \\",
    r"\hline",
  ]

  latex_names = {
    "clean": r"Clean (unperturbed)",
    "awgn_0.2": r"AWGN ($\sigma = 0.2$)",
    "awgn_0.5": r"AWGN ($\sigma = 0.5$)",
    "awgn_1.0": r"AWGN ($\sigma = 1.0$)",
    "atten_0.8": r"Attenuation ($g = 0.8$)",
    "atten_0.5": r"Attenuation ($g = 0.5$)",
    "atten_0.2": r"Attenuation ($g = 0.2$)",
    "removal": r"Antenna removal ($g = 0.0$)",
    "subc_mask_30": r"Subcarrier masking (30\%)",
    "time_mask_3": r"Temporal masking (3/9 frames)",
  }

  for cid in table_ids:
    f20 = conds[cid]["models"]["Hreformer"]["aggregate"]["PCK@0.20"]["mean"]
    n20 = conds[cid]["models"]["w/o RAF"]["aggregate"]["PCK@0.20"]["mean"]
    f05 = conds[cid]["models"]["Hreformer"]["aggregate"]["PCK@0.05"]["mean"]
    n05 = conds[cid]["models"]["w/o RAF"]["aggregate"]["PCK@0.05"]["mean"]
    a_bad = conds[cid]["models"]["Hreformer"]["raf_alpha"]["corrupted_alpha_mean"]

    if cid == "clean":
      d_f20 = d_n20 = d_f05 = d_n05 = "--"
    else:
      d_f20 = f"{rel_drop(clean_full_20, f20):.2f}\\%"
      d_n20 = f"{rel_drop(clean_no_20, n20):.2f}\\%"
      d_f05 = f"{rel_drop(clean_full_05, f05):.2f}\\%"
      d_n05 = f"{rel_drop(clean_no_05, n05):.2f}\\%"

    lines.append(
      f"{latex_names[cid]} & \\textbf{{{f20:.5f}}} & {n20:.5f} & {d_f20} & {d_n20} & "
      f"\\textbf{{{f05:.5f}}} & {n05:.5f} & {d_f05} & {d_n05} & {a_bad:.3f} \\\\"
    )
    if cid in ("clean", "awgn_1.0", "removal"):
      lines.append(r"\hline")

  lines.extend([
    r"\hline",
    r"\end{tabular}",
    r"\end{table*}",
  ])

  tex_path = out_dir / "desk_raf_robustness_table.tex"
  tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
  print(f"Saved LaTeX table to {tex_path}")


def main():
  parser = argparse.ArgumentParser(description="Plot Hreformer RAF robustness figures and LaTeX table")
  parser.add_argument(
    "--input-json",
    type=Path,
    default=Path("out/stats/raf_robustness/desk_raf_robustness_paper_fp32_n26239.json"),
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path("out/stats/raf_robustness"),
  )
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  with open(args.input_json, "r", encoding="utf-8") as f:
    data = json.load(f)

  plot_degradation_curves(data, args.out_dir)
  plot_reliability_weights(data, args.out_dir)
  write_latex_table(data, args.out_dir)
  print(f"Saved figures and LaTeX table to {args.out_dir}")


if __name__ == "__main__":
  main()
