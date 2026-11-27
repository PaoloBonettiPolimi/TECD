#!/usr/bin/env python3
"""Three-panel MAOOAM causal-graph comparison for CausalDynamics.

Panels:
  1. Ground truth from the CausalDynamics NetCDF input.
  2. Best released baseline, normally PCMCI+ for MAOOAM.
  3. TECD-GHM with an edge displayed when selected at least once by default.

Conventions
-----------
All adjacency arrays are interpreted in the CausalDynamics/evaluation convention:
``adj[target, source] == 1`` means ``source(t-1) -> target(t)``.
The TECD panel defaults to a union rule across the 10 trajectories
(``--tecd-min-count 1``), as requested for the paper visualization.

Example
-------
python plot_causaldynamics_maooam_three_panel.py \
  --data-file data/climate/coupled_atmos_ocean/data/ESM_N10_T1000.nc \
  --tecd-pred results_tefs_maooam_k5_lag1/tefs_mixed_k5_l1_autol1_selfcond/predictions_target_source/coupled_atmos_ocean/ESM_N10_T1000.npy \
  --run-pcmciplus \
  --save-pcmciplus figures/maooam_pcmciplus_predictions.npy \
  --output figures/causaldynamics_maooam_three_panel.pdf
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import xarray as xr


# row=target, column=source. Node order is fixed by generate_climate.py.
NODE_NAMES = (r"$\psi_a$", r"$\theta_a$", r"$\psi_o$", r"$\delta T_o$")
NODE_POSITIONS = {
    0: (0.22, 0.72),  # psi_a
    1: (0.78, 0.72),  # theta_a
    2: (0.22, 0.28),  # psi_o
    3: (0.78, 0.28),  # delta T_o
}
NODE_RADIUS = 0.102
NODE_FILLS = ("#E7E7E7", "#E7E7E7", "#B8D3F0", "#B8D3F0")
NODE_EDGES = ("#A9A9A9", "#A9A9A9", "#214F7A", "#214F7A")

GROUND_TRUTH = "#111111"
TRUE_SELECTED = "#1F78B4"
FALSE_SELECTED = "#D95F02"
MISSED_TRUE = "#9A9A9A"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MAOOAM ground truth, best baseline, and TECD-GHM union graph."
    )
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument(
        "--tecd-pred",
        type=Path,
        required=True,
        help="TECD score/support array (.npy), normally predictions_target_source/.../ESM_N10_T1000.npy.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run-pcmciplus",
        action="store_true",
        help="Run PCMCI+ with Tigramite; no F-PCMCI/IDTxl dependency is used.",
    )
    source_group.add_argument(
        "--best-pred",
        type=Path,
        help="Cached best-baseline trajectory-level prediction array (.npy), target-by-source.",
    )
    parser.add_argument("--save-pcmciplus", type=Path, default=None)
    parser.add_argument("--pc-alpha", type=float, default=0.05)
    parser.add_argument(
        "--best-min-count",
        type=int,
        default=None,
        help="Number of trajectories required for the best-baseline edge. Default: ceil(N/2).",
    )
    parser.add_argument(
        "--tecd-min-count",
        type=int,
        default=1,
        help="Number of trajectories required for a TECD edge. Default: 1, i.e. selected at least once.",
    )
    parser.add_argument("--tecd-threshold", type=float, default=0.0)
    parser.add_argument("--best-label", default="PCMCI+ (best released)")
    parser.add_argument("--tecd-label", default=r"TECD-GHM ($k=5$, $\geq 1/10$)")
    parser.add_argument("--title", default="MAOOAM causal-graph recovery")
    parser.add_argument("--show-missed", action="store_true", help="Draw missed true edges in estimated panels.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_benchmark_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        raw = np.asarray(ds["time_series"].to_numpy())
        if "adjacency_matrix_summary" in ds:
            truth = np.asarray(ds["adjacency_matrix_summary"].to_numpy(), dtype=int)
        elif "adjacency_matrix" in ds:
            truth = np.asarray(ds["adjacency_matrix"].to_numpy(), dtype=int)
        else:
            raise KeyError("No adjacency_matrix(_summary) found in data file.")
    if raw.ndim == 4:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(f"Expected time_series (time, trajectory, node); got {raw.shape}.")
    series = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).transpose(1, 0, 2)
    series = (series - series.mean(axis=(0, 1), keepdims=True)) / (
        series.std(axis=(0, 1), keepdims=True) + 1e-8
    )
    if truth.shape != (4, 4):
        raise ValueError(f"This script expects the 4-node MAOOAM graph; got {truth.shape}.")
    return series.astype(float), truth.astype(bool)


def load_prediction_array(path: Path, label: str) -> np.ndarray:
    path = path.expanduser().resolve()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{label} must be a .npy array: {path}")
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{label} must have shape (trajectories,4,4); got {arr.shape}.")
    return arr


def run_pcmciplus(series: np.ndarray, pc_alpha: float) -> np.ndarray:
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except ModuleNotFoundError as exc:
        raise SystemExit("PCMCI+ requires Tigramite in the active environment.") from exc

    predictions: list[np.ndarray] = []
    for trajectory_index, x in enumerate(series):
        try:
            estimator = PCMCI(
                dataframe=pp.DataFrame(x),
                cond_ind_test=ParCorr(significance="analytic"),
                verbosity=0,
            )
            result = estimator.run_pcmciplus(tau_min=1, tau_max=1, pc_alpha=pc_alpha)
            # Tigramite p_matrix is target-by-source for the fixed lag index.
            adjacency = np.asarray(result["p_matrix"][..., -1] < pc_alpha, dtype=bool)
        except Exception as exc:
            print(f"PCMCI+ failed on trajectory {trajectory_index}; using empty graph: {exc}")
            adjacency = np.zeros((4, 4), dtype=bool)
        predictions.append(adjacency)
    return np.asarray(predictions, dtype=bool)


def support_by_count(arr: np.ndarray, *, min_count: int, score_threshold: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    support = np.asarray(arr > score_threshold, dtype=bool)
    counts = support.sum(axis=0)
    return counts >= min_count, counts


def iter_edges(matrix: np.ndarray) -> Iterable[tuple[int, int]]:
    """Yield (source, target) from a target-row/source-column matrix."""
    for target in range(matrix.shape[0]):
        for source in range(matrix.shape[1]):
            if matrix[target, source]:
                yield source, target


def connection_radius(source: int, target: int) -> float:
    if source == target:
        return 0.0
    # Horizontal reciprocal pair: top row.
    if (source, target) == (0, 1):
        return 0.18
    if (source, target) == (1, 0):
        return -0.18
    # Vertical reciprocal pairs.
    if (source, target) == (0, 2):
        return -0.16
    if (source, target) == (2, 0):
        return 0.16
    if (source, target) == (1, 3):
        return 0.16
    if (source, target) == (3, 1):
        return -0.16
    # Bottom pair. Usually only psi_o -> delta T_o is present in MAOOAM truth.
    if (source, target) == (2, 3):
        return 0.16
    if (source, target) == (3, 2):
        return -0.16
    # Diagonal pair theta_a <-> psi_o.
    if (source, target) == (1, 2):
        return -0.12
    if (source, target) == (2, 1):
        return 0.12
    # The other diagonal pair psi_a <-> delta T_o, usually absent but route safely.
    if (source, target) == (0, 3):
        return 0.10
    if (source, target) == (3, 0):
        return -0.10
    return 0.12 if source < target else -0.12


def draw_self_loop(ax: plt.Axes, node: int, *, color: str, linestyle, linewidth: float, alpha: float) -> None:
    x, y = NODE_POSITIONS[node]
    # Put loops outside the square so they do not cover cross-links.
    offsets = {
        0: (-0.075, 0.160),
        1: (0.075, 0.160),
        2: (-0.075, -0.155),
        3: (0.075, -0.155),
    }
    dx, dy = offsets[node]
    rad = 1.45 if node in {0, 2} else -1.45
    patch = FancyArrowPatch(
        (x + dx - 0.048, y + dy),
        (x + dx + 0.048, y + dy),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        alpha=alpha,
        zorder=2,
    )
    patch.set_path_effects([pe.withStroke(linewidth=linewidth + 1.8, foreground="white", alpha=0.90)])
    ax.add_patch(patch)


def draw_edge(ax: plt.Axes, *, source: int, target: int, color: str, linestyle="-", linewidth=2.0, alpha=1.0) -> None:
    if source == target:
        draw_self_loop(ax, source, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha)
        return
    patch = FancyArrowPatch(
        NODE_POSITIONS[source],
        NODE_POSITIONS[target],
        connectionstyle=f"arc3,rad={connection_radius(source, target):.3f}",
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        alpha=alpha,
        shrinkA=28,
        shrinkB=28,
        zorder=2,
    )
    patch.set_path_effects([pe.withStroke(linewidth=linewidth + 1.8, foreground="white", alpha=0.90)])
    ax.add_patch(patch)


def draw_nodes(ax: plt.Axes) -> None:
    for node, (x, y) in NODE_POSITIONS.items():
        circle = Circle(
            (x, y),
            radius=NODE_RADIUS,
            facecolor=NODE_FILLS[node],
            edgecolor=NODE_EDGES[node],
            linewidth=2.1,
            zorder=5,
        )
        ax.add_patch(circle)
        ax.text(x, y, NODE_NAMES[node], ha="center", va="center", fontsize=18, zorder=6)


def draw_panel(
    ax: plt.Axes,
    *,
    truth: np.ndarray,
    estimate: np.ndarray | None,
    title: str,
    show_missed: bool,
    note: str | None = None,
) -> None:
    ax.set_xlim(0.01, 0.99)
    ax.set_ylim(0.02, 0.99)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=8)

    if estimate is None:
        for source, target in iter_edges(truth):
            draw_edge(ax, source=source, target=target, color=GROUND_TRUTH, linewidth=1.9, alpha=0.96)
    else:
        correct = np.logical_and(truth, estimate)
        false_pos = np.logical_and(~truth, estimate)
        missed = np.logical_and(truth, ~estimate)
        if show_missed:
            for source, target in iter_edges(missed):
                draw_edge(
                    ax, source=source, target=target, color=MISSED_TRUE,
                    linestyle=(0, (3, 3)), linewidth=1.15, alpha=0.70
                )
        for source, target in iter_edges(correct):
            draw_edge(ax, source=source, target=target, color=TRUE_SELECTED, linewidth=2.35, alpha=0.98)
        for source, target in iter_edges(false_pos):
            draw_edge(ax, source=source, target=target, color=FALSE_SELECTED, linewidth=2.15, alpha=0.98)
        if not np.any(estimate):
            note = note or "no edges selected"

    draw_nodes(ax)
    if note:
        ax.text(0.50, 0.04, note, ha="center", va="bottom", fontsize=10.2, color="#555555", style="italic")


def make_figure(
    truth: np.ndarray,
    best: np.ndarray,
    tecd: np.ndarray,
    *,
    best_label: str,
    tecd_label: str,
    title: str,
    output: Path,
    dpi: int,
    show_missed: bool,
    best_note: str,
    tecd_note: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.65), constrained_layout=False)
    fig.suptitle(title, fontsize=15.5, fontweight="bold", y=0.975)
    draw_panel(axes[0], truth=truth, estimate=None, title="(a) Ground truth", show_missed=False)
    draw_panel(axes[1], truth=truth, estimate=best, title=f"(b) {best_label}", show_missed=show_missed, note=best_note)
    draw_panel(axes[2], truth=truth, estimate=tecd, title=f"(c) {tecd_label}", show_missed=show_missed, note=tecd_note)

    legend_handles = [
        Line2D([0], [0], color=GROUND_TRUTH, lw=2.0, label="Ground-truth edge"),
        Line2D([0], [0], color=TRUE_SELECTED, lw=2.4, label="Correctly selected"),
        Line2D([0], [0], color=FALSE_SELECTED, lw=2.2, label="False positive"),
    ]
    if show_missed:
        legend_handles.append(Line2D([0], [0], color=MISSED_TRUE, lw=1.3, linestyle=(0, (3, 3)), label="Missed true edge"))
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.015))
    fig.subplots_adjust(left=0.025, right=0.992, top=0.84, bottom=0.145, wspace=0.06)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not (0.0 < args.pc_alpha < 1.0):
        raise SystemExit("--pc-alpha must be in (0,1).")
    series, truth = load_benchmark_data(args.data_file)
    n = series.shape[0]
    best_min_count = args.best_min_count if args.best_min_count is not None else math.ceil(n / 2)
    if not 1 <= args.tecd_min_count <= n:
        raise SystemExit(f"--tecd-min-count must be between 1 and {n}.")
    if not 1 <= best_min_count <= n:
        raise SystemExit(f"--best-min-count must be between 1 and {n}.")

    tecd_raw = load_prediction_array(args.tecd_pred, "TECD")
    if tecd_raw.shape[0] != n:
        raise ValueError(f"TECD trajectory count {tecd_raw.shape[0]} does not match data count {n}.")

    if args.run_pcmciplus:
        best_raw = run_pcmciplus(series, args.pc_alpha)
        if args.save_pcmciplus is not None:
            out = args.save_pcmciplus.expanduser().resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, best_raw.astype(np.uint8))
            print(f"Saved baseline trajectory predictions to {out}")
    else:
        best_raw = load_prediction_array(args.best_pred, "best baseline")
        if best_raw.shape[0] != n:
            raise ValueError(f"Best-baseline trajectory count {best_raw.shape[0]} does not match data count {n}.")

    best, best_counts = support_by_count(best_raw, min_count=best_min_count, score_threshold=0.0)
    tecd, tecd_counts = support_by_count(tecd_raw, min_count=args.tecd_min_count, score_threshold=args.tecd_threshold)

    make_figure(
        truth,
        best,
        tecd,
        best_label=args.best_label,
        tecd_label=args.tecd_label,
        title=args.title,
        output=args.output.expanduser().resolve(),
        dpi=args.dpi,
        show_missed=args.show_missed,
        best_note=f"selected in ≥{best_min_count}/{n} trajectories",
        tecd_note=f"selected in ≥{args.tecd_min_count}/{n} trajectories",
    )

    print("Support matrices use row=target, column=source.")
    print("\nGround truth\n", truth.astype(int), sep="")
    print(f"\nBest baseline counts\n{best_counts.astype(int)}")
    print(f"\nBest baseline support (≥{best_min_count}/{n})\n{best.astype(int)}")
    print(f"\nTECD counts\n{tecd_counts.astype(int)}")
    print(f"\nTECD support (≥{args.tecd_min_count}/{n})\n{tecd.astype(int)}")
    print(f"\nWrote figure: {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
