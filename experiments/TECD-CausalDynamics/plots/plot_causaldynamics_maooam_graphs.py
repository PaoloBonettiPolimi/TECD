#!/usr/bin/env python3
"""Create a four-panel MAOOAM causal-graph comparison for CausalDynamics.

The script renders the known MAOOAM ground-truth graph together with:
  * PCMCI+ (the strongest released method on the MAOOAM benchmark row),
  * the binary OLS VAR(1) reference, and
  * TECD-GHM k=5 with conditional self-link scores.

All estimated graphs are consensus supports across the 10 benchmark
trajectories. Arrays follow the CausalDynamics convention: rows are targets
and columns are sources, so arr[target, source] corresponds to
source(t-1) -> target(t).

The direct PCMCI+ implementation exactly mirrors
src/causaldynamics/baselines/pcmci.py in the CausalDynamics repository:
analytic ParCorr, tau_min=tau_max=1, pc_alpha=0.05.

Examples
--------
From the CausalDynamics repository root:

python plot_causaldynamics_maooam_graphs.py \\
  --data-file data/climate/coupled_atmos_ocean/data/ESM_N10_T1000.nc \\
  --tecd-pred results_tefs_maooam_k5_lag1/tefs_mixed_k5_l1_autol1_selfcond/\
    predictions_target_source/coupled_atmos_ocean/ESM_N10_T1000.npy \\
  --var-pred results_varsig_maooam_p1/varsig_p1_trendn_alpha0.05_bonferroni_lags/\
    predictions_binary_target_source/coupled_atmos_ocean/ESM_N10_T1000.npy \\
  --run-pcmciplus \\
  --output figures/causaldynamics_maooam_graphs.pdf

Or, after one run, use --save-pcmciplus to cache the trajectory-level
PCMCI+ predictions and later supply that file with --best-pred.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import xarray as xr


# Benchmark graph convention: row=target, column=source.
NODE_NAMES = (r"$\psi_a$", r"$\theta_a$", r"$\psi_o$", r"$\delta T_o$")
NODE_POSITIONS = {
    0: (0.25, 0.73),  # psi_a
    1: (0.75, 0.73),  # theta_a
    2: (0.25, 0.28),  # psi_o
    3: (0.75, 0.28),  # delta T_o
}
NODE_FILLS = ("#e6e6e6", "#e6e6e6", "#adc6e9", "#adc6e9")
NODE_EDGES = ("#a8a8a8", "#a8a8a8", "#1f4e79", "#1f4e79")

TRUE_SELECTED = "#1f77b4"   # correctly recovered true edge
FALSE_SELECTED = "#d95f02"  # selected false positive
MISSED_TRUE = "#9a9a9a"     # true edge omitted by the estimator
GROUND_TRUTH = "#111111"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MAOOAM ground truth, PCMCI+, VAR, and TECD-GHM graphs."
    )
    parser.add_argument(
        "--data-file", type=Path, required=True,
        help="CausalDynamics MAOOAM NetCDF file, e.g. ESM_N10_T1000.nc.",
    )
    parser.add_argument(
        "--tecd-pred", type=Path, required=True,
        help=(
            "TECD-GHM prediction array (.npy), preferably predictions_target_source/"
            ".../ESM_N10_T1000.npy rather than lags_target_source/."
        ),
    )
    parser.add_argument(
        "--var-pred", type=Path, required=True,
        help="Binary VAR prediction array (.npy) from predictions_binary_target_source/.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run-pcmciplus", action="store_true",
        help="Run PCMCI+ directly using Tigramite (no F-PCMCI or IDTxl needed).",
    )
    source_group.add_argument(
        "--best-pred", type=Path,
        help="Cached PCMCI+ trajectory-level prediction array (.npy).",
    )
    parser.add_argument(
        "--save-pcmciplus", type=Path, default=None,
        help="Optional .npy destination for trajectory-level PCMCI+ predictions.",
    )
    parser.add_argument(
        "--pc-alpha", type=float, default=0.05,
        help="PCMCI+ pc_alpha; must match the benchmark wrapper (default: 0.05).",
    )
    parser.add_argument(
        "--consensus-fraction", type=float, default=0.50,
        help=(
            "Show an edge when it is selected in at least this fraction of the 10 "
            "trajectories (default: 0.50)."
        ),
    )
    parser.add_argument(
        "--tecd-threshold", type=float, default=0.0,
        help=(
            "Trajectory-level TECD selection threshold. Entries strictly greater "
            "than this value count as selected (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--title", default="MAOOAM causal-graph recovery",
        help="Figure-level title.",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output figure path (.pdf, .png, or .svg).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_benchmark_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and standardize data exactly as CausalDynamics eval.py does."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    with xr.open_dataset(path) as ds:
        raw = np.asarray(ds["time_series"].to_numpy())
        if "adjacency_matrix_summary" in ds:
            truth = np.asarray(ds["adjacency_matrix_summary"].to_numpy(), dtype=int)
        elif "adjacency_matrix" in ds:
            truth = np.asarray(ds["adjacency_matrix"].to_numpy(), dtype=int)
        else:
            raise KeyError("The NetCDF file lacks adjacency_matrix(_summary).")

    if raw.ndim == 4:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(
            "Expected time_series shaped (time, trajectory, variable), "
            f"received {raw.shape}."
        )

    # Official CausalDynamics convention: (N trajectories, T time, D variables)
    series = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).transpose(1, 0, 2)
    series = (series - series.mean(axis=(0, 1), keepdims=True)) / (
        series.std(axis=(0, 1), keepdims=True) + 1e-8
    )

    if truth.shape != (4, 4):
        raise ValueError(
            f"This script is designed for the 4-node MAOOAM graph; received {truth.shape}."
        )
    return series.astype(float), truth.astype(bool)


def load_prediction_array(path: Path, label: str) -> np.ndarray:
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{label} must be a .npy trajectory-level array, not {path}.")
    if not path.exists():
        raise FileNotFoundError(f"{label} array not found: {path}")
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(
            f"{label} must have shape (trajectories, 4, 4); received {arr.shape}."
        )
    return arr


def run_pcmciplus(series: np.ndarray, pc_alpha: float) -> np.ndarray:
    """Mirror CausalDynamics.baselines.pcmci.PCMCIPlus without importing fpcmci."""
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PCMCI+ requires Tigramite. Confirm with: "
            "python -c 'from tigramite.pcmci import PCMCI; print(\"ok\")'"
        ) from exc

    predictions: list[np.ndarray] = []
    for trajectory_index, x in enumerate(series):
        try:
            estimator = PCMCI(
                dataframe=pp.DataFrame(x),
                cond_ind_test=ParCorr(significance="analytic"),
                verbosity=0,
            )
            result = estimator.run_pcmciplus(
                tau_min=1,
                tau_max=1,
                pc_alpha=pc_alpha,
            )
            # This line is intentionally identical to the benchmark PCMCI+ wrapper.
            adjacency = np.asarray(result["p_matrix"][..., -1] < pc_alpha, dtype=bool)
        except Exception as exc:  # Preserve official evaluator's safe-zero behavior.
            print(f"PCMCI+ failed on trajectory {trajectory_index}; using empty graph: {exc}")
            adjacency = np.zeros((4, 4), dtype=bool)
        predictions.append(adjacency)
    return np.asarray(predictions, dtype=bool)


def consensus_support(
    arr: np.ndarray,
    *,
    threshold: float,
    score_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return selected support and trajectory-selection frequency matrix."""
    support = np.asarray(arr > score_threshold, dtype=bool)
    frequency = support.mean(axis=0)
    return frequency >= threshold, frequency


def curved_connection_radius(source: int, target: int) -> float:
    """Separate reciprocal arrows and avoid overlaps in the fixed 2x2 layout."""
    if (source, target) in {(0, 1), (2, 3)}:
        return 0.16
    if (source, target) in {(1, 0), (3, 2)}:
        return -0.16
    if (source, target) in {(0, 2), (1, 3)}:
        return -0.15
    if (source, target) in {(2, 0), (3, 1)}:
        return 0.15
    # Diagonals: use mirrored curvature by direction.
    return 0.12 if source < target else -0.12


def draw_self_loop(ax: plt.Axes, idx: int, color: str, linestyle: str, linewidth: float) -> None:
    x, y = NODE_POSITIONS[idx]
    loop_offsets = {
        0: (-0.06, 0.16),
        1: (0.06, 0.16),
        2: (-0.06, -0.16),
        3: (0.06, -0.16),
    }
    dx, dy = loop_offsets[idx]
    start = (x + dx - 0.045, y + dy - 0.005)
    end = (x + dx + 0.045, y + dy - 0.005)
    loop = FancyArrowPatch(
        start,
        end,
        connectionstyle="arc3,rad=1.25" if idx in {0, 2} else "arc3,rad=-1.25",
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        zorder=2,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(loop)


def draw_edge(
    ax: plt.Axes,
    *,
    source: int,
    target: int,
    color: str,
    linestyle: str,
    linewidth: float,
) -> None:
    if source == target:
        draw_self_loop(ax, source, color, linestyle, linewidth)
        return

    arrow = FancyArrowPatch(
        NODE_POSITIONS[source],
        NODE_POSITIONS[target],
        connectionstyle=f"arc3,rad={curved_connection_radius(source, target):.3f}",
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        zorder=2,
        shrinkA=24,
        shrinkB=24,
    )
    ax.add_patch(arrow)


def iter_edges(matrix: np.ndarray) -> Iterable[tuple[int, int]]:
    """Yield (source, target) for target-row/source-column matrices."""
    for target in range(matrix.shape[0]):
        for source in range(matrix.shape[1]):
            if matrix[target, source]:
                yield source, target


def draw_graph_panel(
    ax: plt.Axes,
    *,
    truth: np.ndarray,
    estimate: np.ndarray | None,
    title: str,
    show_selection_rate: bool = False,
    frequency: np.ndarray | None = None,
) -> None:
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0.03, 0.98)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    if estimate is None:
        for source, target in iter_edges(truth):
            draw_edge(ax, source=source, target=target, color=GROUND_TRUTH, linestyle="-", linewidth=1.9)
    else:
        # Misses first, so selected arrows stay prominent.
        missed = np.logical_and(truth, ~estimate)
        correct = np.logical_and(truth, estimate)
        false_positive = np.logical_and(~truth, estimate)

        for source, target in iter_edges(missed):
            draw_edge(ax, source=source, target=target, color=MISSED_TRUE, linestyle=(0, (3, 3)), linewidth=1.25)
        for source, target in iter_edges(correct):
            draw_edge(ax, source=source, target=target, color=TRUE_SELECTED, linestyle="-", linewidth=2.3)
        for source, target in iter_edges(false_positive):
            draw_edge(ax, source=source, target=target, color=FALSE_SELECTED, linestyle="-", linewidth=2.0)

    for node, (x, y) in NODE_POSITIONS.items():
        circle = Circle(
            (x, y),
            radius=0.105,
            facecolor=NODE_FILLS[node],
            edgecolor=NODE_EDGES[node],
            linewidth=2.0,
            zorder=3,
        )
        ax.add_patch(circle)
        ax.text(x, y, NODE_NAMES[node], ha="center", va="center", fontsize=18, zorder=4)

    if estimate is not None and not np.any(estimate):
        ax.text(
            0.50, 0.06, "no edges selected", ha="center", va="bottom",
            fontsize=10, color="#666666", style="italic"
        )
    elif show_selection_rate and frequency is not None:
        stable_edges = int(np.sum(estimate))
        ax.text(
            0.50, 0.06, f"{stable_edges} consensus edges", ha="center",
            va="bottom", fontsize=9, color="#555555"
        )


def make_figure(
    truth: np.ndarray,
    pcmci: np.ndarray,
    var: np.ndarray,
    tecd: np.ndarray,
    pcmci_freq: np.ndarray,
    var_freq: np.ndarray,
    tecd_freq: np.ndarray,
    *,
    title: str,
    output: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 8.4), constrained_layout=False)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)

    draw_graph_panel(axes[0, 0], truth=truth, estimate=None, title="(a) Ground truth")
    draw_graph_panel(
        axes[0, 1], truth=truth, estimate=pcmci,
        title="(b) PCMCI+ (best released)", show_selection_rate=True, frequency=pcmci_freq,
    )
    draw_graph_panel(
        axes[1, 0], truth=truth, estimate=var,
        title="(c) VAR", show_selection_rate=True, frequency=var_freq,
    )
    draw_graph_panel(
        axes[1, 1], truth=truth, estimate=tecd,
        title="(d) TECD-GHM $k=5$", show_selection_rate=True, frequency=tecd_freq,
    )

    legend_handles = [
        Line2D([0], [0], color=GROUND_TRUTH, lw=2.0, label="Ground-truth edge"),
        Line2D([0], [0], color=TRUE_SELECTED, lw=2.4, label="Correctly selected"),
        Line2D([0], [0], color=FALSE_SELECTED, lw=2.0, label="False positive"),
        Line2D([0], [0], color=MISSED_TRUE, lw=1.4, linestyle=(0, (3, 3)), label="Missed true edge"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.09, wspace=0.08, hspace=0.15)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not (0.0 < args.pc_alpha < 1.0):
        raise SystemExit("--pc-alpha must lie strictly between 0 and 1.")
    if not (0.0 < args.consensus_fraction <= 1.0):
        raise SystemExit("--consensus-fraction must lie in (0, 1].")

    series, truth = load_benchmark_data(args.data_file)
    tecd_raw = load_prediction_array(args.tecd_pred, "TECD")
    var_raw = load_prediction_array(args.var_pred, "VAR")

    if tecd_raw.shape[0] != series.shape[0] or var_raw.shape[0] != series.shape[0]:
        raise ValueError(
            "The number of trajectories in the supplied predictions does not match "
            f"the NetCDF data ({series.shape[0]} trajectories)."
        )

    if args.run_pcmciplus:
        pcmci_raw = run_pcmciplus(series, args.pc_alpha)
        if args.save_pcmciplus is not None:
            out = Path(args.save_pcmciplus).expanduser().resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, pcmci_raw.astype(np.uint8))
            print(f"Saved PCMCI+ trajectory predictions to {out}")
    else:
        pcmci_raw = load_prediction_array(args.best_pred, "PCMCI+")
        if pcmci_raw.shape[0] != series.shape[0]:
            raise ValueError("--best-pred has a different trajectory count from --data-file.")

    pcmci, pcmci_freq = consensus_support(pcmci_raw, threshold=args.consensus_fraction)
    var, var_freq = consensus_support(var_raw, threshold=args.consensus_fraction)
    tecd, tecd_freq = consensus_support(
        tecd_raw,
        threshold=args.consensus_fraction,
        score_threshold=args.tecd_threshold,
    )

    make_figure(
        truth,
        pcmci,
        var,
        tecd,
        pcmci_freq,
        var_freq,
        tecd_freq,
        title=args.title,
        output=Path(args.output).expanduser().resolve(),
        dpi=args.dpi,
    )

    print("Consensus support (row=target, column=source):")
    for label, matrix in [("Ground truth", truth), ("PCMCI+", pcmci), ("VAR", var), ("TECD-GHM", tecd)]:
        print(f"\n{label}\n{matrix.astype(int)}")
    print(f"\nWrote figure: {Path(args.output).expanduser().resolve()}")


if __name__ == "__main__":
    main()
