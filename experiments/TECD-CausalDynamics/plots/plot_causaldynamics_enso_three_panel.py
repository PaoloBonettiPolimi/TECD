#!/usr/bin/env python3
"""Three-panel map-based graph comparison for a CausalDynamics coupled-ENSO case.

Panels:
  1. Ground truth from the CausalDynamics NetCDF input.
  2. Best released baseline, normally PCMCI+ for the selected ENSO configuration.
  3. TECD-GHM with an edge displayed when selected at least once by default.

Conventions
-----------
All adjacency arrays use the CausalDynamics/evaluation convention:
``adj[target, source] == 1`` means ``source(t-1) -> target(t)``.
The TECD panel defaults to a union rule across the 10 trajectories
(``--tecd-min-count 1``), as requested for the paper visualization.

Example
-------
python plot_causaldynamics_enso_three_panel.py \
  --data-file data/climate/coupled_enso_modes/data/IOB_N10_T1000.nc \
  --tecd-pred results_tefs_enso_k5_lag1/tefs_mixed_k5_l1_autol1_selfcond/lags_target_source/coupled_enso_modes/IOB_N10_T1000.npy \
  --run-pcmciplus \
  --display-nodes "Nino34,NPMM,SPMM,IOB,IOD,SIOD" \
  --system-title "Representative coupled-ENSO case: IOB" \
  --output figures/causaldynamics_enso_three_panel.pdf
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import xarray as xr

try:
    from mpl_toolkits.basemap import Basemap
except ImportError as exc:  # pragma: no cover
    raise SystemExit("This script needs Basemap. Install with: pip install basemap") from exc


ENSO_NODES = [
    "Nino34",
    "WWV",
    "NPMM",
    "SPMM",
    "IOB",
    "IOD",
    "SIOD",
    "TNA",
    "ATL3",
    "SASD",
]

# Schematic locations of the climate indices/modes. They are for visual layout,
# not exact region boundaries.
NODE_POSITIONS = {
    "Nino34": (-120.0, 0.0),
    "WWV": (150.0, 2.0),
    "NPMM": (-155.0, 27.0),
    "SPMM": (-137.0, -28.0),
    "IOB": (84.0, -6.0),
    "IOD": (60.0, -15.0),
    "SIOD": (76.0, -33.0),
    "TNA": (-48.0, 18.0),
    "ATL3": (-15.0, 0.0),
    "SASD": (-13.0, -27.0),
}
NODE_LABELS = {
    "Nino34": "ENSO",
    "WWV": "WWV",
    "NPMM": "NPMM",
    "SPMM": "SPMM",
    "IOB": "IOB",
    "IOD": "IOD",
    "SIOD": "SIOD",
    "TNA": "TNA",
    "ATL3": "ATL3",
    "SASD": "SASD",
}
NODE_COLORS = {
    "Nino34": "#4D4D4D",
    "WWV": "#7CBDBD",
    "NPMM": "#4D8D8A",
    "SPMM": "#8B8A22",
    "IOB": "#7DBE4D",
    "IOD": "#2E4CE6",
    "SIOD": "#7A1F8F",
    "TNA": "#BE6A9D",
    "ATL3": "#C2723D",
    "SASD": "#E0A047",
}

GROUND_TRUTH = "#151515"
TRUE_SELECTED = "#1F78B4"
FALSE_SELECTED = "#D95F02"
MISSED_TRUE = "#A5A5A5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot coupled-ENSO ground truth, best baseline, and TECD union graph."
    )
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument(
        "--tecd-pred",
        type=Path,
        required=True,
        help="TECD target-by-source .npy array, normally lags_target_source or predictions_target_source.",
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
        help="Cached best-baseline trajectory-level prediction array (.npy), target-by-source by default.",
    )
    parser.add_argument("--save-pcmciplus", type=Path, default=None)
    parser.add_argument("--pc-alpha", type=float, default=0.05)
    parser.add_argument(
        "--best-orientation",
        choices=["target_source", "source_target"],
        default="target_source",
        help="Orientation of --best-pred. Default: target_source.",
    )
    parser.add_argument(
        "--tecd-orientation",
        choices=["target_source", "source_target"],
        default="target_source",
        help="Orientation of --tecd-pred. Default: target_source.",
    )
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
    parser.add_argument(
        "--display-nodes",
        default="Nino34,NPMM,SPMM,IOB,IOD,SIOD",
        help="Comma-separated ENSO variables to display. Default is the six-mode map subgraph.",
    )
    parser.add_argument("--system-title", default=None)
    parser.add_argument("--show-missed", action="store_true", help="Draw missed true edges in estimated panels.")
    parser.add_argument("--show-self-links", action="store_true", help="Also draw diagonal self-links on map panels.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_timeseries_and_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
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
    if truth.shape != (len(ENSO_NODES), len(ENSO_NODES)):
        raise ValueError(f"Expected a {len(ENSO_NODES)}x{len(ENSO_NODES)} ENSO graph; got {truth.shape}.")
    return series.astype(float), truth.astype(bool)


def load_prediction_array(path: Path, label: str, orientation: str) -> np.ndarray:
    path = path.expanduser().resolve()
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{label} must be a .npy array: {path}")
    arr = np.asarray(np.load(path, allow_pickle=False))
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (len(ENSO_NODES), len(ENSO_NODES)):
        raise ValueError(f"{label} must have shape (trajectories,10,10); got {arr.shape}.")
    if orientation == "source_target":
        arr = arr.transpose(0, 2, 1)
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
            adjacency = np.zeros((len(ENSO_NODES), len(ENSO_NODES)), dtype=bool)
        predictions.append(adjacency)
    return np.asarray(predictions, dtype=bool)


def support_by_count(arr: np.ndarray, *, min_count: int, score_threshold: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    support = np.asarray(arr > score_threshold, dtype=bool)
    counts = support.sum(axis=0)
    return counts >= min_count, counts


def iter_edges(matrix: np.ndarray, *, show_self_links: bool) -> Iterable[tuple[int, int]]:
    for target in range(matrix.shape[0]):
        for source in range(matrix.shape[1]):
            if source == target and not show_self_links:
                continue
            if matrix[target, source]:
                yield source, target


def draw_basemap(ax: plt.Axes) -> Basemap:
    basemap = Basemap(
        projection="cyl",
        llcrnrlon=-180,
        urcrnrlon=180,
        llcrnrlat=-52,
        urcrnrlat=52,
        resolution="c",
        ax=ax,
    )
    basemap.drawmapboundary(fill_color="#F7FBFF", linewidth=0.55)
    basemap.fillcontinents(color="#EFEDE7", lake_color="#F7FBFF", zorder=0)
    basemap.drawcoastlines(color="#A6A6A6", linewidth=0.35, zorder=1)
    basemap.drawcountries(color="#D0D0D0", linewidth=0.20, zorder=1)
    basemap.drawparallels([-30, 0, 30], color="#D8D8D8", linewidth=0.25, dashes=[2, 2])
    basemap.drawmeridians([-120, -60, 0, 60, 120], color="#D8D8D8", linewidth=0.25, dashes=[2, 2])
    return basemap


def edge_curvature(source: int, target: int, source_xy: tuple[float, float], target_xy: tuple[float, float]) -> float:
    if source == target:
        return 0.0
    lon1, lat1 = source_xy
    lon2, lat2 = target_xy
    dist = abs(lon2 - lon1) + 0.5 * abs(lat2 - lat1)
    base = 0.08 if dist < 80 else 0.18
    # Opposite signs for reciprocal pairs; deterministic offsets for multi-edge bundles.
    sign = 1.0 if source < target else -1.0
    jitter = 0.025 * ((source + 2 * target) % 4)
    return sign * (base + jitter)


def draw_self_loop(ax: plt.Axes, xy: tuple[float, float], *, color: str, linewidth: float, alpha: float) -> None:
    x, y = xy
    dx = 10.0 if x < 0 else -10.0
    dy = 7.5 if y >= 0 else -7.5
    patch = FancyArrowPatch(
        (x - dx * 0.18, y + dy * 0.10),
        (x + dx * 0.18, y + dy * 0.10),
        connectionstyle="arc3,rad=1.55",
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=linewidth,
        color=color,
        alpha=alpha,
        zorder=3,
    )
    patch.set_path_effects([pe.withStroke(linewidth=linewidth + 1.5, foreground="white", alpha=0.85)])
    ax.add_patch(patch)


def draw_edge(
    ax: plt.Axes,
    *,
    nodes: list[str],
    source: int,
    target: int,
    color: str,
    linewidth: float,
    alpha: float,
    linestyle="-",
    zorder: int = 3,
) -> None:
    source_xy = NODE_POSITIONS[nodes[source]]
    target_xy = NODE_POSITIONS[nodes[target]]
    if source == target:
        draw_self_loop(ax, source_xy, color=color, linewidth=linewidth, alpha=alpha)
        return
    patch = FancyArrowPatch(
        source_xy,
        target_xy,
        connectionstyle=f"arc3,rad={edge_curvature(source, target, source_xy, target_xy):.3f}",
        arrowstyle="-|>",
        mutation_scale=9.5,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        alpha=alpha,
        shrinkA=12,
        shrinkB=14,
        zorder=zorder,
    )
    patch.set_path_effects([pe.withStroke(linewidth=linewidth + 1.35, foreground="white", alpha=0.70)])
    ax.add_patch(patch)


def draw_nodes(ax: plt.Axes, nodes: list[str]) -> None:
    for node in nodes:
        lon, lat = NODE_POSITIONS[node]
        ax.scatter(
            lon,
            lat,
            s=190,
            facecolor=NODE_COLORS[node],
            edgecolor="#1F1F1F",
            linewidth=0.8,
            zorder=6,
        )
        ax.text(
            lon,
            lat - 5.5,
            NODE_LABELS[node],
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="bold",
            color="#202020",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.72),
            zorder=7,
        )


def sorted_edges(matrix: np.ndarray, nodes: list[str], *, show_self_links: bool) -> list[tuple[int, int]]:
    edges = list(iter_edges(matrix, show_self_links=show_self_links))
    def length(edge: tuple[int, int]) -> float:
        s, t = edge
        if s == t:
            return 0.0
        x1, y1 = NODE_POSITIONS[nodes[s]]
        x2, y2 = NODE_POSITIONS[nodes[t]]
        return (x2 - x1) ** 2 + (y2 - y1) ** 2
    return sorted(edges, key=length, reverse=True)


def draw_panel(
    ax: plt.Axes,
    *,
    title: str,
    nodes: list[str],
    truth: np.ndarray,
    estimate: np.ndarray | None,
    show_missed: bool,
    show_self_links: bool,
    note: str | None = None,
) -> None:
    draw_basemap(ax)
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=7)
    ax.set_xticks([])
    ax.set_yticks([])

    if estimate is None:
        for source, target in sorted_edges(truth, nodes, show_self_links=show_self_links):
            draw_edge(
                ax, nodes=nodes, source=source, target=target,
                color=GROUND_TRUTH, linewidth=0.95, alpha=0.78, zorder=3
            )
    else:
        correct = np.logical_and(truth, estimate)
        false_pos = np.logical_and(~truth, estimate)
        missed = np.logical_and(truth, ~estimate)
        if show_missed:
            for source, target in sorted_edges(missed, nodes, show_self_links=show_self_links):
                draw_edge(
                    ax, nodes=nodes, source=source, target=target,
                    color=MISSED_TRUE, linewidth=0.55, alpha=0.40,
                    linestyle=(0, (3, 3)), zorder=2
                )
        for source, target in sorted_edges(correct, nodes, show_self_links=show_self_links):
            draw_edge(
                ax, nodes=nodes, source=source, target=target,
                color=TRUE_SELECTED, linewidth=1.35, alpha=0.96, zorder=4
            )
        for source, target in sorted_edges(false_pos, nodes, show_self_links=show_self_links):
            draw_edge(
                ax, nodes=nodes, source=source, target=target,
                color=FALSE_SELECTED, linewidth=1.25, alpha=0.96, zorder=5
            )
        visible_estimate = estimate.copy()
        if not show_self_links:
            np.fill_diagonal(visible_estimate, False)
        if not np.any(visible_estimate):
            note = note or "no off-diagonal edges selected"

    draw_nodes(ax, nodes)
    if note:
        ax.text(
            0.5, -0.075, note, transform=ax.transAxes,
            ha="center", va="top", fontsize=8.4, color="#555555", style="italic"
        )


def make_figure(
    nodes: list[str],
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
    show_self_links: bool,
    best_note: str,
    tecd_note: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.65), constrained_layout=False)
    fig.suptitle(title, fontsize=15.0, fontweight="bold", y=0.975)
    draw_panel(
        axes[0], title="(a) Ground truth", nodes=nodes, truth=truth, estimate=None,
        show_missed=False, show_self_links=show_self_links,
    )
    draw_panel(
        axes[1], title=f"(b) {best_label}", nodes=nodes, truth=truth, estimate=best,
        show_missed=show_missed, show_self_links=show_self_links, note=best_note,
    )
    draw_panel(
        axes[2], title=f"(c) {tecd_label}", nodes=nodes, truth=truth, estimate=tecd,
        show_missed=show_missed, show_self_links=show_self_links, note=tecd_note,
    )
    handles = [
        Line2D([0], [0], color=GROUND_TRUTH, lw=1.2, label="Ground-truth edge"),
        Line2D([0], [0], color=TRUE_SELECTED, lw=1.8, label="Correctly selected"),
        Line2D([0], [0], color=FALSE_SELECTED, lw=1.8, label="False positive"),
    ]
    if show_missed:
        handles.append(Line2D([0], [0], color=MISSED_TRUE, lw=1.0, linestyle=(0, (3, 3)), label="Missed true edge"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.4, frameon=False, bbox_to_anchor=(0.5, 0.015))
    fig.subplots_adjust(left=0.015, right=0.992, top=0.84, bottom=0.17, wspace=0.065)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not (0.0 < args.pc_alpha < 1.0):
        raise SystemExit("--pc-alpha must be in (0,1).")
    series, truth_full = load_timeseries_and_truth(args.data_file)
    n = series.shape[0]
    best_min_count = args.best_min_count if args.best_min_count is not None else math.ceil(n / 2)
    if not 1 <= args.tecd_min_count <= n:
        raise SystemExit(f"--tecd-min-count must be between 1 and {n}.")
    if not 1 <= best_min_count <= n:
        raise SystemExit(f"--best-min-count must be between 1 and {n}.")

    tecd_raw = load_prediction_array(args.tecd_pred, "TECD", args.tecd_orientation)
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
        best_raw = load_prediction_array(args.best_pred, "best baseline", args.best_orientation)
        if best_raw.shape[0] != n:
            raise ValueError(f"Best-baseline trajectory count {best_raw.shape[0]} does not match data count {n}.")

    best_full, best_counts_full = support_by_count(best_raw, min_count=best_min_count, score_threshold=0.0)
    tecd_full, tecd_counts_full = support_by_count(tecd_raw, min_count=args.tecd_min_count, score_threshold=args.tecd_threshold)

    nodes = [node.strip() for node in args.display_nodes.split(",") if node.strip()]
    unknown = [node for node in nodes if node not in ENSO_NODES]
    if unknown:
        raise SystemExit(f"Unknown ENSO display nodes: {', '.join(unknown)}")
    if len(nodes) < 2:
        raise SystemExit("--display-nodes must contain at least two variables.")
    idx = np.array([ENSO_NODES.index(node) for node in nodes], dtype=int)
    truth = truth_full[np.ix_(idx, idx)]
    best = best_full[np.ix_(idx, idx)]
    tecd = tecd_full[np.ix_(idx, idx)]
    best_counts = best_counts_full[np.ix_(idx, idx)]
    tecd_counts = tecd_counts_full[np.ix_(idx, idx)]

    title = args.system_title or f"Coupled-ENSO graph comparison: {args.data_file.stem}"
    make_figure(
        nodes,
        truth,
        best,
        tecd,
        best_label=args.best_label,
        tecd_label=args.tecd_label,
        title=title,
        output=args.output.expanduser().resolve(),
        dpi=args.dpi,
        show_missed=args.show_missed,
        show_self_links=args.show_self_links,
        best_note=f"selected in ≥{best_min_count}/{n} trajectories",
        tecd_note=f"selected in ≥{args.tecd_min_count}/{n} trajectories",
    )

    print("Support matrices use row=target, column=source for displayed nodes:")
    print(nodes)
    print("\nGround truth\n", truth.astype(int), sep="")
    print(f"\nBest baseline counts\n{best_counts.astype(int)}")
    print(f"\nBest baseline support (≥{best_min_count}/{n})\n{best.astype(int)}")
    print(f"\nTECD counts\n{tecd_counts.astype(int)}")
    print(f"\nTECD support (≥{args.tecd_min_count}/{n})\n{tecd.astype(int)}")
    print(f"\nWrote figure: {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
