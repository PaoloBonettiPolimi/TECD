#!/usr/bin/env python3
"""Plot four map-based causal graphs for a CausalDynamics coupled-ENSO case.

Panels:
    1. Ground truth from the CausalDynamics NetCDF input.
    2. Best released benchmark (PCMCI+ by default).
    3. VAR.
    4. TECD-GHM.

The script standardizes all adjacency matrices to the convention used by the
local VAR and TECD result exports: ``adj[target, source] == 1`` means
``source -> target``.

Expected inputs
---------------
* ``--data-file``: CausalDynamics NetCDF input, e.g.
  data/climate/coupled_enso_modes/data/AO_N10_T1000.nc
* ``--tecd-pred``: TECD saved support array, normally the ``lags_target_source``
  .npy array created by the CausalDynamics runner.
* ``--var-pred``: VAR saved support array, normally the
  ``selected_lags_target_source`` .npy array.
* either ``--best-pred`` or ``--run-pcmciplus``:
    - ``--best-pred`` loads a trajectory-by-edge PCMCI+ array. The default
      orientation is source x target, matching the CausalDynamics baselines.
    - ``--run-pcmciplus`` reruns PCMCI+ on the supplied climate input. It needs
      only tigramite, which is already part of the CausalDynamics PCMCI baseline.

For a fully reproducible released-method comparison without IDTxl/F-PCMCI,
use the IOB configuration: ``IOB_N10_T1000.nc``. PCMCI+ is the strongest
released method for that individual ENSO system in the matched results, and it
can be rerun with Tigramite alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
import xarray as xr

try:
    from mpl_toolkits.basemap import Basemap
except ImportError as exc:  # pragma: no cover - dependency check
    raise SystemExit(
        "This script needs Basemap. Install it with `pip install basemap`."
    ) from exc


# The climate-generation code uses this exact ordering for the coupled-ENSO
# systems. See scripts/generate_climate.py in CausalDynamics.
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

# Geographic positions (longitude, latitude) used for the map figure.
# They are schematic locations of the climate indices/modes, not exact region
# boundaries. The layout preserves the Pacific, Indian, and Atlantic context.
NODE_POSITIONS = {
    "Nino34": (-120.0, 0.0),
    "WWV": (150.0, 2.0),
    "NPMM": (-155.0, 26.0),
    "SPMM": (-135.0, -27.0),
    "IOB": (84.0, -7.0),
    "IOD": (63.0, -15.0),
    "SIOD": (72.0, -32.0),
    "TNA": (-48.0, 17.0),
    "ATL3": (-15.0, 0.0),
    "SASD": (-13.0, -26.0),
}

# Display labels can be changed here without changing the data ordering.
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
    "Nino34": "#4D4D4D",  # ENSO core
    "WWV": "#79B8B8",
    "NPMM": "#4D8D8A",
    "SPMM": "#8B8A22",
    "IOB": "#7DBE4D",
    "IOD": "#2E4CE6",
    "SIOD": "#7A1F8F",
    "TNA": "#BE6A9D",
    "ATL3": "#C2723D",
    "SASD": "#E0A047",
}

# When truth contains both directions between two nodes, use opposite curve
# signs so that the directed pair remains distinguishable.
def _pair_curvature(source: int, target: int) -> float:
    if source == target:
        return 0.0
    sign = 1.0 if source < target else -1.0
    # Different magnitudes reduce superposition for longer cross-basin links.
    return sign * (0.13 + 0.03 * ((source + target) % 3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a four-panel CausalDynamics coupled-ENSO graph comparison."
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
        help="CausalDynamics climate input NetCDF file containing adjacency_matrix.",
    )
    parser.add_argument(
        "--tecd-pred",
        type=Path,
        required=True,
        help="TECD target-by-source support .npy, preferably lags_target_source.",
    )
    parser.add_argument(
        "--var-pred",
        type=Path,
        required=True,
        help="VAR target-by-source support .npy, preferably selected_lags_target_source.",
    )
    best_group = parser.add_mutually_exclusive_group(required=True)
    best_group.add_argument(
        "--best-pred",
        type=Path,
        help=(
            "Released-method predictions .npy. By default the file is interpreted "
            "as source-by-target, as in CausalDynamics baseline classes."
        ),
    )
    best_group.add_argument(
        "--run-pcmciplus",
        action="store_true",
        help="Rerun the PCMCI+ released baseline on --data-file using Tigramite.",
    )
    parser.add_argument(
        "--best-label",
        default="Best released: PCMCI+",
        help="Panel title for the released-method comparison.",
    )
    parser.add_argument(
        "--best-orientation",
        choices=["source_target", "target_source"],
        default="source_target",
        help="Orientation of --best-pred. Default: source_target.",
    )
    parser.add_argument(
        "--consensus-threshold",
        type=float,
        default=0.50,
        help="Trajectory fraction required to retain an estimated edge. Default: 0.50.",
    )
    parser.add_argument(
        "--tecd-label",
        default="TECD-GHM ($k=5$)",
        help="Panel title for the proposed-method graph.",
    )
    parser.add_argument(
        "--display-nodes",
        default=",".join(ENSO_NODES),
        help=(
            "Comma-separated coupled-ENSO variables to display. The default shows all ten. "
            "For the six-mode map-like subgraph in the paper-style visualization, use "
            "'Nino34,NPMM,SPMM,IOB,IOD,SIOD'."
        ),
    )
    parser.add_argument(
        "--layout",
        choices=["2x2", "1x4"],
        default="2x2",
        help="Panel layout. Default: 2x2, which is more readable for map panels.",
    )
    parser.add_argument(
        "--system-title",
        default=None,
        help="Optional title above the four panels. Default derives it from the NetCDF stem.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("causaldynamics_enso_graph_comparison.pdf"),
        help="Output path. PDF, PNG, and SVG are supported. Default: PDF.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Raster DPI when the output is PNG. Default: 300.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure after saving it.",
    )
    return parser.parse_args()


def load_timeseries_and_truth(data_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return standardized trajectories and target-by-source truth adjacency."""
    ds = xr.open_dataset(data_file)
    if "time_series" not in ds:
        raise ValueError(f"{data_file} does not contain 'time_series'.")
    if "adjacency_matrix_summary" in ds:
        truth_source_target = ds["adjacency_matrix_summary"].to_numpy()
    elif "adjacency_matrix" in ds:
        truth_source_target = ds["adjacency_matrix"].to_numpy()
    else:
        raise ValueError(f"{data_file} does not contain a ground-truth adjacency matrix.")

    ts = ds["time_series"].to_numpy()
    if ts.ndim == 4:
        ts = ts[..., 0]
    if ts.ndim != 3:
        raise ValueError("Expected time_series with 3 or 4 dimensions.")

    # CausalDynamics inputs are (time, trajectory, node); use (trajectory,time,node).
    trajectories = ts.transpose(1, 0, 2).astype(float, copy=False)
    trajectories = np.nan_to_num(trajectories)
    trajectories = (trajectories - trajectories.mean(axis=(0, 1), keepdims=True)) / (
        trajectories.std(axis=(0, 1), keepdims=True) + 1e-8
    )

    # CausalDynamics data labels use source row, target column. This plotting
    # script adopts target row, source column so `A[target, source]` means an
    # arrow from source to target, matching the TECD and VAR result exports.
    truth_target_source = np.asarray(truth_source_target, dtype=bool).T
    return trajectories, truth_target_source


def consensus_adjacency(
    array_path: Path,
    *,
    orientation: str,
    threshold: float,
) -> np.ndarray:
    """Load a 2D/3D array and return a binary target-by-source consensus graph."""
    if array_path.suffix.lower() != ".npy":
        raise ValueError(
            f"Expected a .npy prediction array, but received {array_path}. "
            "CausalDynamics eval/*.nc files contain summary metrics, not graph estimates."
        )
    arr = np.asarray(np.load(array_path))
    if arr.ndim == 2:
        selected = arr > 0
    elif arr.ndim == 3:
        selected = (arr > 0).mean(axis=0) >= threshold
    else:
        raise ValueError(f"Expected a 2D or 3D adjacency array in {array_path}; got {arr.shape}.")

    if orientation == "source_target":
        selected = selected.T
    elif orientation != "target_source":
        raise ValueError(f"Unknown orientation: {orientation}")
    return np.asarray(selected, dtype=bool)


def run_pcmciplus(trajectories: np.ndarray, *, pc_alpha: float = 0.05) -> np.ndarray:
    """Run the repository PCMCI+ configuration and return target-by-source support.

    This is the same one-step setup used by
    ``src/causaldynamics/baselines/pcmci.py``: ParCorr with analytic
    significance, ``tau_min=tau_max=1``, and ``pc_alpha=0.05``. It avoids the
    optional IDTxl dependency required by F-PCMCI.
    """
    try:
        from tigramite import data_processing as pp
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI
    except Exception as exc:
        raise SystemExit(
            "Could not import Tigramite for --run-pcmciplus: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    estimates: list[np.ndarray] = []
    for trajectory_index, trajectory in enumerate(trajectories):
        try:
            estimator = PCMCI(
                dataframe=pp.DataFrame(trajectory),
                cond_ind_test=ParCorr(significance="analytic"),
                verbosity=0,
            )
            results = estimator.run_pcmciplus(
                tau_min=1, tau_max=1, pc_alpha=pc_alpha
            )
            # The CausalDynamics PCMCI+ wrapper saves this matrix directly in
            # source-by-target convention. Convert to target-by-source to match
            # the TECD and VAR result exports used by this plotting script.
            adjacency_source_target = (
                np.asarray(results["p_matrix"][..., -1]) < pc_alpha
            )
        except Exception as exc:
            raise SystemExit(
                "PCMCI+ failed while processing trajectory "
                f"{trajectory_index}: {type(exc).__name__}: {exc}"
            ) from exc
        estimates.append(adjacency_source_target.T)

    return np.mean(np.stack(estimates, axis=0), axis=0) >= 0.5

def _draw_basemap(ax: plt.Axes) -> Basemap:
    basemap = Basemap(
        projection="cyl",
        llcrnrlon=-180,
        urcrnrlon=180,
        llcrnrlat=-55,
        urcrnrlat=55,
        resolution="c",
        ax=ax,
    )
    basemap.drawmapboundary(fill_color="#F7FBFF", linewidth=0.55)
    basemap.fillcontinents(color="#EFEDE7", lake_color="#F7FBFF", zorder=0)
    basemap.drawcoastlines(color="#A6A6A6", linewidth=0.35, zorder=1)
    basemap.drawcountries(color="#D0D0D0", linewidth=0.20, zorder=1)
    basemap.drawparallels([-30, 0, 30], color="#D9D9D9", linewidth=0.25, dashes=[2, 2])
    basemap.drawmeridians(
        [-120, -60, 0, 60, 120], color="#D9D9D9", linewidth=0.25, dashes=[2, 2]
    )
    return basemap


def _draw_directed_edge(
    ax: plt.Axes,
    source_xy: tuple[float, float],
    target_xy: tuple[float, float],
    *,
    source_index: int,
    target_index: int,
    color: str,
    alpha: float,
    linewidth: float,
    linestyle: str = "-",
    zorder: int = 2,
) -> None:
    """Draw a curved directed edge in geographic coordinates."""
    if source_index == target_index:
        x, y = source_xy
        dx = 8.5 if x < 0 else -8.5
        dy = 7.0 if y >= 0 else -7.0
        loop = FancyArrowPatch(
            (x - dx * 0.28, y + dy * 0.12),
            (x + dx * 0.30, y + dy * 0.16),
            connectionstyle="arc3,rad=1.5",
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=linewidth,
            linestyle=linestyle,
            color=color,
            alpha=alpha,
            shrinkA=6,
            shrinkB=7,
            zorder=zorder,
        )
        ax.add_patch(loop)
        return

    arrow = FancyArrowPatch(
        source_xy,
        target_xy,
        connectionstyle=f"arc3,rad={_pair_curvature(source_index, target_index):.2f}",
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        alpha=alpha,
        shrinkA=11,
        shrinkB=13,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def _draw_nodes(ax: plt.Axes, nodes: list[str], active_mask: np.ndarray) -> None:
    """Draw geographic mode locations using a stable layout in every panel."""
    for idx, node in enumerate(nodes):
        lon, lat = NODE_POSITIONS[node]
        active = bool(active_mask[idx])
        face = NODE_COLORS[node] if active else "#D5D5D5"
        alpha = 1.0 if active else 0.45
        ax.scatter(
            lon,
            lat,
            s=185,
            facecolor=face,
            edgecolor="#1F1F1F",
            linewidth=0.75,
            alpha=alpha,
            zorder=6,
        )
        ax.text(
            lon,
            lat - 5.3,
            NODE_LABELS[node],
            ha="center",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color="#202020" if active else "#777777",
            zorder=7,
        )


def draw_panel(
    ax: plt.Axes,
    *,
    title: str,
    nodes: list[str],
    observed: np.ndarray,
    truth: np.ndarray,
    active_mask: np.ndarray,
    ground_truth_panel: bool,
) -> None:
    """Draw one geographic graph panel.

    For estimated panels, all true edges are shown in a faint background. A
    selected true edge is overlaid in dark blue; a selected false positive is
    orange-red. This keeps errors interpretable without hiding the true graph.
    """
    _draw_basemap(ax)

    p = len(nodes)
    for target in range(p):
        for source in range(p):
            source_xy = NODE_POSITIONS[nodes[source]]
            target_xy = NODE_POSITIONS[nodes[target]]
            is_true = bool(truth[target, source])
            is_selected = bool(observed[target, source])

            if ground_truth_panel:
                if is_true:
                    _draw_directed_edge(
                        ax,
                        source_xy,
                        target_xy,
                        source_index=source,
                        target_index=target,
                        color="#202020",
                        alpha=0.78,
                        linewidth=0.8,
                        zorder=3,
                    )
                continue

            # Background ground-truth edge. It becomes visible as a dashed
            # omission when the estimator does not select it.
            if is_true:
                _draw_directed_edge(
                    ax,
                    source_xy,
                    target_xy,
                    source_index=source,
                    target_index=target,
                    color="#B8B8B8",
                    alpha=0.45,
                    linewidth=0.55,
                    linestyle="--" if not is_selected else "-",
                    zorder=2,
                )

            if is_selected:
                edge_color = "#175A7D" if is_true else "#C45A28"
                _draw_directed_edge(
                    ax,
                    source_xy,
                    target_xy,
                    source_index=source,
                    target_index=target,
                    color=edge_color,
                    alpha=0.96,
                    linewidth=1.15,
                    zorder=4,
                )

    _draw_nodes(ax, nodes, active_mask)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)
    ax.set_xticks([])
    ax.set_yticks([])


def make_figure(
    nodes: list[str],
    truth: np.ndarray,
    best: np.ndarray,
    var: np.ndarray,
    tecd: np.ndarray,
    *,
    best_label: str,
    tecd_label: str,
    title: str,
    layout: str,
    output: Path,
    dpi: int,
    show: bool,
) -> None:
    expected_shape = (len(nodes), len(nodes))
    if truth.shape != expected_shape:
        raise ValueError(
            f"Expected a {expected_shape[0]}x{expected_shape[1]} graph after subsetting; "
            f"received {truth.shape}."
        )
    for name, arr in {"best": best, "VAR": var, "TECD": tecd}.items():
        if arr.shape != truth.shape:
            raise ValueError(f"{name} graph shape {arr.shape} does not match truth {truth.shape}.")

    active_mask = truth.any(axis=0) | truth.any(axis=1)
    if layout == "2x2":
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.4), constrained_layout=False)
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, 4, figsize=(17.4, 4.6), constrained_layout=False)
        axes = np.ravel(axes)
    panels = [
        ("Ground truth", truth, True),
        (best_label, best, False),
        ("VAR", var, False),
        (tecd_label, tecd, False),
    ]
    for ax, (panel_title, matrix, is_truth) in zip(axes, panels):
        draw_panel(
            ax,
            title=panel_title,
            nodes=nodes,
            observed=matrix,
            truth=truth,
            active_mask=active_mask,
            ground_truth_panel=is_truth,
        )

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)
    legend_handles = [
        Line2D([0], [0], color="#202020", lw=1.0, label="True directed edge"),
        Line2D([0], [0], color="#175A7D", lw=1.5, label="Correctly selected edge"),
        Line2D([0], [0], color="#C45A28", lw=1.5, label="Selected false positive"),
        Line2D([0], [0], color="#B8B8B8", lw=0.8, ls="--", label="Missed true edge"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    if layout == "2x2":
        fig.subplots_adjust(left=0.025, right=0.995, top=0.90, bottom=0.10, hspace=0.26, wspace=0.07)
    else:
        fig.subplots_adjust(left=0.02, right=0.995, top=0.84, bottom=0.13, wspace=0.08)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    print(f"Saved {output.resolve()}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.consensus_threshold <= 1.0:
        raise SystemExit("--consensus-threshold must lie in (0, 1].")

    trajectories, truth = load_timeseries_and_truth(args.data_file)
    tecd = consensus_adjacency(
        args.tecd_pred,
        orientation="target_source",
        threshold=args.consensus_threshold,
    )
    var = consensus_adjacency(
        args.var_pred,
        orientation="target_source",
        threshold=args.consensus_threshold,
    )

    if args.run_pcmciplus:
        best = run_pcmciplus(trajectories)
    else:
        best = consensus_adjacency(
            args.best_pred,
            orientation=args.best_orientation,
            threshold=args.consensus_threshold,
        )

    nodes = [node.strip() for node in args.display_nodes.split(",") if node.strip()]
    unknown = [node for node in nodes if node not in ENSO_NODES]
    if unknown:
        raise SystemExit(f"Unknown coupled-ENSO display nodes: {', '.join(unknown)}")
    if len(nodes) < 2:
        raise SystemExit("--display-nodes must contain at least two variables.")
    indices = np.array([ENSO_NODES.index(node) for node in nodes], dtype=int)
    truth = truth[np.ix_(indices, indices)]
    best = best[np.ix_(indices, indices)]
    var = var[np.ix_(indices, indices)]
    tecd = tecd[np.ix_(indices, indices)]

    title = args.system_title or f"Coupled-ENSO graph comparison: {args.data_file.stem}"
    make_figure(
        nodes,
        truth,
        best,
        var,
        tecd,
        best_label=args.best_label,
        tecd_label=args.tecd_label,
        title=title,
        layout=args.layout,
        output=args.output,
        dpi=args.dpi,
        show=args.show,
    )


if __name__ == "__main__":
    main()
