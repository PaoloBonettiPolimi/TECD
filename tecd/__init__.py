"""Pandas-facing interface to the original TECD/TEFSSelectionModes implementation."""
from .api import TECDGraphResult, TECDTargetResult, discover_graph, discover_target

__all__ = ["discover_graph", "discover_target", "TECDGraphResult", "TECDTargetResult"]
