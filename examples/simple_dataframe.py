"""Minimal runnable example. Run from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tecd import discover_target, discover_graph

rng = np.random.default_rng(42)
n = 140
x = np.zeros(n)
y = np.zeros(n)
z = np.zeros(n)
for t in range(2, n):
    x[t] = 0.5 * x[t-1] + rng.normal()
    y[t] = 0.35 * y[t-1] + 0.9 * x[t-2] + rng.normal(scale=0.55)
    z[t] = 0.4 * z[t-1] + 0.7 * y[t-1] + rng.normal(scale=0.65)
df = pd.DataFrame({"X": x, "Y": y, "Z": z})

# First understand one target, then apply the same method to all targets.
result = discover_target(df, target="Y", pipeline="GHM", lags=[1, 2], k=3)
print("Selected parents of Y:")
print(result.edges.to_string(index=False))

full = discover_graph(df, pipeline="G", lags=[1, 2], k=3)
print("\nGrouped adjacency (source rows, target columns):")
print(full.adjacency())
