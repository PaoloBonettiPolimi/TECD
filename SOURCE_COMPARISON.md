# Implementation comparison and provenance

All four uploaded `tefs_local` copies were compared file-by-file, including Python abstract syntax trees (AST) with docstrings removed. **Every Python file has identical executable AST across all four archives.** The only differences are source comments and docstring text (including one minor spelling correction and optional estimator references).

The files in `tefs_local/` are copied **byte-for-byte** from `tefs_local(9).zip`; no algorithm code was edited.

| File | Chosen source SHA-256 |
|:--|:--|
| `__init__.py` | `4a5313c3e616853c47eba4ab8a1de738ef5332dca88f1e8b50530d70c8bc2d37` |
| `core.py` | `5de9591f80d5378619bf975d3fc72d74c9178bf4d0a663c3a5b569f0b3e433c8` |
| `estimation.py` | `af22e8c3013022c952bee230d717e44aa567a05463ebf1591915e51b3b343e28` |
| `metrics.py` | `730e2adc5e4e837d34325ab5c7653fc0e4886651d306b349e6b60bf86e6b348a` |
| `selection_modes.py` | `1b05dd18bc534e9859f1223d5a5a76d2f8472cd5e5bec0399361f538510c870d` |
| `types.py` | `ee5a8cd972565315ae1d59c206425aac8106908db1c4b2dba3341af8b94b2f04` |

## Difference summary

- `core.py`: one variant removes a commented-out parameter (`#k: int,`).
- `estimation.py`: one variant corrects a docstring spelling error; another changes LaTeX escapes in a docstring and adds two links in comments. No estimator computations differ.
- `selection_modes.py`, `metrics.py`, `types.py`, `__init__.py`: identical byte-for-byte across all four copies.

## Adapter changes

`tecd/api.py` is new: it validates DataFrames, optionally standardizes columns, excludes a target from its source candidates, maps pipeline labels to the original `TEFSSelectionModes`, and assembles output tables. It does not modify the underlying estimators or backward elimination procedures.

## Supported six combinations

G, H, GH, M, GM, GHM. HM is not exposed by the supplied class and is intentionally not synthesized.
