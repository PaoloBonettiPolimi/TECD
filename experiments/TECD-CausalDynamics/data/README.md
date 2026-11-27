# CausalDynamics benchmark data (not bundled)

Download the **official CausalDynamics** data and released baseline evaluations
from https://huggingface.co/datasets/kausable/CausalDynamics and consult the
original benchmark documentation for its license and file layout.

Expected layout under this directory:

```text
data/
  simple/
    noise=0.00_confounder=False/
      data/*.nc
      eval/<baseline>/*.nc
    noise=0.50_confounder=False/
      data/*.nc
      eval/<baseline>/*.nc
    noise=0.00_confounder=True/
      data/*.nc
      eval/<baseline>/*.nc
  climate/
    coupled_atmos_ocean/
      data/*.nc
      eval/<baseline>/*.nc
    coupled_enso/               # actual name can depend on release
      data/*.nc
      eval/<baseline>/*.nc
```

The runners accept explicit `--simple-root` or `--data-dir` paths and need not
be placed inside this repository. Neither raw data nor benchmark-provided
baseline predictions are redistributed here.
