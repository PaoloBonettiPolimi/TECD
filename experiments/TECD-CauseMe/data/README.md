# CauseMe input datasets

Get the original datasets from the CauseMe benchmark portal: https://causeme.uv.es/ .

| Dataset family | Numbers of observed variables (`N`) | Series lengths (`T`) |
| --- | --- | --- |
| FinalCLIM | 5, 40 | 100, 250 |
| FinalCLIM2 | 5, 10, 20 | 100, 250, 500 |
| FinalWEATH | 5, 10 | 1000 |
| FinalWEATHnoise | 5, 10 | 1000 |

Each benchmark setting contains multiple realization files. Keep these data ZIPs here (for example, `FinalCLIM2_N-10_T-250.zip`), but do **not** commit downloaded datasets to the code repository. Use each script's `--experiments-root` argument to refer to the downloaded file or an unpacked directory.

The method scripts use inputs with observations as rows and variables as columns (`T x N`). If an input uses the opposite orientation, use the supported `--transpose` option when available.
