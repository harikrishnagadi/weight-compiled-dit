# Attribution & Build Notice (`engines/flux2_klein_4b/`)

This directory belongs to the **local Apple Silicon / CPU weight-compiled inference track** (separate from the GPU spatial-routing paper in `paper/` and `semantic_ralu/`).

- `iris_transformer_flux_compiled.c`, `iris_transformer_flux_cpu_compiled.c`, `iris_qwen3_compiled.c`, and `iris_dev_cpu_amx.c` are modified overlays derived from **Salvatore Sanfilippo's [`antirez/iris.c`](https://github.com/antirez/iris.c)** (MIT License).
- They are **not standalone build targets**: to compile them, clone upstream `antirez/iris.c` (which provides `iris.h`, `iris_dev.h`, `iris_kernels.h`, and `Makefile`) and drop these files into that source tree, setting `IRIS_SQ8_PATH` / `IRIS_LR_PATH` environment variables to your local quantized weights.
