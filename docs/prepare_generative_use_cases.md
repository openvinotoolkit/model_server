# Exporting GEN AI Models {#ovms_docs_prepare_genai}

```{toctree}
---
maxdepth: 1
hidden:
---

ovms_docs_pull
ovms_demos_common_export
ovms_docs_pull_optimum

```

Prepare Hugging Face or ModelScope models using OVMS [pull mode](./pull_hf_models.md) (recommended). For OCI registry GGUF artifacts, use [pulling OCI models](./pull_oci_models.md).

Prepare models using [python script](../demos/common/export_models/README.md).

Prepare models using OVMS with python [optimum pull mode](./pull_optimum_cli.md).

> **Note:** For several large generative models on limited memory, use [Idle servable management](idle_servable_management.md) (preview). Configure `--cache_dir` to reduce model wake-up latency.
