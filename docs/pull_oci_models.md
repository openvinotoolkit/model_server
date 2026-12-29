# Pulling models from OCI registries {#ovms_docs_pull_oci}

OpenVINO Model Server can pull a GGUF model artifact from an OCI Distribution registry. OCI pulling uses the registry manifest and blob APIs directly; it does not start a Docker daemon or unpack a container filesystem.

## Pulling a Docker Model Runner artifact

Prefix the OCI reference with `oci://`:

```text
ovms --pull --source_model oci://docker.io/ai/gemma3:latest --model_repository_path /models --model_name gemma3 --task text_generation
```

Docker Hub is also accepted with an implied registry:

```text
ovms --pull --source_model oci://ai/gemma3:latest --model_repository_path /models --model_name gemma3 --task text_generation
```

The pull mode command downloads the selected GGUF weight, creates the model directory and writes `graph.pbtxt`. GGUF model IDs and quantization filenames follow the existing GGUF pull behavior.

`--gguf_filename` is optional when the OCI artifact contains exactly one supported GGUF layer. OVMS selects that file automatically and uses it in `graph.pbtxt`. When the artifact contains several GGUF files, OVMS prints the available filenames and requires `--gguf_filename` to select one, for example `--gguf_filename gemma-3-12b-it-Q4_K_M.gguf`.

## Reference format

OCI references use:

```text
oci://<registry>/<repository>:<tag>
oci://<registry>/<repository>@<digest>
oci://<repository>:<tag>
oci://<repository>@<digest>
```

Examples:

- `oci://docker.io/ai/gemma3:latest`
- `oci://registry.example.com/team/model:v1`
- `oci://registry.example.com/team/model@sha256:...`

References without a registry use `docker.io`. References without an explicit tag use `latest`.

## Authentication

Docker Hub public pulls use the standard Docker Registry Bearer token endpoint.

For private OCI registries, set `OCI_TOKEN`:

```text
export OCI_TOKEN="<registry-bearer-token>"
ovms --pull --source_model oci://registry.example.com/team/model:v1 --model_repository_path /models --model_name model --task text_generation
```

`OCI_TOKEN` is separate from `HF_TOKEN`. An Hugging Face token is not used to authenticate OCI registry requests.

For a registry that supplies a Bearer challenge, OVMS exchanges the challenge for a pull token. The challenge must provide a realm and, when required, a service.

## Manifest indexes

When the resolved reference returns an OCI image index, OVMS selects a manifest for:

- `linux/amd64` on AMD64 hosts
- `linux/arm64` on ARM64 hosts

The pull fails when no matching Linux platform descriptor is available. Multi-platform selection cannot be configured explicitly in the initial implementation.

## Supported artifacts

The initial implementation supports one GGUF weight per model artifact, with these weight media types:

- `application/vnd.docker.ai.gguf.v3`
- `application/vnd.cncf.model.weight.v1.raw`

A layer filename is taken from `org.cncf.model.filepath` or `org.opencontainers.image.title` when present. Otherwise OVMS uses `model.gguf`.

The implementation verifies the descriptor size and SHA-256 digest when the digest uses the `sha256` algorithm.

## Limitations

The initial OCI pull implementation does not support:

- OCI filesystem/container image extraction
- General OCI image unpacking or layer execution
- OpenVINO IR OCI packaging
- OCI push operations
- LoRA or multimodal projector weight selection
- OCI artifacts containing multiple GGUF weights
- Docker registry username/password configuration
- Automatic OCI model conversion

Unsupported or ambiguous artifact types return an explicit error instead of attempting to unpack or execute them.

## Pull and start

OCI references can also be pulled and started in one command by omitting `--pull`:

```text
ovms --source_model oci://docker.io/ai/gemma3:latest --model_repository_path /models --model_name gemma3 --task text_generation
```

The server downloads the artifact, creates `graph.pbtxt`, and starts with the resulting model directory.
