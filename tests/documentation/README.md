# Documentation Tests

Run the existing executable Markdown command tests directly from model_server.
The harness does not import or check out the external validation repository.
Only run trusted pages: their code is executed with your account's permissions.

## Windows

From the repository root:

```powershell
python -m venv tests/.venv
tests/.venv/Scripts/python.exe -m pip install -r tests/requirements.txt
tests/.venv/Scripts/python.exe -m pytest tests/documentation/test_documentation.py --doc-file README.md --ovms-binary C:\Users\sys_k8sworker\Downloads\ovms_1112\ovms --doc-work-dir tests/.venv/documentation-work -s
```

`--ovms-binary` accepts an executable or an extracted package directory. The
`OVMS_BINARY` environment variable is an alternative. The package's
`setupvars.bat` is loaded automatically when available. Clients and installation
commands use the test virtual environment, not the embedded package Python.

## Linux

```sh
python3 -m venv tests/.venv
tests/.venv/bin/python -m pip install -r tests/requirements.txt
tests/.venv/bin/python -m pytest tests/documentation/test_documentation.py --doc-file README.md --ovms-image openvino/model_server:latest --doc-work-dir tests/.venv/documentation-work -s
```

Linux Docker examples require Docker. Binary examples can also use
`--ovms-binary /path/to/ovms`. Repeat `--doc-file` for multiple pages. With no
selection the root README is tested. Parameter IDs retain the `U-<path>` prefix.

To collect the existing demo/device matrix without starting services:

```sh
python -m pytest tests/documentation/test_documentation.py --doc-all --doc-device CPU --doc-device GPU --doc-device NPU --collect-only -q
```

Use the platform's `tests/.venv` interpreter for execution. Replace
`--collect-only` with `--ovms-image IMAGE` on Linux or `--ovms-binary DIRECTORY`
on Windows. `--doc-all` selects tracked and unignored untracked repository
Markdown files, excluding nested repositories. Repeat `--doc-device` to choose
devices; the default is `AUTO`, leaving OVMS to select a recommended device
unless a documented command sets `--target_device`. Use explicit `--doc-device`
values to run a CPU/GPU/NPU matrix. Collection includes existing sanity checks
and exclusions, not just runnable commands. The original suite's `.github`,
`.venv`, `.cache`, and `.pytest_cache` exclusions are preserved.

To check existing no-command pages without executing their contents:

```powershell
tests/.venv/Scripts/python.exe -m pytest tests/documentation/test_documentation.py --doc-all --doc-sanity-only -q
```

## Execution

The runner executes the existing `console`, `python`, platform `bat`/`bash`, and
MyST platform `{code}` fences. GUI walkthroughs, notebook execution, `text`
fences, and new platform scenarios are deliberately not added. Existing
no-command pages and Windows exclusions are retained in the coverage module.

Shell working directories and exported variables persist between commands.
Embedded expected output is validated rather than executed. OVMS configuration
commands run synchronously; serving commands run in the background and wait for
health/model readiness. Ports are assigned consistently to servers and clients.
Replacing OVMS preserves supporting services; final cleanup stops owned process
trees and containers. Scaling retains multiple model servers.

Examples run in a temporary workspace by default. `--doc-work-dir` retains
downloads and server logs for diagnosis and reuse. Windows `c:\models` paths
are relocated into that workspace except for the shared model pulls below. Dependencies, model downloads,
and inference require network access and suitable hardware. Default command and
startup timeout is 1500 seconds; override with `--doc-command-timeout`.
In AUTO mode, Linux OVMS containers receive available GPU and NPU device nodes.
Examples that explicitly target an unavailable GPU or NPU, and subsequent
dependent commands in their section, are skipped and recorded in the transcript.
Docker builds and containers inherit configured HTTP(S) and no-proxy settings;
documented proxy options take precedence. `apt-get install` runs with `-f -y`.
Each page/device work directory contains `execution.log`, with commands and
their stdout/stderr in execution order followed by complete OVMS logs when those
processes are stopped. Jenkins publishes these transcripts but excludes the
redundant standalone OVMS logs from documentation-test artifacts.

Pre-exported `OpenVINO/*-ov` text-generation and image-generation models can be reused from the
shared model cache. The default cache is `C:\models` on Windows and `~/models`
on Linux; set `DOC_MODEL_CACHE` or pass `--doc-model-cache` to override it.
OVMS reads and downloads those models directly in that shared directory and may
write `graph.pbtxt` and downloaded LoRA adapters there. Run one documentation test at a time and ensure other
workloads do not modify the same model concurrently. Page configuration files
remain in the work directory. Conversion, explicit overwrite, GGUF, separate draft sources,
other tasks and other repositories use the isolated workspace instead.
Linux Docker reuse covers `/models` mounts from `$HOME/models`, `$PWD/models`,
and `$(pwd)/models`; the shared model cache is mounted separately from page-local
configuration. Compiled OpenVINO caches are not shared. `--doc-work-dir` controls
logs and scratch space separately.

Model-server clones and raw source downloads use this checkout, not GitHub main.
Staged clones include tracked working-tree changes; add new files to Git before
testing them. The runner reports the checkout revision and refuses to reuse a
staged clone when the checkout has changed; use a fresh `--doc-work-dir` then.
Demo Python installs are isolated under `tests/.venv/documentation-clients`.
Use `--doc-client-python PATH` to select a different Python for a demo whose
dependencies require it. The string-output demo selects Python 3.10 by default
and reports a skip when that interpreter is unavailable.
The existing optimum-cli fixture supplies export dependencies. Sample videos
reuse the functional-test download helper; `--doc-sample-videos DIRECTORY`
avoids downloading them again. The existing Process and port-probe helpers are
also reused without loading functional-suite initialization hooks.

The migrated command paths include audio device sections, scaling topology and
NGINX configuration, C API container execution, RTSP background services, and
bounded benchmark workloads. External services and tools still need to be
available: Docker on Linux, MediaMTX/FFmpeg for RTSP, suitable accelerator
hardware, and authentication for gated models. Missing requirements fail or
produce the existing explicit platform/device skip, not a successful test.

Spelling, remote-link checks, and GUI automation are outside this command-test
migration. Full device/runtime validation requires the Linux and Windows CI
nodes; collection alone is not evidence that a demo passes.

Offline harness checks:

```sh
python -m pytest tests/documentation/test_runner.py -q
```

Jenkins documentation stages use the repository's `tests/.venv`, pass changed
pages via `--doc-file`, and archive logs and JUnit reports. Linux uses the built
image or the main image. Windows uses the built ZIP or the main package;
`DOC_TEST_OVMS_BINARY` overrides it with a package already on the test node.
Jenkins uses AUTO only. The job selects changed Markdown pages and the nearest
demo README for changed files under `demos/`; commit-message file overrides may
narrow that list. Review selected commands before execution: some documentation changes system settings
or installs services and requires a disposable, appropriately provisioned host.
The Windows service, developer, bare-metal installation and llama-swap pages are
explicitly skipped because they require privileged host changes or an installed
service; validate them separately on an isolated Windows machine.
Windows system installation commands, including `winget install`, are blocked;
install MediaMTX separately before running streaming scenarios.
Only test logs and pytest reports are archived, not source checkouts or shell
environment snapshots.