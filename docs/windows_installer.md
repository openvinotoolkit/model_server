# Windows Installer {#ovms_docs_windows_installer}

OpenVINO Model Server (OVMS) provides a graphical Windows installer, `OVMS-Setup.exe`, as an
alternative to the [zip package](deploying_server_baremetal.md). It walks you through choosing
Python support, optional accelerator components, how OVMS should run, and where your models and
settings are stored, then installs everything needed to start serving models.

## What the installer does

- Installs the OVMS executable, licenses, and required runtime files under
  `%ProgramFiles%\OVMS` by default (you can choose a different folder).
- Lets you pick how Python support is provided, or skip Python entirely.
- Lets you add optional accelerator and model-format components (Intel GPU, Intel NPU, eSpeak
  text-to-speech, ONNX/PaddlePaddle/TensorFlow frontends).
- Sets up a default model repository (`C:\models` unless you change it).
- Optionally adds OVMS to your `PATH` so it can be run from any terminal.
- Lets you choose whether OVMS runs automatically as a Windows service or manually from a
  terminal.
- Creates Start Menu shortcuts to start, stop, repair, and uninstall OVMS.

The installer package is self-contained: it does not download anything from the internet during
installation.

## Before you install

- A 64-bit version of Windows 11 (or a supported Windows Server release) is required.
- Installing OVMS as an automatic Windows service, or installing to a system-protected
  location, requires administrator privileges; Windows will prompt for elevation if needed.
- If you are upgrading or reinstalling, the installer detects an existing OVMS installation
  registered on your system automatically (see [Reinstalling, repairing, and upgrading](#reinstalling-repairing-and-upgrading)
  below).

## Installation walkthrough

1. **Welcome and license** — read and accept the license to continue.
2. **Choose install location** — the default is `%ProgramFiles%\OVMS`. Change this if you need
   OVMS installed somewhere else.
3. **Choose components** — select a Python mode and any optional components (see
   [Choosing components](#choosing-components) below).
4. **Additional options** — choose:
   - Whether to add OVMS to your `PATH`.
   - Your model repository folder (default `C:\models`).
   - Whether OVMS should run as an automatic Windows service or be started manually.
5. **Runtime summary** — review a summary of your selected Python mode, detected CPU, and
   detected Intel GPU/NPU hardware and driver status before installation begins.
6. **Install** — files are copied, Python (if selected) is validated or configured, PATH and
   service setup run, and Start Menu shortcuts are created.
7. **Finish** — completes the wizard. Use the **Start OVMS Server** Start Menu shortcut (or
   `ovms.exe` from a terminal) whenever you're ready to run the server.

## Choosing components

The core OVMS engine is always installed. Everything else is optional:

| Component | What it adds |
|---|---|
| **System Python** | Uses a Python installation already on your machine. Pick this if you want to manage your own Python environment. |
| **Embedded Python** | Installs a bundled, self-contained Python runtime — nothing to set up separately. |
| **No Python** | Skips Python entirely. Choose this if you only serve models that don't need Python custom nodes or Jinja chat-template rendering. |
| **eSpeak** | Adds text-to-speech support. |
| **Intel NPU** | Adds support for running models on an Intel NPU. |
| **Intel GPU** | Adds support for running models on an Intel GPU. |
| **OpenCV** | Adds OpenCV-based image decoding used by some MediaPipe graphs. |
| **ONNX frontend** | Adds support for loading ONNX models directly. |
| **PaddlePaddle frontend** | Adds support for loading PaddlePaddle models directly. |
| **TensorFlow / TensorFlow Lite frontend** | Adds support for loading TensorFlow and TensorFlow Lite models directly. |

Only one Python mode can be active at a time; the other optional components can be combined
freely to match your use case. If you're unsure, Embedded Python plus your required
accelerator/frontend components is a safe default.

## Running OVMS: automatic service vs. manual start

- **Automatic (Windows service)** — OVMS starts automatically in the background whenever
  Windows starts, without requiring a signed-in user. This is the recommended option for
  always-on deployments. The service runs under a restricted account by default.
- **Manual** — OVMS is configured but not started automatically. Start it yourself from the
  **Start OVMS Server** Start Menu shortcut, or by running `ovms.exe` from a terminal, whenever
  you need it.

## Start Menu shortcuts

After installation, the Start Menu includes:

- **Start OVMS Server** — opens a terminal and starts OVMS using your saved settings.
- **Stop OVMS Server** — stops a server that was started manually.
- **Repair OVMS Server** — re-validates and repairs the current installation (see below).
- **Uninstall OpenVINO Model Server** — launches the standard Windows uninstaller.

## Where things are installed

| What | Default location |
|---|---|
| Program files | `%ProgramFiles%\OVMS` |
| Your settings, logs, and downloads | `%LOCALAPPDATA%\OVMS` |
| Model repository | `C:\models` (changeable during setup) |
| Windows service data (automatic mode only) | `%ProgramData%\OVMS` |
| Setup log | `OVMSSetup.log`, next to the installer executable |

## Reinstalling, repairing, and upgrading

If you run the installer again while OVMS is already installed, it detects the existing
installation and offers to:

- **Repair or upgrade** the existing installation in place — this is the usual choice when
  installing a newer version or fixing a broken installation. It updates files, adds or removes
  optional components to match your new selections, and regenerates any missing configuration,
  while preserving your model repository and settings.
- **Uninstall the existing installation, then exit** — removes the current installation without
  installing anything new.

You can also run **Repair OVMS Server** from the Start Menu at any time to validate and restore
the current installation without starting the full wizard.

## Uninstalling

Use **Uninstall OpenVINO Model Server** from the Start Menu, or the standard Windows "Apps &
features" settings page. The uninstaller removes the OVMS program files, the Windows service (if
installed), and any PATH entries it added. You are asked what to do with your per-user OVMS data
in `%LOCALAPPDATA%\OVMS`:

- **Keep everything** — preserves your settings, logs, and downloaded models.
- **Remove settings and logs, keep models** — clears configuration and working-state data while
  keeping your model files in place.
- **Remove everything** — deletes all OVMS data for your user account, including models.

## Unattended / IT-managed installation

System administrators who need to deploy OVMS across multiple machines without the interactive
wizard can run the installer silently, selecting the Python mode and components from the command
line.

Standard silent modes are supported:

```text
OVMS-Setup.exe /SILENT
OVMS-Setup.exe /VERYSILENT
OVMS-Setup.exe /SUPPRESSMSGBOXES /NORESTART
```

Choose optional components with `/COMPONENTS` (the core engine is always installed and does not
need to be listed):

```text
OVMS-Setup.exe /VERYSILENT /COMPONENTS="python_system,gpu,opencv_mp"
OVMS-Setup.exe /VERYSILENT /COMPONENTS="python_embedded,onnx_frontend,paddle_frontend"
OVMS-Setup.exe /VERYSILENT /COMPONENTS="python_none"
```

Or select just the Python mode with `/PYTHONMODE` (`system`, `embedded`, or `none`), optionally
combined with other components via `/COMPONENTS`:

```text
OVMS-Setup.exe /VERYSILENT /COMPONENTS="gpu,opencv_mp" /PYTHONMODE=system
OVMS-Setup.exe /VERYSILENT /COMPONENTS="onnx_frontend" /PYTHONMODE=embedded
OVMS-Setup.exe /VERYSILENT /PYTHONMODE=none
```

Running the installer silently while OVMS is already installed automatically repairs/upgrades
the existing installation using the newly specified components.

### Installing multiple independent copies side by side

By default, running the installer while OVMS is already installed upgrades/repairs that existing
installation rather than creating a second one. If you need an independent, side-by-side copy —
for example, to test a new version without touching your existing installation — add
`/MULTIINSTANCE=1` together with an explicit `/DIR` pointing at a different folder:

```text
OVMS-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /MULTIINSTANCE=1 /DIR="C:\OVMS-test" /COMPONENTS="python_none,gpu" /PYTHONMODE=none
```

A `/MULTIINSTANCE=1` install is independent in some ways but not completely isolated from other
installations on the same machine:

- It installs into the `/DIR` folder you specify, without upgrading or repairing any existing
  installation.
- It does not create Start Menu shortcuts, register itself for Windows "Apps & features"
  uninstall, or install/modify a Windows service.
- It still adds its install directory to your per-user `PATH` and still updates the shared
  per-user settings file in `%LOCALAPPDATA%\OVMS`, the same as a normal install.

Because of that last point, avoid running more than one `/MULTIINSTANCE=1` install or uninstall
at the exact same time on the same machine — run them one after another instead. To remove a
`/MULTIINSTANCE=1` installation, delete its `/DIR` folder directly; it has no entry in "Apps &
features" since it was never registered.

## Getting help

- Check `OVMSSetup.log` (next to the installer executable) for details on any setup failure.
- See [Troubleshooting](troubleshooting.md) and
  [Python Runtime Setup and Troubleshooting](python_runtime_setup_and_troubleshooting.md) for
  common runtime issues after installation.
- See [Starting the server](starting_server.md) and [Startup parameters](parameters.md) for how
  to configure and launch OVMS once it's installed.
