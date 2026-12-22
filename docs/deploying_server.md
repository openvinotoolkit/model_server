# Deploy Model Server {#ovms_docs_deploying_server}

```{toctree}
---
maxdepth: 1
hidden:
---
ovms_docs_deploying_server_docker
ovms_docs_deploying_server_baremetal
ovms_docs_windows_installer
ovms_docs_deploying_server_service
ovms_docs_deploying_server_kubernetes
ovms_docs_serving_model
ovms_docs_parameters
ovms_docs_target_devices
ovms_docs_security
```

There are multiple options for deploying OpenVINO Model Server

1. [With Docker](deploying_server_docker.md) - use pre-built container images available on Docker Hub and Red Hat Ecosystem Catalog or build your own image from source.
2. [On baremetal Linux or Windows](deploying_server_baremetal.md) - download packaged binary and run it directly on your system.
3. [With the Windows Installer](windows_installer.md) - use a graphical setup wizard to install OVMS on Windows, with optional Python support, accelerator components, and automatic service setup.
4. [In Kubernetes](deploying_server_kubernetes.md) - use helm chart, Kubernetes Operator or OpenShift Operator.

Starting and configuring Model Server

1. [Startup modes](./starting_server.md)
2. [Startup parameters](./parameters.md)
3. [Using AI Accelerators](./accelerators.md)
4. [Security Considerations](./security_considerations.md)
