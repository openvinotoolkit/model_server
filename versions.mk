#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Shared dependency versions for OpenVINO, GenAI, and Tokenizers.
# Consumed by Makefile (Linux/macOS) via include and by
# windows_install_build_dependencies.bat via a for /f parser.
# Any variable can be overridden by the environment or command-line.

# Source repository git commits / branches (used for source builds)
OV_BRANCH ?= 13e939733fbfc624aae7cf8f7b07896c672f5b67
OV_TOKENIZERS_BRANCH ?= b5cc8611275f6ae38adf12fc8495a6097ff0735a
OV_GENAI_BRANCH ?= 35ef4b82d9e5f047023e16f9761e77ac13723e57

# Source repositories (GitHub owner/repository)
OV_REPO ?= openvinotoolkit/openvino
OV_GENAI_REPO ?= openvinotoolkit/openvino.genai
OV_TOKENIZERS_REPO ?= openvinotoolkit/openvino_tokenizers

# Binary package URLs for each supported platform.
DLDT_PACKAGE_URL_UBUNTU26 ?= https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261218/openvino_genai_ubuntu26_2027.0.0.0.dev20261218_x86_64.tar.gz
DLDT_PACKAGE_SHA256_UBUNTU26 ?= 9bb24852b6a4070cdd28895e9a8beacdc2134dd030c1728b321720127909a14e
DLDT_PACKAGE_URL_UBUNTU24 ?= https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261218/openvino_genai_ubuntu24_2027.0.0.0.dev20261218_x86_64.tar.gz
DLDT_PACKAGE_SHA256_UBUNTU24 ?= bf158fb3146fbd04ab3d75bda9e2f4ba94cefecea1df3c5e43eef364190b08b1
DLDT_PACKAGE_URL_UBUNTU22 ?= https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261218/openvino_genai_ubuntu22_2027.0.0.0.dev20261218_x86_64.tar.gz
DLDT_PACKAGE_SHA256_UBUNTU22 ?= 530b57861a5f37a16e1fea9d6097d41c66163830a13c125ba398ffb91f6271d1
DLDT_PACKAGE_URL_RHEL ?= https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261218/openvino_genai_rhel9_2027.0.0.0.dev20261218_x86_64.tar.gz
DLDT_PACKAGE_SHA256_RHEL ?= 1682d2f12c2bc47adfa4d857655475e6e2b9bf48b445ba0b9b3f4d22e70b02fb
GENAI_PACKAGE_URL_WINDOWS ?= https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/2027.0.0.0.dev20261218/openvino_genai_windows_2027.0.0.0.dev20261218_x86_64.zip
GENAI_PACKAGE_SHA256_WINDOWS ?= d2001bfe23269ce227dadb010d8af1e43d751538f93b6fecb038c1a88abaa05f
# Third-party dependency versions (used for binary builds)
OPENCV_VERSION ?= 4.14.0
CURL_VERSION ?= 8.22.0_2

# Ubuntu accelerator defaults and verified runtime packages.
GPU_DRIVER_VERSION_UBUNTU22 ?= 24.52.32224
GPU_DRIVER_VERSION_UBUNTU24 ?= 26.31.39395
GPU_DRIVER_VERSION_UBUNTU26 ?= 26.31.39395
GPU_DRIVER_VERSION_REDHAT ?= 26.40.40196.8
NPU_DRIVER_URL_UBUNTU22 ?= https://github.com/intel/linux-npu-driver/releases/download/v1.26.0/linux-npu-driver-v1.26.0.20251125-19665715237-ubuntu2204.tar.gz
NPU_DRIVER_SHA256_UBUNTU22 ?= cfdbcc9adc1ea20d498ebd9cbdb5c212f6fc940e1034ef7a72e239a8636f653a
NPU_DRIVER_URL_UBUNTU24 ?= https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz
NPU_DRIVER_SHA256_UBUNTU24 ?= 884a461b152281f259cd6759a8ae17a77968712b939543607360ec562d4741fc
NPU_DRIVER_URL_UBUNTU26 ?= https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2604.tar.gz
NPU_DRIVER_SHA256_UBUNTU26 ?= 8003e3edc70ba5e4015df3c526a263fc950ee451d05d10c32813debad8957e96
LEVEL_ZERO_LOADER_URL_UBUNTU22 ?= https://github.com/oneapi-src/level-zero/releases/download/v1.24.2/level-zero_1.24.2+u22.04_amd64.deb
LEVEL_ZERO_LOADER_SHA256_UBUNTU22 ?= 7c304e93835d96025c90f6a3d8f2ce5edf142c24da9f4871113a4f0225fef22e
LEVEL_ZERO_LOADER_URL_UBUNTU24 ?= https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20261110T100000Z/pool/main/l/level-zero-loader/libze1_1.34.0-1~24.04~ppa1_amd64.deb
LEVEL_ZERO_LOADER_SHA256_UBUNTU24 ?= 4ea0d892f5e2b82db3c15c9e9a97327b6323189972b75fe4fc8b029a3aa3d26d
LEVEL_ZERO_LOADER_URL_UBUNTU26 ?= https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20261110T100000Z/pool/main/l/level-zero-loader/libze1_1.34.0-1~26.04~ppa1_amd64.deb
LEVEL_ZERO_LOADER_SHA256_UBUNTU26 ?= d2e3a395ff0b40add337330dcd9e86857963bc173c84a532b5c1cda0dbe7a184
# CM compiler frontend (libclangFEWrapper) from the intel-igc-cm package. IGC loads it at runtime
# to JIT-compile CM kernels in the GPU plugin (e.g. VLSDPA for Qwen VL vision encoders, XAttention).
# Without it the GPU plugin silently falls back to slower OpenCL kernels.
# It is matched to IGC by plugin interface version (11 - libclangFEWrapper.so.11), not by driver release,
# so it rarely needs bumping together with GPU_DRIVER_VERSION_*. Ubuntu 26.04 reuses the 24.04 build.
CM_FE_URL_UBUNTU22 ?= https://repositories.intel.com/gpu/ubuntu/pool/unified/i/intel-cm-compiler/intel-igc-cm_1.0.225.54093-1136~22.04_amd64.deb
CM_FE_SHA256_UBUNTU22 ?= 0c89cd8e60bef1f8843f72a3f80cb90d500a2c3eb65c8b80e26710b63ad946c4
CM_FE_URL_UBUNTU24 ?= https://repositories.intel.com/gpu/ubuntu/pool/unified/i/intel-cm-compiler/intel-igc-cm_1.0.225.54093-1136~24.04_amd64.deb
CM_FE_SHA256_UBUNTU24 ?= 998744f6bee425dc31cf36c47738fecafc6a8f13816d0e950cf57f196367ad92
CM_FE_URL_UBUNTU26 ?= https://repositories.intel.com/gpu/ubuntu/pool/unified/i/intel-cm-compiler/intel-igc-cm_1.0.225.54093-1136~24.04_amd64.deb
CM_FE_SHA256_UBUNTU26 ?= 998744f6bee425dc31cf36c47738fecafc6a8f13816d0e950cf57f196367ad92
CM_FE_URL_REDHAT ?= https://repositories.intel.com/gpu/rhel/9.6/pool/i/intel-igc-cm-1.0.225.54093-1146.el9_6.x86_64.rpm
CM_FE_SHA256_REDHAT ?= f9eb2a58f5d865c03a94adab4c4285224f3693b72c733844aa1fc344991c56dc
# Windows Python runtime and build interpreters.
WINDOWS_PYTHON312_VERSION ?= 3.12.10
WINDOWS_PYTHON314_VERSION ?= 3.14.10
