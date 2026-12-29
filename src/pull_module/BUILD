#
# Copyright (c) 2025 Intel Corporation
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
#

load("//:common_settings.bzl",
     "ovms_cc_library")

ovms_cc_library(
    name = "cmd_exec",
    srcs = ["cmd_exec.cpp"],
    hdrs = ["cmd_exec.hpp"],
    deps =  ["@ovms//src/utils:env_guard"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "model_source",
    srcs = ["model_source.cpp"],
    hdrs = ["model_source.hpp"],
    deps = [],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "pull_lock",
    srcs = ["pull_lock.cpp"],
    hdrs = ["pull_lock.hpp"],
    deps = [
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "model_downloader",
    srcs = ["model_downloader.cpp"],
    hdrs = ["model_downloader.hpp"],
    deps =  [
        "@ovms//src:libovmsstatus",
        "@ovms//src:libovmslogging",
        "@ovms//src/filesystem:libovmsfilesystem",
        "@ovms//src/filesystem:libovmslocalfilesystem",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "curl_downloader",
    srcs = ["curl_downloader.cpp"],
    hdrs = ["curl_downloader.hpp"],
    deps =  [
        "//third_party:curl",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
        "@ovms//src:libovms_version",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "hf_env_vars",
    hdrs = ["hf_env_vars.hpp"],
    deps = [],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "file_digest",
    srcs = ["file_digest.cpp"],
    hdrs = ["file_digest.hpp"],
    deps = ["@ovms//src:libovmsstatus"],
    linkopts = select({
        "//src:windows": ["bcrypt.lib"],
        "//conditions:default": ["-lcrypto"],
    }),
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "pull_transaction",
    srcs = ["pull_transaction.cpp"],
    hdrs = ["pull_transaction.hpp"],
    deps = [
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "pull_manifest",
    srcs = ["pull_manifest.cpp"],
    hdrs = ["pull_manifest.hpp"],
    deps = [
        "@nlohmann_json//:json",
        "@ovms//src:libovmsstatus",
        ":file_digest",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "hf_snapshot_downloader",
    srcs = ["hf_snapshot_downloader.cpp"],
    hdrs = ["hf_snapshot_downloader.hpp"],
    deps = [
        ":curl_downloader",
        ":model_downloader",
        ":model_source",
        ":pull_lock",
        ":pull_manifest",
        ":file_digest",
        ":pull_transaction",
        "@nlohmann_json//:json",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
        "@ovms//src/filesystem:libovmsfilesystem",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "oci_downloader",
    srcs = ["oci_downloader.cpp"],
    hdrs = ["oci_downloader.hpp"],
    deps = [
        ":curl_downloader",
        ":model_downloader",
        ":model_source",
        ":pull_lock",
        ":file_digest",
        "@nlohmann_json//:json",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "gguf_downloader",
    srcs = ["gguf_downloader.cpp"],
    hdrs = ["gguf_downloader.hpp"],
    deps =  [
        ":curl_downloader",
        ":model_downloader",
        ":hf_env_vars",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
        "@ovms//src:libovmsstring_utils",
        "@ovms//src:libovms_server_settings",
        "@ovms//src/filesystem:libovmsfilesystem",
        "@ovms//src/filesystem:libovmslocalfilesystem",
        "@ovms//src:libovms_version",
    ],
    visibility = ["//visibility:public"],
)


ovms_cc_library(
    name = "optimum_export",
    srcs = ["optimum_export.cpp"],
    hdrs = ["optimum_export.hpp"],
    deps =  [
        ":cmd_exec",
        ":model_downloader",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovmsstatus",
        "@ovms//src:libovmsstring_utils",
        "@ovms//src:libovms_server_settings",
        "@ovms//src/filesystem:libovmsfilesystem",
        "@ovms//src/filesystem:libovmslocalfilesystem",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "hf_pull_model_module",
    srcs = ["hf_pull_model_module.cpp"],
    hdrs = ["hf_pull_model_module.hpp"],
    deps =  [
        ":hf_env_vars",
        ":curl_downloader",
        ":gguf_downloader",
        ":hf_snapshot_downloader",
        ":oci_downloader",
        ":optimum_export",
        "@ovms//src/graph_export:graph_export_paths",
        "@ovms//src:cpp_headers",
        "@ovms//src:module_names",
        "@ovms//src:libovmsstring_utils",
        "@ovms//src:libovmslogging",
        "@ovms//src:libovms_server_settings",
        "@ovms//src:mediapipe_runtime_api",
        "@ovms//src:libovms_module",
        "@ovms//src:libovms_version",
        "//third_party:curl",
        "@nlohmann_json//:json",
    ],
    visibility = ["//visibility:public"],
)
