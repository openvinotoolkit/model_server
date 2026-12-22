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
#

load("//:common_settings.bzl", "COMMON_LOCAL_DEFINES", "ovms_cc_library")

ovms_cc_library(
    name = "webrtc_runtime_api",
    hdrs = ["webrtc_runtime_api.h"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "webrtc_runtime_loader",
    srcs = ["webrtc_runtime_loader.cpp"],
    hdrs = ["webrtc_runtime_loader.hpp"],
    deps = [
        ":webrtc_runtime_api",
        "//src:libovmslogging",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "streaming_audio_model",
    hdrs = ["streaming_audio_model.hpp"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "audio_utterance_buffer",
    srcs = ["audio_utterance_buffer.cpp"],
    hdrs = ["audio_utterance_buffer.hpp"],
    deps = [":streaming_audio_model"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "opus_audio_codec",
    srcs = ["codecs/opus_audio_codec.cpp"],
    hdrs = ["codecs/opus_audio_codec.hpp"],
    deps = ["@libopus//:libopus"],
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "webrtc_peer_connection",
    srcs = ["webrtc_peer_connection.cpp"],
    hdrs = [
        "rtp_packetization_config_utils.hpp",
        "webrtc_peer_connection.hpp",
    ],
    deps = [
        ":opus_audio_codec",
        "//src:libovmslogging",
        "@libdatachannel//:libdatachannel",
    ],
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
)

cc_binary(
    name = "libovms_webrtc.so",
    srcs = ["webrtc_runtime.cpp"],
    additional_linker_inputs = ["webrtc_runtime.exports"],
    copts = ["-fvisibility=hidden"],
    local_defines = COMMON_LOCAL_DEFINES,
    deps = [
        ":opus_audio_codec",
        ":webrtc_peer_connection",
        ":webrtc_runtime_api",
        "//src:libovmslogging",
        "@com_github_gabime_spdlog//:spdlog",
        "@libdatachannel//:libdatachannel",
    ],
    linkopts = [
        "-Wl,-z,defs",
        "-Wl,--exclude-libs,ALL",
        "-Wl,--version-script=$(location :webrtc_runtime.exports)",
    ],
    linkshared = True,
    linkstatic = True,
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
)

cc_test(
    name = "audio_utterance_buffer_test",
    srcs = ["//src/test/webrtc:audio_utterance_buffer_test_src"],
    linkstatic = 1,
    deps = [
        ":audio_utterance_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "opus_audio_codec_test",
    srcs = ["//src/test/webrtc:opus_audio_codec_test_src"],
    linkstatic = 1,
    deps = [
        ":opus_audio_codec",
        "@com_google_googletest//:gtest_main",
        "@libopus//:libopus",
    ],
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

cc_test(
    name = "webrtc_peer_connection_test",
    srcs = ["//src/test/webrtc:webrtc_peer_connection_test_src"],
    linkstatic = 1,
    deps = [
        ":opus_audio_codec",
        ":webrtc_peer_connection",
        "@com_google_googletest//:gtest_main",
    ],
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

cc_binary(
    name = "libwebrtc_gtest_incompatible.so",
    srcs = ["//src/test/webrtc:webrtc_incompatible_runtime_test_src"],
    deps = [":webrtc_runtime_api"],
    linkshared = True,
    testonly = True,
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

cc_test(
    name = "webrtc_runtime_loader_test",
    srcs = ["//src/test/webrtc:webrtc_runtime_loader_test_src"],
    data = [
        ":libovms_webrtc.so",
        ":libwebrtc_gtest_incompatible.so",
    ],
    deps = [
        ":webrtc_runtime_loader",
        "//src:libovmslogging",
        "@com_github_gabime_spdlog//:spdlog",
        "@com_google_googletest//:gtest_main",
        "@libdatachannel//:libdatachannel",
    ],
    linkstatic = True,
    target_compatible_with = select({
        "//src:webrtc_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
