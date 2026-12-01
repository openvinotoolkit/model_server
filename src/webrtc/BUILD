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

load("//:common_settings.bzl", "ovms_cc_library")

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
    srcs = ["opus_audio_codec.cpp"],
    hdrs = ["opus_audio_codec.hpp"],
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

cc_test(
    name = "audio_utterance_buffer_test",
    srcs = ["audio_utterance_buffer_test.cpp"],
    linkstatic = 1,
    deps = [
        ":audio_utterance_buffer",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "opus_audio_codec_test",
    srcs = ["opus_audio_codec_test.cpp"],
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
    srcs = ["webrtc_peer_connection_test.cpp"],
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
