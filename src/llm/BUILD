#
# Copyright (c) 2024 Intel Corporation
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

load("@mediapipe//mediapipe/framework/port:build_config.bzl", "mediapipe_cc_proto_library", "mediapipe_proto_library")
load("//:common_settings.bzl", "COMMON_LOCAL_DEFINES", "COMMON_STATIC_LIBS_LINKOPTS", "ovms_cc_library", "PYBIND_DEPS", "PYBIND_HEADERS_ONLY")

ovms_cc_library(
    name = "llmcalculator_registration",
    srcs = ["http_llm_calculator.cc",
            "llm_node_initializer.cpp"],
    deps = [
        "//third_party:openvino",
            "@mediapipe//mediapipe/framework:calculator_framework",
            "@mediapipe//mediapipe/framework:calculator_cc_proto",
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/mediapipe_internal:graph_side_packets",
        "//src/mediapipe_internal:ovms_calculator_base",
        "//src:libovms_graph_metadata",
        "//src/mediapipe_calculators/utils:timestamp_advance_guard",
        "//src/kfserving_api:kfserving_api_cpp",
        "//src:libovmsprofiler",
        ":genai_servables",
        "//src:httppayload",
        "//third_party:genai",
        "//src/mediapipe_internal:node_initializer",
        "//src/metrics:libovms_metric_provider",
        "//src/metrics:libovmsmetrics",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",],
    visibility = ["//visibility:public"],
    alwayslink = 1, # needed, so the calculator can be registered by MediaPipe
)

ovms_cc_library(
    name = "llm_calculators_plugin_api",
    hdrs = ["llm_calculators_plugin_api.hpp"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "llm_calculators_plugin_src",
    srcs = ["llm_calculators_plugin.cpp"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "llm_calculators_plugin_loader",
    hdrs = ["llm_calculators_plugin_loader.hpp"],
    srcs = ["llm_calculators_plugin_loader.cpp"],
    deps = [
        "//src:libovmslogging",
    ],
    visibility = ["//visibility:public"],
)

mediapipe_proto_library(
    name = "llmcalculator_proto", # llmcalculator_cc_proto - just mediapipe stuff with mediapipe_proto_library adding nonvisible target
    srcs = ["llm_calculator.proto"],
    visibility = ["//visibility:private"],
    deps = [
        "@mediapipe//mediapipe/framework:calculator_options_proto",
        "@mediapipe//mediapipe/framework:calculator_proto",
    ],
)

ovms_cc_library(
    name = "llmcalculator_proto_owner",
    srcs = ["llmcalculator_proto_owner.cpp"],
    deps = [":llmcalculator_cc_proto"],
    additional_copts = select({
        "//conditions:default": ["-fvisibility=default"],
        "//src:windows": ["/wd6001"],  # uninitialized memory false positive in absl/strings/str_cat.h
    }),
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "llmcalculator_proto_headers",
    hdrs = [":llmcalculator_cc_proto"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_api_handler",
    hdrs = ["apis/openai_api_handler.hpp"],
    srcs = ["apis/openai_api_handler.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "//src:libovmsprofiler",
        "//third_party:curl",
        "//src/image_utils:image_conversion",
        "//src/filesystem:libovmsfilesystem",
        "@stb//:image",
        ":openai_request",
        ":io_processing_text_generation_response",
        ":output_parsers",
        ":generation_config_builders",
        "//third_party:genai",],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_completions_api_handler",
    hdrs = ["apis/openai_completions.hpp", "apis/openai_json_response.hpp"],
    srcs = ["apis/openai_completions.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "//src:libovmsprofiler",
        "//third_party:curl",
        "//src/image_utils:image_conversion",
        "//src/filesystem:libovmsfilesystem",
        "@stb//:image",
        ":openai_api_handler",
        ":openai_request",
        ":output_parsers",
        ":io_processing_input_processor",
        ":video_utils",
        "//third_party:genai",],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_transcriptions_handler",
    hdrs = ["apis/openai_transcriptions.hpp"],
    srcs = ["apis/openai_transcriptions.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "@com_google_absl//absl/status",
            "//src:httppayload",
        "//src:libovms_config",
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
        "//src/utils:rapidjson_utils",
        ":openai_api_handler",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_responses_handler",
    hdrs = ["apis/openai_responses.hpp"],
    srcs = ["apis/openai_responses.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "//src:libovmsprofiler",
        "//third_party:curl",
        "//src/image_utils:image_conversion",
        "//src/filesystem:libovmsfilesystem",
        "@stb//:image",
        ":openai_api_handler",
        ":openai_request",
        ":output_parsers",
        "//third_party:genai",],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_input_request",
    hdrs = ["io_processing/input_request.hpp",
            "io_processing/input_processing_config.hpp",
            "io_processing/base_input_processor.hpp"],
    srcs = [],
    deps = [
        "@mediapipe//mediapipe/framework:calculator_cc_proto",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "image_utils",
    hdrs = ["io_processing/image_utils.hpp"],
    srcs = ["io_processing/image_utils.cpp"],
    deps = [
        "@mediapipe//mediapipe/framework/port:status",
        "//third_party:curl",
        "//src/image_utils:image_conversion",
        "//src/image_utils:image_decoder",
        "//src/image_utils:decoded_image_size",
        "//src:predict_request_validation_utils_impl",
        "//src/filesystem:libovmsfilesystem",
        "//third_party:genai",
        "//src:libovmslogging",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "video_utils",
    hdrs = ["io_processing/video_utils.hpp"],
    srcs = ["io_processing/video_utils.cpp"],
    deps = [
        "@mediapipe//mediapipe/framework:calculator_framework",  # required for absl status
        ":image_utils",
        "//src:predict_request_validation_utils_impl",
        "//third_party:genai",
        "@minimp4//:minimp4",
        "@openh264//:decoder",
        "//src:libovmslogging",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_input_processor_context",
    hdrs = ["io_processing/input_processor_context.hpp",
            "io_processing/chat_template/caps.hpp"],
    srcs = [],
    deps = [
        ":io_processing_input_request",
        ":runtime_chat_template_loader",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_input_processors",
    hdrs = ["io_processing/input_processors/image_decoding_processor.hpp",
            "io_processing/input_processors/audio_decoding_processor.hpp",
            "io_processing/input_processors/video_frames_processor.hpp",
            "io_processing/input_processors/chat_template_processor.hpp",
            "io_processing/input_processors/chat_template_adapter.hpp",
            "io_processing/chat_template/caps.hpp",
            "io_processing/input_processors/empty_content_array_normalization_processor.hpp",
            "io_processing/input_processors/empty_tool_calls_array_removing_processor.hpp",
            "io_processing/input_processors/raw_prompt_extractor.hpp",
            "io_processing/input_processors/speech_to_text_prompt_to_chat_history_processor.hpp",
            "io_processing/input_processors/text_content_normalization_processor.hpp",
            "io_processing/input_processors/tokenization_processor.hpp"],
    srcs = ["io_processing/input_processors/image_decoding_processor.cpp",
            "io_processing/input_processors/audio_decoding_processor.cpp",
            "io_processing/input_processors/video_frames_processor.cpp",
            "io_processing/input_processors/chat_template_processor.cpp",
            "io_processing/input_processors/chat_template_adapter.cpp",
            "io_processing/input_processors/empty_content_array_normalization_processor.cpp",
            "io_processing/input_processors/empty_tool_calls_array_removing_processor.cpp",
            "io_processing/input_processors/speech_to_text_prompt_to_chat_history_processor.cpp",
            "io_processing/input_processors/text_content_normalization_processor.cpp",
            "io_processing/input_processors/tokenization_processor.cpp"],
    deps = [
        "@mediapipe//mediapipe/framework:calculator_cc_proto",
        "//src:libovmsprofiler",
        ":image_utils",
        ":video_utils",
        ":io_processing_input_request",
        ":runtime_chat_template_loader",
        "//third_party:genai",
        "//src:libovmslogging",
        "//src/audio:audio_utils",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_input_processor",
    hdrs = ["io_processing/input_processor.hpp"],
    srcs = ["io_processing/input_processor.cpp"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@mediapipe//mediapipe/framework:calculator_cc_proto",
        ":io_processing_input_request",
        ":io_processing_input_processors",
        ":io_processing_input_processor_context",
        "//src:libovms_config",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_request",
    hdrs = ["apis/openai_request.hpp"],
    srcs = [],
    deps = ["//third_party:genai",
            "//src/port:rapidjson_document",
            ":apis_tool_schema_wrapper",
            ":io_processing_input_request",],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "apis_tool_schema_wrapper",
    hdrs = ["apis/tool_schema_wrapper.hpp"],
    deps = [
        "//src/port:rapidjson_document",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "chat_template_analyzer",
    hdrs = ["io_processing/chat_template/caps.hpp",
            "io_processing/chat_template/analyzer.hpp"],
    srcs = ["io_processing/chat_template/analyzer.cpp"],
    deps = [],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "chat_template_adjuster",
    hdrs = [
        "io_processing/chat_template/adjuster.hpp",
        "io_processing/chat_template/adjustments/base_chat_template_adjustment.hpp",
        "io_processing/chat_template/adjustments/remove_filters_adjustment.hpp",
        "io_processing/chat_template/adjustments/remove_function_params_adjustment.hpp",
    ],
    srcs = [
        "io_processing/chat_template/adjuster.cpp",
        "io_processing/chat_template/adjustments/remove_filters_adjustment.cpp",
        "io_processing/chat_template/adjustments/remove_function_params_adjustment.cpp",
        "io_processing/chat_template/adjustments/adjustment_utils.hpp",
    ],
    deps = ["//src:libovmsstring_utils"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "chat_template_probe",
    hdrs = ["io_processing/chat_template/probe.hpp",
            "io_processing/chat_template/caps.hpp"],
    srcs = ["io_processing/chat_template/probe.cpp"],
    deps = [
        "//third_party:genai",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
    ],
    visibility = ["//visibility:public"],
)


ovms_cc_library(
    name = "partial_json_builder",
    hdrs = ["io_processing/partial_json_builder.hpp"],
    srcs = ["io_processing/partial_json_builder.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
        "//src/port:rapidjson_document",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_utils",
    hdrs = ["io_processing/utils.hpp"],
    srcs = ["io_processing/utils.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:libovmsstring_utils",
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
        "//src/port:rapidjson_document",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_delta",
    hdrs = [
        "io_processing/delta.hpp",
    ],
    deps = [],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_text_generation_response",
    hdrs = ["io_processing/text_generation_response.hpp"],
    deps = [
        ":io_processing_delta",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "openai_delta_serializer",
    hdrs = [
        "apis/openai_idelta_serializer.hpp",
        "apis/openai_rapidjson_delta_serializer.hpp",
    ],
    srcs = ["apis/openai_rapidjson_delta_serializer.cpp"],
    deps = [
        ":io_processing_delta",
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_base_output_parser",
    hdrs = ["io_processing/base_output_parser.hpp",
            "io_processing/output_parsing_config.hpp"],
    srcs = ["io_processing/base_output_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        ":io_processing_delta",
        ":io_processing_utils",
        ":apis_tool_schema_wrapper",
        ":io_processing_model_generation_context",
        "//third_party:genai",
    ],
)
ovms_cc_library(
    name = "io_processing_parser_config_validation",
    hdrs = ["io_processing/parser_config_validation.hpp"],
    srcs = ["io_processing/parser_config_validation.cpp"],
    deps = [
        "//src:libovmsstring_utils",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_qwen3coder_tool_parser",
    hdrs = ["io_processing/qwen3coder/qwen3coder_tool_parser.hpp"],
    srcs = ["io_processing/qwen3coder/qwen3coder_tool_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:libovmslogging",
        "//src:libovmsstatus",
        "//src/utils:rapidjson_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":apis_tool_schema_wrapper",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_qwen4_parser",
    hdrs = [
        "io_processing/qwen4/qwen4_tool_parser.hpp",
        "io_processing/qwen4/qwen4_reasoning_parser.hpp",
    ],
    deps = [
        ":io_processing_qwen3coder_tool_parser",
        ":io_processing_qwen3_reasoning_parser",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_lfm2_tool_parser",
    hdrs = ["io_processing/lfm2/lfm2_tool_parser.hpp"],
    srcs = ["io_processing/lfm2/lfm2_tool_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_gemma4_tool_parser",
    hdrs = ["io_processing/gemma4/gemma4_tool_parser.hpp", "io_processing/gemma4/gemma4_reasoning_parser.hpp"],
    srcs = ["io_processing/gemma4/gemma4_tool_parser.cpp", "io_processing/gemma4/gemma4_reasoning_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":io_processing_qwen3_reasoning_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_minicpm5_tool_parser",
    hdrs = [
        "io_processing/minicpm5/minicpm5_tool_parser.hpp",
        "io_processing/minicpm5/minicpm5_reasoning_parser.hpp",
    ],
    srcs = [
        "io_processing/minicpm5/minicpm5_tool_parser.cpp",
    ],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:libovmslogging",
        "//src:libovmsstatus",
        "//src/utils:rapidjson_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":io_processing_qwen3_reasoning_parser",
        ":apis_tool_schema_wrapper",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_devstral_tool_parser",
    hdrs = [
        "io_processing/devstral/devstral_reasoning_parser.hpp",
        "io_processing/devstral/tool_parser.hpp",
    ],
    srcs = [
        "io_processing/devstral/tool_parser.cpp",
    ],
    deps = [                
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":io_processing_qwen3_reasoning_parser",
        ":apis_tool_schema_wrapper",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_qwen3_reasoning_parser",
    hdrs = ["io_processing/qwen3/reasoning_parser.hpp"],
    srcs = ["io_processing/qwen3/reasoning_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_default_content_parser",
    hdrs = ["io_processing/default_content_parser.hpp"],
    srcs = ["io_processing/default_content_parser.cpp"],
    deps = [
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
        "//src:libovmsstring_utils",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_qwen3asr_content_parser",
    hdrs = ["io_processing/qwen3asr/content_parser.hpp"],
    srcs = ["io_processing/qwen3asr/content_parser.cpp"],
    deps = [
        "//src:libovmsstring_utils",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_onyx_content_parser",
    hdrs = ["io_processing/onyx/onyx_content_parser.hpp"],
    srcs = ["io_processing/onyx/onyx_content_parser.cpp"],
    deps = [
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_onyx_tool_parser",
    hdrs = ["io_processing/onyx/onyx_tool_parser.hpp"],
    srcs = ["io_processing/onyx/onyx_tool_parser.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src/utils:rapidjson_utils",
        "//src:libovmslogging",
        "//src:libovmsstatus",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":apis_tool_schema_wrapper",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_onyx_reasoning_parser",
    hdrs = ["io_processing/onyx/onyx_reasoning_parser.hpp"],
    srcs = ["io_processing/onyx/onyx_reasoning_parser.cpp"],
    deps = [
        "//src:libovmslogging",
        ":io_processing_base_output_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_lfm25_reasoning_parser",
    hdrs = ["io_processing/lfm2/lfm25_reasoning_parser.hpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        ":io_processing_utils",
        ":io_processing_base_output_parser",
        ":io_processing_qwen3_reasoning_parser",
        "//third_party:genai",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_model_generation_context",
    hdrs = ["io_processing/model_generation_context.hpp",
            "io_processing/output_parsing_config.hpp"],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "io_processing_gptoss_generation_context",
    hdrs = ["io_processing/gptoss/generation_context.hpp"],
    srcs = ["io_processing/gptoss/generation_context.cpp"],
    deps = [":io_processing_model_generation_context"],
    visibility = ["//visibility:public"],
)

ovms_cc_library( # TODO split further so we don't have to recompile everything when changing one parser ...
    name = "output_parsers",
    hdrs = [
            "io_processing/hermes3/tool_parser.hpp",
            "io_processing/llama3/tool_parser.hpp",
            "io_processing/phi4/tool_parser.hpp",
            "io_processing/mistral/tool_parser.hpp",
            "io_processing/gptoss/reasoning_parser.hpp",
            "io_processing/gptoss/tool_parser.hpp",
            "io_processing/gptoss/content_parser.hpp",
            "io_processing/gptoss/generation_context.hpp",
            "io_processing/gptoss/harmony.hpp",
            "io_processing/output_parser.hpp",
    ],
    srcs = [
            "io_processing/hermes3/tool_parser.cpp",
            "io_processing/llama3/tool_parser.cpp",
            "io_processing/phi4/tool_parser.cpp",
            "io_processing/mistral/tool_parser.cpp",
            "io_processing/gptoss/reasoning_parser.cpp",
            "io_processing/gptoss/tool_parser.cpp",
            "io_processing/gptoss/content_parser.cpp",
            "io_processing/gptoss/harmony.cpp",
            "io_processing/output_parsing_config.cpp",
            "io_processing/output_parser.cpp",
    ],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_document",
        "//src:libovmslogging",
        "//src:libovmsstring_utils",
        "//third_party:genai",
        ":partial_json_builder",
        ":io_processing_base_output_parser",
        ":io_processing_gptoss_generation_context",
        ":io_processing_model_generation_context",
        ":io_processing_parser_config_validation",
        ":io_processing_qwen3coder_tool_parser",
        ":io_processing_qwen4_parser",
        ":io_processing_lfm2_tool_parser",
        ":io_processing_gemma4_tool_parser",
        ":io_processing_minicpm5_tool_parser",
        ":io_processing_devstral_tool_parser",
        ":io_processing_qwen3_reasoning_parser",
        ":io_processing_onyx_tool_parser",
        ":io_processing_onyx_reasoning_parser",
        ":io_processing_onyx_content_parser",
        ":io_processing_default_content_parser",
        ":io_processing_qwen3asr_content_parser",
        ":io_processing_lfm25_reasoning_parser",
        ":io_processing_utils",
        ":apis_tool_schema_wrapper",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "generation_config_builders",
    hdrs = ["io_processing/base_generation_config_builder.hpp",
            "io_processing/phi4/generation_config_builder.hpp",
            "io_processing/llama3/generation_config_builder.hpp",
            "io_processing/hermes3/generation_config_builder.hpp",
            "io_processing/devstral/generation_config_builder.hpp",
            "io_processing/qwen3coder/generation_config_builder.hpp",
            "io_processing/mistral/generation_config_builder.hpp",
            "io_processing/gptoss/generation_config_builder.hpp",
            "io_processing/gptoss/generation_context.hpp",
            "io_processing/generation_config_builder.hpp"],
    srcs = ["io_processing/base_generation_config_builder.cpp",
            "io_processing/phi4/generation_config_builder.cpp",
            "io_processing/llama3/generation_config_builder.cpp",
            "io_processing/hermes3/generation_config_builder.cpp",
            "io_processing/devstral/generation_config_builder.cpp",
            "io_processing/qwen3coder/generation_config_builder.cpp",
            "io_processing/mistral/generation_config_builder.cpp",
            "io_processing/gptoss/generation_config_builder.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src/port:rapidjson_stringbuffer",
        "//src/port:rapidjson_writer",
        ":openai_request",
        "//src:libovmslogging",
        "//third_party:genai",
        ":io_processing_gptoss_generation_context",
        ":io_processing_model_generation_context",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "text_streamer",
    hdrs = ["ovms_text_streamer.hpp"],
    srcs = ["ovms_text_streamer.cpp"],
    deps = [
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:libovmslogging",
        "//third_party:genai",
        ":output_parsers",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "genai_servables",
    hdrs = ["servable.hpp",
            "servable_initializer.hpp",
            "language_model/continuous_batching/servable.hpp",
            "language_model/continuous_batching/llm_executor.hpp",
            "language_model/continuous_batching/servable_initializer.hpp",
            "visual_language_model/continuous_batching/servable.hpp",
            "language_model/legacy/servable.hpp",
            "language_model/legacy/servable_initializer.hpp",
            "language_model/legacy/legacy_executor.hpp",
            "visual_language_model/legacy/servable.hpp",
            "visual_language_model/legacy/servable_initializer.hpp",
            "visual_language_model/legacy/legacy_executor.hpp",
            "omni_model/legacy/servable.hpp",
            "omni_model/legacy/servable_initializer.hpp",
                "omni_model/legacy/legacy_executor.hpp",
                "text_utils.hpp",
                ":llmcalculator_proto_headers"],
    srcs = ["servable.cpp",
            "servable_initializer.cpp",
            "language_model/continuous_batching/servable.cpp",
            "language_model/continuous_batching/servable_initializer.cpp",
            "visual_language_model/continuous_batching/servable.cpp",
            "language_model/legacy/servable.cpp",
            "language_model/legacy/servable_initializer.cpp",
            "language_model/legacy/legacy_executor.cpp",
            "visual_language_model/legacy/servable.cpp",
            "visual_language_model/legacy/servable_initializer.cpp",
            "visual_language_model/legacy/legacy_executor.cpp",
            "omni_model/legacy/servable.cpp",
            "omni_model/legacy/servable_initializer.cpp",
            "omni_model/legacy/legacy_executor.cpp"],
    deps = [
        "//src/metrics:libovmsmetrics",
        "//third_party:openvino",
        "@mediapipe//mediapipe/framework:calculator_cc_proto",
        "@mediapipe//mediapipe/framework/port:ret_check",
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:executor_base",
        "//src:libmodelconfigjsonparser",
        "//src:libovmslogging",
        "//src:libovmsstatus",
        "//src/mediapipe_internal:mediapipe_utils",
        "//src:libovmsprofiler",
        "//src:libovmsstring_utils",
        "//src/filesystem:libovmsfilesystem",
        "//src/tokenize:tokenize_parser",
        ":llmcalculator_proto_headers",
        ":text_streamer",
        ":openai_completions_api_handler",
        ":openai_responses_handler",
        ":openai_transcriptions_handler",
        ":generation_config_builders",
        ":chat_template_adjuster",
        ":chat_template_analyzer",
        ":chat_template_probe",
        ":io_processing_base_output_parser",
        ":io_processing_input_processor_context",
        "//src:httppayload",
        "//src:libhttpclientconnection",
        "//src:sse_utils",
        "//src:libovms_systeminfo",
        "//src:libovms_config",
        "//src:libovms_ov_utils",
        "//third_party:genai",
        ":runtime_chat_template_loader",
        ":llm_calculators_plugin_api",
    ],
    # RapidJSON's reader.h triggers C6313 under MSVC /analyze.
    additional_copts = select({
        "//src:windows": ["/wd6313"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "execution_context_utils",
    hdrs = ["execution_context_utils.hpp"],
    srcs = ["execution_context_utils.cpp"],
    deps = [
        ":servable_interface",
        "//src/mediapipe_internal:graph_side_packets",
        "//src:libovmslogging",
        "//src:libovmsstatus",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "execution_context_utils_no_python",
    hdrs = ["execution_context_utils.hpp"],
    srcs = ["execution_context_utils_no_python.cpp"],
    deps = [
        ":llm_calculators_plugin_loader",
        "//src/mediapipe_internal:graph_side_packets",
        "//src:libovmslogging",
        "//src:libovmsstatus",
    ],
    visibility = ["//visibility:public"],
)

# Windows DLLs cannot bind back to symbols exported by the host executable, so the
# dlopen-based plugin split only works on Linux. Windows calls the servable directly.
alias(
    name = "execution_context_utils_runtime",
    actual = select({
        "//src:windows": ":execution_context_utils",
        "//conditions:default": ":execution_context_utils_no_python",
    }),
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "servable_interface",
    hdrs = ["servable.hpp"],
    deps = [
        "//third_party:openvino",
        "@mediapipe//mediapipe/framework:calculator_cc_proto",
        "@com_github_tencent_rapidjson//:rapidjson",
        "//src:httppayload",
        "//src:sse_utils",
        ":openai_completions_api_handler",
        ":openai_responses_handler",
        ":generation_config_builders",
    ],
    visibility = ["//visibility:public"],
)

ovms_cc_library(
    name = "runtime_chat_template_loader",
    hdrs = ["runtime_chat_template_runtime_loader.hpp"],
    srcs = ["runtime_chat_template_runtime_loader.cpp"],
    deps = [
        "//src:libovmslogging",
    ],
    visibility = ["//visibility:public"],
)
