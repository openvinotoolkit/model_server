//***************************************************************************
// Copyright 2025 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//*****************************************************************************
#include "graph_export.hpp"
#include "graph_export_paths.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#pragma warning(push)
#pragma warning(disable : 6313)
#include <rapidjson/document.h>
#include "src/port/rapidjson_stringbuffer.hpp"
#include "src/port/rapidjson_writer.hpp"
#include <rapidjson/istreamwrapper.h>
#include <rapidjson/prettywriter.h>
#pragma warning(pop)

#include "../capi_frontend/server_settings.hpp"
#include "../config.hpp"
#include "src/filesystem/filesystem.hpp"
#include "src/filesystem/localfilesystem.hpp"
#include "../logging.hpp"
#include "src/status.hpp"
#include "../stringutils.hpp"
#include "../schema.hpp"
#include "../version.hpp"

#if (MEDIAPIPE_DISABLE == 0)
#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 4005 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/port/parse_text_proto.h"
#include "mediapipe/framework/calculator_graph.h"
#pragma GCC diagnostic pop
#pragma warning(pop)
#endif
namespace ovms {

static const std::string OVMS_VERSION_GRAPH_LINE = std::string("# File created with: ") + PROJECT_NAME + std::string(" ") + getProjectVersion() + std::string("\n");
static const std::string OVMS_GRAPH_QUEUE_MAX_SIZE_LINE_PREFIX = "# OVMS_GRAPH_QUEUE_MAX_SIZE: ";
static const std::string OVMS_GRAPH_QUEUE_SIZE_AUTO = "AUTO";

static std::string buildGraphHeader() {
    std::ostringstream oss;
    oss << OVMS_VERSION_GRAPH_LINE;
    oss << OVMS_GRAPH_QUEUE_MAX_SIZE_LINE_PREFIX << OVMS_GRAPH_QUEUE_SIZE_AUTO << "\n";
    return oss.str();
}

static std::string toGenericPath(const std::string& path) {
    return std::filesystem::path(path).generic_string();
}

static void setJsonStringFromPath(rapidjson::Value& jsonValue, const std::string& path, rapidjson::Document& document) {
    const std::string genericPath = toGenericPath(path);
    jsonValue.SetString(genericPath.c_str(), static_cast<rapidjson::SizeType>(genericPath.size()), document.GetAllocator());
}

static std::string constructModelsPath(const std::string& modelPath, const std::optional<std::string>& ggufFilenameOpt) {
    std::string modelsPath;
    if (ggufFilenameOpt.has_value()) {
        modelsPath = FileSystem::joinPath({modelPath, ggufFilenameOpt.value()});
    } else {
        modelsPath = modelPath;
    }
    modelsPath = toGenericPath(modelsPath);
    SPDLOG_TRACE("Models path: {}, modelPath:{}, ggufFilenameOpt:{}", modelsPath, modelPath, ggufFilenameOpt.value_or("std::nullopt"));
    return modelsPath;
}

std::string GraphExport::getDraftModelDirectoryName(std::string draftModel) {
    return ovms::getDraftModelDirectoryName(std::move(draftModel));
}

std::string GraphExport::getDraftModelDirectoryPath(const std::string& directoryPath, const std::string& draftModel) {
    return ovms::getDraftModelDirectoryPath(directoryPath, draftModel);
}
#define GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(EXPORT_SETTINGS)                 \
    auto pluginConfigOrStatus = GraphExport::createPluginString(EXPORT_SETTINGS); \
    if (std::holds_alternative<Status>(pluginConfigOrStatus)) {                   \
        auto status = std::get<Status>(pluginConfigOrStatus);                     \
        SPDLOG_ERROR("Failed to create plugin config: {}", status.string());      \
        return status;                                                            \
    }                                                                             \
    auto pluginConfigOpt = std::get<std::optional<std::string>>(pluginConfigOrStatus)

// Validates the generated MediaPipe graph text proto. Disk vs. in-memory placement
// is decided once, by createServableConfigDispatch, after content is built.
static Status validateGraphConfig(const std::string& pbtxtContent) {
#if (MEDIAPIPE_DISABLE == 0)
    ::mediapipe::CalculatorGraphConfig config;
    SPDLOG_TRACE("Created graph config file:\n{}", pbtxtContent);
    bool success = ::google::protobuf::TextFormat::ParseFromString(pbtxtContent, &config);
    if (!success) {
        SPDLOG_ERROR("Created graph config file couldn't be parsed - check used task parameters values.");
        return StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID;
    }
#endif
    return StatusCode::OK;
}

static Status createCacheStorePluginConfigJson(const TextGenGraphSettingsImpl& graphSettings, std::string& pluginConfigJson) {
    rapidjson::Document d;
    d.SetObject();
    if (graphSettings.kvCacheOffloadPluginConfig.has_value()) {
        if (d.Parse(graphSettings.kvCacheOffloadPluginConfig.value().c_str()).HasParseError() || !d.IsObject()) {
            return Status(StatusCode::PLUGIN_CONFIG_WRONG_FORMAT, "kv_cache_offload_plugin_config must be a JSON object");
        }
        for (const char* pathKey : {"library_path", "debug_log_path"}) {
            auto it = d.FindMember(pathKey);
            if (it != d.MemberEnd() && it->value.IsString()) {
                setJsonStringFromPath(it->value, it->value.GetString(), d);
            }
        }
    }
    auto addMember = [&d](const char* key, rapidjson::Value& value) -> Status {
        if (d.HasMember(key)) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS,
                std::string("Doubled ") + key + " in kv_cache_offload_plugin_config and its kv_cache_offload_plugin_ option.");
        }
        d.AddMember(rapidjson::StringRef(key), value, d.GetAllocator());
        return StatusCode::OK;
    };
    Status status = StatusCode::OK;
    if (graphSettings.kvCacheOffloadPluginPath.has_value()) {
        rapidjson::Value value;
        setJsonStringFromPath(value, graphSettings.kvCacheOffloadPluginPath.value(), d);
        status = addMember("library_path", value);
    }
    if (status.ok() && graphSettings.kvCacheOffloadPluginProvider.has_value()) {
        rapidjson::Value value(graphSettings.kvCacheOffloadPluginProvider.value().c_str(), d.GetAllocator());
        status = addMember("provider_name", value);
    }
    if (status.ok() && graphSettings.kvCacheOffloadPluginTimeoutMs.has_value()) {
        rapidjson::Value value(graphSettings.kvCacheOffloadPluginTimeoutMs.value());
        status = addMember("timeout_ms", value);
    }
    if (status.ok() && graphSettings.kvCacheOffloadPluginDebugLogPath.has_value()) {
        rapidjson::Value value;
        setJsonStringFromPath(value, graphSettings.kvCacheOffloadPluginDebugLogPath.value(), d);
        status = addMember("debug_log_path", value);
    }
    if (!status.ok()) {
        return status;
    }
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    d.Accept(writer);
    pluginConfigJson = buffer.GetString();
    return StatusCode::OK;
}

static Status createTextGenerationGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<TextGenGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for text generation.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& graphSettings = std::get<TextGenGraphSettingsImpl>(hfSettings.graphSettings);
    auto& ggufFilename = hfSettings.ggufFilename;
    auto& exportSettings = hfSettings.exportSettings;

    std::ostringstream oss;
    oss << buildGraphHeader();
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);
    // clang-format off
    oss << R"(
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node: {
    name: "LLMExecutor"
    calculator: "HttpLLMCalculator"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    input_side_packet: "LLM_NODE_RESOURCES:llm"
    input_side_packet: "LLM_NODE_EXECUTION_CONTEXTS:llm_ctx"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.LLMCalculatorOptions]: {
            max_num_seqs:)"
        << graphSettings.maxNumSeqs << R"(,)";
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(
            device: ")" << exportSettings.targetDevice << R"(",)";
    }
    oss << R"(
            models_path: ")"
        << modelsPath << R"(",
            )";
    if (pluginConfigOpt.has_value()) {
        oss << R"(plugin_config: ')"
        << pluginConfigOpt.value() << R"(',
            )";
    }
    oss << R"(enable_prefix_caching: )"
        << graphSettings.enablePrefixCaching << R"(,
            cache_size: )"
        << graphSettings.cacheSize << R"(,)";
    if (graphSettings.pipelineType.has_value()) {
        oss << R"(
            pipeline_type: )" << graphSettings.pipelineType.value() << R"(,)";
    }
    if (graphSettings.offloadMoeRatio.has_value()) {
        oss << R"(
            offload_moe_ratio: )" << std::quoted(graphSettings.offloadMoeRatio.value()) << R"(,)";
    }
    if (graphSettings.maxNumBatchedTokens.has_value()) {
        oss << R"(
            max_num_batched_tokens: )" << graphSettings.maxNumBatchedTokens.value() << R"(,)";
    }
    if (graphSettings.reasoningParser.has_value()) {
        oss << R"(
            reasoning_parser: ")" << graphSettings.reasoningParser.value() << R"(",)";
    }
    if (graphSettings.toolParser.has_value()) {
        oss << R"(
            tool_parser: ")" << graphSettings.toolParser.value() << R"(",)";
    }
    if (graphSettings.chatTemplateEngine.has_value()) {
        oss << R"(
            chat_template_engine: )" << graphSettings.chatTemplateEngine.value() << R"(,)";
    }
    if (graphSettings.enableToolGuidedGeneration == "true") {
        oss << R"(
            enable_tool_guided_generation: true,)";
    }
    if (graphSettings.cacheIntervalMultiplier.has_value()) {
        oss << R"(
            cache_interval_multiplier: )" << graphSettings.cacheIntervalMultiplier.value() << R"(,)";
    }
    if (graphSettings.prioritySchedulingPreemptionMode.has_value() ||
        graphSettings.prioritySchedulingPreemptionThreshold.has_value() ||
        graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep.has_value()) {
        oss << R"(
            priority_scheduling_config: {)";
        if (graphSettings.prioritySchedulingPreemptionMode.has_value()) {
            oss << R"(
                preemption_mode: )" << graphSettings.prioritySchedulingPreemptionMode.value() << R"(,)";
        }
        if (graphSettings.prioritySchedulingPreemptionThreshold.has_value()) {
            oss << R"(
                preemption_threshold: )" << graphSettings.prioritySchedulingPreemptionThreshold.value() << R"(,)";
        }
        if (graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep.has_value()) {
            oss << R"(
                max_lower_priority_tokens_per_step: )" << graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep.value() << R"(,)";
        }
        oss << R"(
            })";
    }
    if (graphSettings.shareInFlightPrefix == "true") {
        oss << R"(
            share_in_flight_prefix: true,)";
    }
    if (graphSettings.linearAttentionCheckpointMode.has_value()) {
        oss << R"(
            linear_attention_checkpoint_mode: )" << graphSettings.linearAttentionCheckpointMode.value() << R"(,)";
    }
    if (graphSettings.inputVideoFps.has_value() || graphSettings.inputVideoMaxFrames.has_value()) {
        oss << R"(
            input_vision: {)";
        if (graphSettings.inputVideoFps.has_value()) {
            oss << R"(
                video_fps: )" << graphSettings.inputVideoFps.value() << R"(,)";
        }
        if (graphSettings.inputVideoMaxFrames.has_value()) {
            oss << R"(
                video_max_frames: )" << graphSettings.inputVideoMaxFrames.value() << R"(,)";
        }
        oss << R"(
            },)";
    }
    if (graphSettings.dynamicSplitFuse != "true") {
        oss << R"(
            dynamic_split_fuse: false,)";
    }
    if (graphSettings.hasKvCacheOffload()) {
        oss << R"(
            cache_offload_config: {)";
        if (graphSettings.kvCacheOffloadSsdCapacityGb.has_value()) {
            oss << R"(
                ssd_cache_capacity_gb: )" << graphSettings.kvCacheOffloadSsdCapacityGb.value() << R"(,)";
        }
        if (graphSettings.kvCacheOffloadDramCapacityGb.has_value()) {
            oss << R"(
                dram_cache_capacity_gb: )" << graphSettings.kvCacheOffloadDramCapacityGb.value() << R"(,)";
        }
        if (graphSettings.kvCacheOffloadDir.has_value()) {
            oss << R"(
                kv_cache_dir: )" << std::quoted(toGenericPath(graphSettings.kvCacheOffloadDir.value())) << R"(,)";
        }
        if (graphSettings.kvCacheOffloadReuseSsdCache.has_value()) {
            oss << R"(
                reuse_ssd_cache: )" << graphSettings.kvCacheOffloadReuseSsdCache.value() << R"(,)";
        }
        if (graphSettings.kvCacheOffloadWritePolicy.has_value()) {
            oss << R"(
                write_policy: )" << graphSettings.kvCacheOffloadWritePolicy.value() << R"(,)";
        }
        if (graphSettings.hasKvCacheOffloadPlugin()) {
            std::string pluginConfigJson;
            auto status = createCacheStorePluginConfigJson(graphSettings, pluginConfigJson);
            if (!status.ok()) {
                SPDLOG_ERROR("Failed to create KV cache store plugin config: {}", status.string());
                return status;
            }
            oss << R"(
                # EXPERIMENTAL: may move to a server-wide setting
                plugin_config: )" << std::quoted(pluginConfigJson) << R"(,)";
        }
        oss << R"(
            },)";
    }
    if (graphSettings.draftModelDirName.has_value() || graphSettings.draftModelPath.has_value()) {
        oss << R"(
            # Speculative decoding configuration)";
        if (graphSettings.draftModelPath.has_value()) {
            oss << R"(
            draft_models_path: )" << std::quoted(toGenericPath(graphSettings.draftModelPath.value())) << R"(,)";
        } else {
            oss << R"(
            draft_models_path: ")" << GraphExport::getDraftModelDirectoryName(graphSettings.draftModelDirName.value()) << R"(",)";
        }
        if (graphSettings.draftDevice.has_value()) {
            oss << R"(
            draft_device: ")" << graphSettings.draftDevice.value() << R"(",)";
        }
        if (graphSettings.draftEagle3Mode) {
            // draft_eagle3_mode kept for backward compat with existing pbtxt consumers; auto-detected at runtime
            oss << R"(
            draft_eagle3_mode: true,)";
        }
    }
    oss << R"(
        }
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
        [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
            sync_set {
            tag_index: "LOOPBACK:0"
            }
        }
        }
    }
    })";
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

static Status createRerankGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<RerankGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for reranking.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& graphSettings = std::get<RerankGraphSettingsImpl>(hfSettings.graphSettings);
    auto& ggufFilename = hfSettings.ggufFilename;
    auto& exportSettings = hfSettings.exportSettings;

    std::ostringstream oss;
    oss << buildGraphHeader();
    // Windows path creation - graph parser needs forward slashes in paths
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);
    // clang-format off
    oss << R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "RerankExecutor"
    calculator: "RerankCalculatorOV"
    input_side_packet: "RERANK_NODE_RESOURCES:rerank_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.RerankCalculatorOVOptions]: {
            models_path: ")"
            << modelsPath << R"(",
            max_allowed_chunks: )"
            << graphSettings.maxAllowedChunks << R"(,)";
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(
            target_device: ")" << exportSettings.targetDevice << R"(",)";
    }
    oss << R"(
            )";
    if (pluginConfigOpt.has_value()) {
        oss << R"(plugin_config: ')" << pluginConfigOpt.value()  << R"(',)";
    }
    oss << R"(
        }
    }
})";
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

static Status createEmbeddingsGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for embeddings.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& graphSettings = std::get<EmbeddingsGraphSettingsImpl>(hfSettings.graphSettings);
    auto& ggufFilename = hfSettings.ggufFilename;
    auto& exportSettings = hfSettings.exportSettings;

    std::ostringstream oss;
    oss << buildGraphHeader();
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);
    // clang-format off
    oss << R"(
input_stream: "REQUEST_PAYLOAD:input"
output_stream: "RESPONSE_PAYLOAD:output"
node {
    name: "EmbeddingsExecutor"
    calculator: "EmbeddingsCalculatorOV"
    input_side_packet: "EMBEDDINGS_NODE_RESOURCES:embeddings_servable"
    input_stream: "REQUEST_PAYLOAD:input"
    output_stream: "RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.EmbeddingsCalculatorOVOptions]: {
            models_path: ")"
            << modelsPath << R"(",
            normalize_embeddings: )"
            << graphSettings.normalize << R"(,
            truncate: )"
            << graphSettings.truncate << R"(,)";
    if (graphSettings.pooling.has_value()) {
        oss << R"(
            pooling: )" << graphSettings.pooling.value() << R"(,)";
    }
    if (graphSettings.maxLength.has_value()) {
        oss << R"(
            max_length: )" << graphSettings.maxLength.value() << R"(,)";
    }
    if (graphSettings.maxBatchSize.has_value()) {
        oss << R"(
            max_batch_size: )" << graphSettings.maxBatchSize.value() << R"(,)";
    }
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(
            target_device: ")" << exportSettings.targetDevice << R"(",)";
    }
    oss << R"(
            )";
    if (pluginConfigOpt.has_value()) {
        oss << R"(plugin_config: ')" << pluginConfigOpt.value() << R"(',
        )";
    }
    oss << R"(}
    }
})";
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

static Status createTextToSpeechGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<TextToSpeechGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for speech generation.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& ggufFilename = hfSettings.ggufFilename;
    auto& exportSettings = hfSettings.exportSettings;

    std::ostringstream oss;
    oss << buildGraphHeader();
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);

    // clang-format off
    oss << R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "T2sExecutor"
    calculator: "T2sCalculator"
    input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    node_options: {
        [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
            models_path: ")"
            << modelsPath << R"("
            )";
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(target_device: ")" << exportSettings.targetDevice << R"("
            )";
    }
    if (pluginConfigOpt.has_value()) {
        oss << R"(plugin_config: ')" << pluginConfigOpt.value() << R"('
            )";
    }
    oss << R"(}
    }
})";

    // clang-format on
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

static Status createSpeechToTextGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<SpeechToTextGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for speech to text.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& ggufFilename = hfSettings.ggufFilename;
    auto& exportSettings = hfSettings.exportSettings;

    std::ostringstream oss;
    oss << buildGraphHeader();
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);
    // clang-format off
    oss << R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"
node {
    name: "S2tExecutor"
    calculator: "S2tCalculator"
    input_side_packet: "STT_NODE_RESOURCES:s2t_servable"
    input_stream: "LOOPBACK:loopback"
    input_stream: "HTTP_REQUEST_PAYLOAD:input"
    output_stream: "LOOPBACK:loopback"
    output_stream: "HTTP_RESPONSE_PAYLOAD:output"
    input_stream_info: {
        tag_index: 'LOOPBACK:0',
        back_edge: true
    }
    node_options: {
        [type.googleapis.com / mediapipe.S2tCalculatorOptions]: {
            models_path: ")"
            << modelsPath << R"("
            )";
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(target_device: ")" << exportSettings.targetDevice << R"("
            )";
    }
    if (pluginConfigOpt.has_value()) {
        oss << R"(plugin_config: ')" << pluginConfigOpt.value() << R"('
        )";
    }
    oss << R"(}
    }
    input_stream_handler {
        input_stream_handler: "SyncSetInputStreamHandler",
        options {
            [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
                sync_set {
                    tag_index: "LOOPBACK:0"
                }
            }
        }
    }
})";
    // clang-format on
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

static Status createImageGenerationGraphTemplate(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    if (!std::holds_alternative<ImageGenerationGraphSettingsImpl>(hfSettings.graphSettings)) {
        SPDLOG_ERROR("Graph options not initialized for image generation.");
        return StatusCode::INTERNAL_ERROR;
    }
    auto& graphSettings = std::get<ImageGenerationGraphSettingsImpl>(hfSettings.graphSettings);
    auto& exportSettings = hfSettings.exportSettings;
    auto& ggufFilename = hfSettings.ggufFilename;
    std::string modelsPath = constructModelsPath(exportSettings.modelPath, ggufFilename);
    SPDLOG_TRACE("modelsPath: {}, directoryPath: {}, ggufFilename: {}", modelsPath, directoryPath, ggufFilename.value_or("std::nullopt"));
    GET_PLUGIN_CONFIG_OPT_OR_FAIL_AND_RETURN(exportSettings);

    std::ostringstream oss;
    oss << buildGraphHeader();
    // clang-format off
    oss << R"(
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node: {
  name: "ImageGenExecutor"
  calculator: "ImageGenCalculator"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  node_options: {
      [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
          models_path: ")" << modelsPath << R"(")";
    if (!exportSettings.targetDevice.empty()) {
        oss << R"(
          device: ")" << exportSettings.targetDevice << R"(")";
    }
    if (pluginConfigOpt.has_value()) {
        oss << R"(
          plugin_config: ')" << pluginConfigOpt.value() << R"(')";
    }

    if (graphSettings.resolution.size()) {
        oss << R"(
          resolution: ")" << graphSettings.resolution << R"(")";
    }

    if (graphSettings.numImagesPerPrompt.has_value()) {
        oss << R"(
          num_images_per_prompt: )" << graphSettings.numImagesPerPrompt.value();
    }

    if (graphSettings.guidanceScale.has_value()) {
        oss << R"(
          guidance_scale: )" << graphSettings.guidanceScale.value();
    }

    if (graphSettings.maxResolution.size()) {
        oss << R"(
          max_resolution: ")" << graphSettings.maxResolution << R"(")";
    }

    if (graphSettings.defaultResolution.size()) {
        oss << R"(
          default_resolution: ")" << graphSettings.defaultResolution << R"(")";
    }

    if (graphSettings.maxNumberImagesPerPrompt.has_value()) {
        oss << R"(
          max_num_images_per_prompt: )" << graphSettings.maxNumberImagesPerPrompt.value();
    }

    if (graphSettings.defaultNumInferenceSteps.has_value()) {
        oss << R"(
          default_num_inference_steps: )" << graphSettings.defaultNumInferenceSteps.value();
    }

    if (graphSettings.maxNumInferenceSteps.has_value()) {
        oss << R"(
          max_num_inference_steps: )" << graphSettings.maxNumInferenceSteps.value();
    }

    bool targetIsNPU = exportSettings.targetDevice.find("NPU") != std::string::npos;

    for (const auto& adapter : graphSettings.loraAdapters) {
        std::string loraPath;
        if (adapter.sourceType == LoraSourceType::LOCAL_FILE) {
            loraPath = adapter.sourceLora;
        } else if (!adapter.effectiveSafetensorsFile().has_value()) {
            SPDLOG_ERROR("LoRA adapter '{}': safetensors filename not resolved. "
                "For HF repos, use @filename syntax (e.g. org/repo@weights.safetensors) or run with --pull to auto-resolve.",
                adapter.alias);
            return StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID;
        } else if (adapter.sourceType == LoraSourceType::HF_REPO) {
            loraPath = "loras/" + adapter.sourceLora + "/" + adapter.effectiveSafetensorsFile().value();
        } else {  // cURL direct link
            loraPath = "loras/" + adapter.alias + "/" + adapter.effectiveSafetensorsFile().value();
        }
        oss << R"(
          lora_adapters { alias: ")" << adapter.alias << R"(" path: ")" << loraPath << R"(")";
        if (adapter.alpha.has_value()) {
            oss << R"( alpha: )" << adapter.alpha.value();
        }
        oss << (targetIsNPU ? R"( mode: STATIC)" : R"( mode: DYNAMIC)");
        oss << R"( })";
    }

    for (const auto& composite : graphSettings.compositeLoraAdapters) {
        oss << R"(
          composite_lora_adapters {
            alias: ")" << composite.alias << R"("
)";
        for (const auto& component : composite.components) {
            oss << R"(            components { adapter_alias: ")" << component.adapterAlias << R"(")";
            if (component.alpha != 1.0f) {
                oss << R"( alpha: )" << component.alpha;
            }
            oss << R"( }
)";
        }
        oss << R"(          })";
    }

    oss << R"(
      }
  }
}
)";
    // clang-format on
    outPbtxt = oss.str();
    return validateGraphConfig(outPbtxt);
}

GraphExport::GraphExport() {
}

Status GraphExport::createServableConfig(const std::string& directoryPath, const HFSettingsImpl& hfSettings) {
    return createServableConfigDispatch(directoryPath, hfSettings, nullptr);
}

Status GraphExport::createServableConfigInMemory(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string& outPbtxt) {
    return createServableConfigDispatch(directoryPath, hfSettings, &outPbtxt);
}

Status GraphExport::createServableConfigDispatch(const std::string& directoryPath, const HFSettingsImpl& hfSettings, std::string* outPbtxt) {
    if (directoryPath.empty()) {
        SPDLOG_ERROR("Directory path empty: {}", directoryPath);
        return StatusCode::PATH_INVALID;
    }

    bool exists = false;
    auto status = LocalFileSystem::exists(directoryPath, &exists);
    if (!status.ok())
        return status;
    if (!hfSettings.ggufFilename.has_value()) {
        bool is_dir = false;
        status = LocalFileSystem::isDir(directoryPath, &is_dir);
        if (!status.ok()) {
            SPDLOG_ERROR("Failed to check if graph path is directory: {}: {}", directoryPath, status.string());
            return status;
        }
        if (!is_dir) {
            SPDLOG_ERROR("Graph path is not a directory: {}", directoryPath);
            return StatusCode::PATH_INVALID;
        }
    }
    // Build the pbtxt content in memory first; disk-vs-memory placement is decided once, below.
    std::string pbtxtContent;
    if (hfSettings.task == TEXT_GENERATION_GRAPH) {
        status = createTextGenerationGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else if (hfSettings.task == EMBEDDINGS_GRAPH) {
        status = createEmbeddingsGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else if (hfSettings.task == RERANK_GRAPH) {
        status = createRerankGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else if (hfSettings.task == IMAGE_GENERATION_GRAPH) {
        status = createImageGenerationGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else if (hfSettings.task == TEXT_TO_SPEECH_GRAPH) {
        status = createTextToSpeechGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else if (hfSettings.task == SPEECH_TO_TEXT_GRAPH) {
        status = createSpeechToTextGraphTemplate(directoryPath, hfSettings, pbtxtContent);
    } else {
        SPDLOG_ERROR("Graph options not initialized.");
        return StatusCode::INTERNAL_ERROR;
    }
    if (!status.ok()) {
        return status;
    }
    if (outPbtxt != nullptr) {
        *outPbtxt = std::move(pbtxtContent);
        return StatusCode::OK;
    }
    std::string fullPath = FileSystem::joinPath({directoryPath, "graph.pbtxt"});
    return FileSystem::createFileOverwrite(fullPath, pbtxtContent);
}

std::variant<std::optional<std::string>, Status> GraphExport::createPluginString(const ExportSettings& exportSettings) {
    bool configNotEmpty = false;
    auto& stringPluginConfig = exportSettings.pluginConfig.manualString;
    auto& pluginConfig = exportSettings.pluginConfig;
    SPDLOG_TRACE("Creating plugin config string from export settings. Manual string: {}, pluginConfig.numStreams: {}, pluginConfig.kvCachePrecision: {}, pluginConfig.maxPromptLength: {}, pluginConfig.modelDistributionPolicy: {}, pluginConfig.cacheDir: {}", pluginConfig.manualString.value_or("std::nullopt"), pluginConfig.numStreams.value_or(0), pluginConfig.kvCachePrecision.value_or("std::nullopt"), pluginConfig.maxPromptLength.value_or(0), pluginConfig.modelDistributionPolicy.value_or("std::nullopt"), exportSettings.pluginConfig.cacheDir.value_or("std::nullopt"));
    rapidjson::Document d;
    d.SetObject();
    if (stringPluginConfig.has_value() && !stringPluginConfig.value().empty()) {
        configNotEmpty = true;
        if (d.Parse(stringPluginConfig.value().c_str()).HasParseError()) {
            return StatusCode::PLUGIN_CONFIG_WRONG_FORMAT;
        }
        // plugin_config is injected into pbtxt and later parsed as JSON again.
        // Normalize path separators to avoid backslash escape ambiguity in JSON-in-pbtxt.
        auto cacheDirIt = d.FindMember("CACHE_DIR");
        if (cacheDirIt != d.MemberEnd() && cacheDirIt->value.IsString()) {
            setJsonStringFromPath(cacheDirIt->value, cacheDirIt->value.GetString(), d);
        }
    }
    if (pluginConfig.kvCachePrecision.has_value()) {
        rapidjson::Value name;
        name.SetString(pluginConfig.kvCachePrecision.value().c_str(), d.GetAllocator());
        auto itr = d.FindMember("KV_CACHE_PRECISION");
        if (itr != d.MemberEnd()) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled KV_CACHE_PRECISION parameter in plugin config.");
        }
        d.AddMember("KV_CACHE_PRECISION", name, d.GetAllocator());
        configNotEmpty = true;
    }
    if (pluginConfig.maxPromptLength.has_value()) {
        rapidjson::Value value;
        value.SetUint(pluginConfig.maxPromptLength.value());
        auto itr = d.FindMember("MAX_PROMPT_LEN");
        if (itr != d.MemberEnd()) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled MAX_PROMPT_LEN parameter in plugin config.");
        }
        d.AddMember("MAX_PROMPT_LEN", value, d.GetAllocator());
        configNotEmpty = true;
    }
    if (pluginConfig.modelDistributionPolicy.has_value()) {
        rapidjson::Value value;
        value.SetString(pluginConfig.modelDistributionPolicy.value().c_str(), d.GetAllocator());
        auto itr = d.FindMember("MODEL_DISTRIBUTION_POLICY");
        if (itr != d.MemberEnd()) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled MODEL_DISTRIBUTION_POLICY parameter in plugin config.");
        }
        d.AddMember("MODEL_DISTRIBUTION_POLICY", value, d.GetAllocator());
        configNotEmpty = true;
    }
    if (pluginConfig.numStreams.has_value()) {
        rapidjson::Value value;
        // convert pluginConfig.numStreams.value() to string
        std::string numStreamsStr = std::to_string(pluginConfig.numStreams.value());
        value.SetString(numStreamsStr.c_str(), d.GetAllocator());
        auto itr = d.FindMember("NUM_STREAMS");
        if (itr != d.MemberEnd()) {
            if (pluginConfig.numStreams.value() == 1) {
                // ignoring double setting NUM_STREAMS is required for embeddings & rerank
                // since 1 is default value coming from CLI
                SPDLOG_DEBUG("Doubled NUM_STREAMS parameter in plugin config. Will ignore `--num_streams` CLI parameter.");
            } else {
                return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled NUM_STREAMS parameter in plugin config.");
            }
        } else {
            d.AddMember("NUM_STREAMS", value, d.GetAllocator());
            configNotEmpty = true;
        }
    }
    if (exportSettings.pluginConfig.cacheDir.has_value()) {
        rapidjson::Value value;
        setJsonStringFromPath(value, exportSettings.pluginConfig.cacheDir.value(), d);
        auto itr = d.FindMember("CACHE_DIR");
        if (itr != d.MemberEnd()) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled CACHE_DIR parameter in plugin config.");
        }
        d.AddMember("CACHE_DIR", value, d.GetAllocator());
        configNotEmpty = true;
    }
    if (pluginConfig.useNpuPrefixCaching.has_value()) {
        rapidjson::Value value;
        value.SetBool(pluginConfig.useNpuPrefixCaching.value());
        auto itr = d.FindMember("NPUW_LLM_ENABLE_PREFIX_CACHING");
        bool foundInTopLevel = (itr != d.MemberEnd());

        bool foundInDeviceProperties = false;
        if (!foundInTopLevel) {
            auto devicePropsItr = d.FindMember("DEVICE_PROPERTIES");
            if (devicePropsItr != d.MemberEnd() && devicePropsItr->value.IsObject()) {
                auto npuItr = devicePropsItr->value.FindMember("NPU");
                if (npuItr != devicePropsItr->value.MemberEnd() && npuItr->value.IsObject()) {
                    auto npuPrefixCachingItr = npuItr->value.FindMember("NPUW_LLM_ENABLE_PREFIX_CACHING");
                    foundInDeviceProperties = (npuPrefixCachingItr != npuItr->value.MemberEnd());
                }
            }
        }

        if (foundInTopLevel || foundInDeviceProperties) {
            return Status(StatusCode::PLUGIN_CONFIG_CONFLICTING_PARAMETERS, "Doubled NPUW_LLM_ENABLE_PREFIX_CACHING parameter in plugin config.");
        }

        // Add to nested structure DEVICE_PROPERTIES.NPU
        auto devicePropsItr = d.FindMember("DEVICE_PROPERTIES");
        if (devicePropsItr == d.MemberEnd()) {
            rapidjson::Value deviceProps(rapidjson::kObjectType);
            d.AddMember("DEVICE_PROPERTIES", deviceProps, d.GetAllocator());
            devicePropsItr = d.FindMember("DEVICE_PROPERTIES");
        }

        auto npuItr = devicePropsItr->value.FindMember("NPU");
        if (npuItr == devicePropsItr->value.MemberEnd()) {
            rapidjson::Value npuObj(rapidjson::kObjectType);
            devicePropsItr->value.AddMember("NPU", npuObj, d.GetAllocator());
            npuItr = devicePropsItr->value.FindMember("NPU");
        }

        npuItr->value.AddMember("NPUW_LLM_ENABLE_PREFIX_CACHING", value, d.GetAllocator());
        configNotEmpty = true;
    }

    if (configNotEmpty) {
        // Serialize the document to a JSON string
        rapidjson::StringBuffer buffer;
        rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
        d.Accept(writer);

        // Output the JSON string
        return buffer.GetString();
    } else {
        return std::nullopt;
    }
}
}  // namespace ovms
