//*****************************************************************************
// Copyright 2026 Intel Corporation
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
#include <memory>
#include <string>
#include <utility>
#include <filesystem>
#include <optional>

#include "src/filesystem/filesystem.hpp"
#include "src/mediapipe_internal/graph_side_packets.hpp"
#include "src/mediapipe_internal/node_initializer.hpp"
#include "src/stringutils.hpp"
#include "embeddings_node_initializer_utils.hpp"
#include "embeddings_servable.hpp"
#include "mediapipe/framework/calculator.pb.h"
#include "src/embeddings/embeddings_calculator_ov.pb.h"

#include "src/logging.hpp"

namespace ovms {
namespace {

std::filesystem::path resolveModelsPath(const std::string& modelsPath, const std::string& basePath) {
    return FileSystem::resolvePathWithBase(modelsPath, basePath);
}

}  // namespace

class EmbeddingsNodeInitializer : public NodeInitializer {
    static constexpr const char* CALCULATOR_NAME = "EmbeddingsCalculatorOV";

public:
    bool matches(const std::string& calculatorName) const override {
        return endsWith(calculatorName, CALCULATOR_NAME);
    }
    Status initialize(
        const ::mediapipe::CalculatorGraphConfig_Node& nodeConfig,
        const std::string& graphName,
        const std::string& basePath,
        GraphSidePackets& sidePackets,
        GraphMetadata& /*metadata*/,
        const MetricProvider* /*metrics*/,
        ExecutionEngine& /*executionEngine*/,
        int32_t /*executionPriority*/) override {
        auto& embeddingsServableMap = sidePackets.embeddingsServableMap;
        if (!nodeConfig.node_options().size()) {
            SPDLOG_ERROR("Embeddings node missing options in graph: {}. ", graphName);
            return StatusCode::LLM_NODE_MISSING_OPTIONS;
        }
        if (nodeConfig.name().empty()) {
            SPDLOG_ERROR("Embeddings node name is missing in graph: {}. ", graphName);
            return StatusCode::LLM_NODE_MISSING_NAME;
        }
        std::string nodeName = nodeConfig.name();
        if (embeddingsServableMap.find(nodeName) != embeddingsServableMap.end()) {
            SPDLOG_ERROR("Embeddings node name: {} already used in graph: {}. ", nodeName, graphName);
            return StatusCode::LLM_NODE_NAME_ALREADY_EXISTS;
        }
        mediapipe::EmbeddingsCalculatorOVOptions nodeOptions;
        nodeConfig.node_options(0).UnpackTo(&nodeOptions);

        const auto modelsPath = resolveModelsPath(nodeOptions.models_path(), basePath);
        const std::optional<mediapipe::EmbeddingsCalculatorOVOptions_Pooling> graphPooling =
            nodeOptions.has_pooling() ? std::make_optional(nodeOptions.pooling()) : std::nullopt;
        const auto pooling = resolveEmbeddingsPooling(modelsPath, graphPooling);

        const std::optional<uint32_t> configuredMaxLength =
            nodeOptions.has_max_length() ? std::make_optional(nodeOptions.max_length()) : std::nullopt;

        if (configuredMaxLength.has_value() && configuredMaxLength.value() == 0) {
            SPDLOG_ERROR("Embeddings node name: {} invalid max_length (0) in graph: {}.", nodeName, graphName);
            return StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID;
        }
        if (nodeOptions.max_batch_size() == 0) {
            SPDLOG_ERROR("Embeddings node name: {} invalid max_batch_size (0) in graph: {}.", nodeName, graphName);
            return StatusCode::MEDIAPIPE_GRAPH_CONFIG_FILE_INVALID;
        }

        auto servable = std::make_shared<EmbeddingsServable>(
            nodeOptions.models_path(),
            nodeOptions.target_device(),
            nodeOptions.plugin_config(),
            basePath,
            pooling,
            nodeOptions.normalize_embeddings(),
            configuredMaxLength);
        servable->initialize(
            nodeOptions.models_path(),
            nodeOptions.target_device(),
            nodeOptions.plugin_config(),
            basePath);
        if (!nodeOptions.normalize_embeddings()) {
            SPDLOG_WARN("Deployment configured with normalize_embeddings=false. Requests that specify dimensions will apply L2 normalization, effectively overriding that setting. Embeddings node '{}' in graph '{}'.", nodeName, graphName);
        }
        embeddingsServableMap.insert(std::pair<std::string, std::shared_ptr<EmbeddingsServable>>(nodeName, std::move(servable)));
        return StatusCode::OK;
    }
};

static bool embeddingsNodeInitializerRegistered = []() {
    NodeInitializerRegistry::instance().add(std::make_unique<EmbeddingsNodeInitializer>());
    return true;
}();
}  // namespace ovms
