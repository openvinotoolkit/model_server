//*****************************************************************************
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
#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 4005 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator.pb.h"
#pragma GCC diagnostic pop
#pragma warning(pop)
#include "src/llm/llm_calculator.pb.h"
#include "src/llm/servable.hpp"
#include "io_processing/chat_template/analyzer.hpp"

namespace ovms {

// Defines what servable type should be initialized based on the pipeline type
enum class PipelineType {
    LM,      // Single modality (text only), text generation based on LLMPipeline
    VLM,     // Multimodal (text and image), text generation based on LLMPipeline
    LM_CB,   // Single modality (text only), text generation based on ContinuousBatchingPipeline
    VLM_CB,  // Multimodal (text and image), text generation based on ContinuousBatchingPipeline
    OMNI,    // Omni model (text, image, audio input; text + speech output) based on OmniPipeline

    // Note that *_CB pipelines do not support execution on NPU
};

class Status;
class GenAiServable;
class LLMMetricReporter;
struct GenAiServableProperties;

// Creates the metric reporter of an LLM node. It is invoked only for pipelines that publish
// LLM metrics, once the pipeline is ready, so other pipelines and failed loads register no series.
// Pass std::nullopt instead of a factory to disable metric reporter creation.
using LLMMetricReporterFactory = std::function<std::shared_ptr<LLMMetricReporter>()>;

class GenAiServableInitializer {
public:
    virtual ~GenAiServableInitializer() = default;
    static Status loadChatTemplate(std::shared_ptr<GenAiServableProperties> properties, const std::string& chatTemplateDirectory);
    static ChatTemplateAnalysisResult analyzeChatTemplate(std::shared_ptr<GenAiServableProperties> properties);
    static void selectOutputParsers(const std::shared_ptr<GenAiServableProperties>& properties,
        const std::optional<ChatTemplateAnalysisResult>& analysisResult);
    static Status validateChatTemplateAvailability(const std::shared_ptr<GenAiServableProperties>& properties);
    // Propagates the global --cache_dir (ServerSettings) into the pipeline plugin config
    // when the node did not set an explicit CACHE_DIR. Shared by every GenAI initializer
    // (continuous batching and legacy, LM and VLM) since they all construct GenAI pipelines
    // directly and would otherwise never apply the server-level cache_dir.
    static void applyGlobalCacheDir(std::shared_ptr<GenAiServableProperties> properties);
    static Status applyMoeOffloading(GenAiServableProperties& properties, const mediapipe::LLMCalculatorOptions& nodeOptions);
    static void applyDefaultGGUFReader(std::shared_ptr<GenAiServableProperties> properties);
    static ChatTemplateEngine determineChatTemplateEngine(const mediapipe::LLMCalculatorOptions& nodeOptions);
    static ChatTemplateEngine determineChatTemplateModeWithRuntimeContext(const mediapipe::LLMCalculatorOptions& nodeOptions,
        bool pythonRuntimeAvailable);
    /*
    initialize method implementation MUST fill servable with all required properties i.e. pipeline, tokenizer, configs etc. based on mediapipe node options.
    It is strictly connected with the servable, so implementation of this method in a derived class should be aware of the specific servable class structure
    and fill both common and servable specific properties required for the servable to implement its interface.
    */
    virtual Status initialize(std::shared_ptr<GenAiServable>& servable, const mediapipe::LLMCalculatorOptions& nodeOptions, std::string graphPath, const ModelsFormat& modelsFormat) = 0;
};
Status parseModelsPath(std::string& outPath, const std::string& modelsPath, const std::string& graphPath);
Status configureVideoInputProcessing(VisionInputConfig& config, const mediapipe::LLMCalculatorOptions& nodeOptions);
std::optional<uint32_t> parseMaxModelLength(std::string& modelsPath);
// Detects draft model strategy from model artifacts without a full model load.
// Scans the tail of the draft model XML (walking backward in bounded chunks/lines, up to a line cap)
// to find eagle3/dflash rt_info markers; MTP is detected separately via file presence.
// DFlash takes priority over EAGLE3 when both markers are present (matches GenAI's strategy selection order).
// Throws std::runtime_error if the XML is missing or cannot be opened/read.
GenAiServableProperties::DraftModelStrategy detectDraftModelStrategy(const std::string& draftPath);
// Returns the highest Runtime_version found in the top-level openvino_*.xml files of modelsPath,
// if its major.minor is newer than runtimeVersion. Missing or malformed versions and unreadable files are ignored.
std::optional<std::string> findNewerModelVersion(const std::filesystem::path& modelsPath, const std::string& runtimeVersion);

Status determinePipelineTypeFromGGUF(const std::filesystem::path& ggufPath, const mediapipe::LLMCalculatorOptions& nodeOptions, PipelineType& pipelineType);
Status determinePipelineTypeFromIR(const std::filesystem::path& irPath, const mediapipe::LLMCalculatorOptions& nodeOptions, const std::string& graphPath, PipelineType& pipelineType);
Status determinePipelineType(PipelineType& pipelineType, const mediapipe::LLMCalculatorOptions& nodeOptions, const std::string& graphPath, ModelsFormat& detectedFormat);
Status initializeGenAiServable(std::shared_ptr<GenAiServable>& servable, const ::mediapipe::CalculatorGraphConfig::Node& graphNodeConfig,
    const std::string& graphPath, std::optional<LLMMetricReporterFactory> createMetricReporter = std::nullopt);
}  // namespace ovms
