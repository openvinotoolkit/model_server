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
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include <iterator>
#include <optional>

#include <spdlog/spdlog.h>

#include <rapidjson/document.h>
#include <openvino/runtime/properties.hpp>
#include <rapidjson/error/en.h>
#include <rapidjson/istreamwrapper.h>

#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 4005 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator.pb.h"
#pragma GCC diagnostic pop
#pragma warning(pop)

#include "../config.hpp"
#include "../logging.hpp"
#include "../mediapipe_internal/mediapipe_utils.hpp"
#include "src/ov_version.hpp"
#include "src/status.hpp"
#include "io_processing/chat_template/analyzer.hpp"
#include "io_processing/chat_template/adjuster.hpp"
#include "io_processing/chat_template/probe.hpp"
#include "io_processing/base_output_parser.hpp"
#include "io_processing/parser_config_validation.hpp"
#include "runtime_chat_template_runtime_loader.hpp"
#include "src/filesystem/filesystem.hpp"
#include "../stringutils.hpp"
#include "language_model/continuous_batching/servable.hpp"
#include "language_model/continuous_batching/servable_initializer.hpp"
#include "language_model/legacy/servable_initializer.hpp"
#include "servable.hpp"
#include "servable_initializer.hpp"
#include "visual_language_model/continuous_batching/servable.hpp"
#include "visual_language_model/legacy/servable_initializer.hpp"
#include "omni_model/legacy/servable_initializer.hpp"
#include "omni_model/legacy/servable.hpp"

namespace ovms {

// Calls onLine for each line of the model-level rt_info block, from the last one upward.
static void scanModelRtInfo(const std::filesystem::path& xmlPath, const std::function<void(const std::string&)>& onLine) {
    std::ifstream file(xmlPath.string(), std::ios::binary);
    if (!file.good())
        throw std::runtime_error("Cannot read model XML: " + xmlPath.string());

    file.seekg(0, std::ios::end);
    std::streamoff remaining = file.tellg();

    static constexpr std::streamoff READ_BUF_SIZE = 4096;  // I/O buffer size, not a scan limit
    static constexpr size_t MAX_LINES = 500;               // safety cap if rt_info is never found

    bool inRtInfo = false;
    bool stop = false;
    size_t linesRead = 0;
    std::string buffer;

    // Scans a single line, walking the file from the last line upward.
    auto processLine = [&](const std::string& l) {
        if (l.find("</rt_info>") != std::string::npos) {
            inRtInfo = true;
            return;
        }
        if (l.find("<rt_info") != std::string::npos) {
            stop = true;
            return;
        }
        if (inRtInfo)
            onLine(l);
    };

    // Read backward in fixed-size buffers, prepending each earlier buffer to what's
    // already accumulated, popping complete lines off the tail as soon as they are known.
    // Stops as soon as the rt_info block has been fully scanned (its open tag reached)
    // or MAX_LINES have been processed without finding it.
    while (remaining > 0 && !stop && linesRead < MAX_LINES) {
        const std::streamoff readSize = std::min(READ_BUF_SIZE, remaining);
        remaining -= readSize;
        file.seekg(remaining, std::ios::beg);
        std::string chunk(static_cast<size_t>(readSize), '\0');
        if (!file.read(chunk.data(), readSize))
            throw std::runtime_error("Cannot read model XML: " + xmlPath.string());
        buffer.insert(0, chunk);

        size_t nlPos;
        while (!stop && linesRead < MAX_LINES && (nlPos = buffer.rfind('\n')) != std::string::npos) {
            processLine(buffer.substr(nlPos + 1));
            ++linesRead;
            buffer.erase(nlPos);
        }
    }
    if (!stop && linesRead < MAX_LINES && !buffer.empty()) {
        processLine(buffer);
    }
}

GenAiServableProperties::DraftModelStrategy detectDraftModelStrategy(const std::string& draftPath) {
    namespace fs = std::filesystem;
    using DS = GenAiServableProperties::DraftModelStrategy;
    if (fs::exists(fs::path(draftPath) / "openvino_mtp_model.xml"))
        return DS::MTP;

    const auto xmlPath = fs::path(draftPath) / "openvino_model.xml";
    if (!fs::exists(xmlPath))
        throw std::runtime_error("Draft model XML not found at: " + xmlPath.string());
    bool foundDflash = false;
    bool foundEagle3 = false;
    scanModelRtInfo(xmlPath, [&](const std::string& l) {
        auto isTruthy = [&](const char* key, bool& found) {
            if (found)
                return;
            auto keyPos = l.find(key);
            if (keyPos == std::string::npos)
                return;
            auto valuePos = l.find("value=", keyPos);
            if (valuePos == std::string::npos)
                return;
            if (l.find("\"1\"", valuePos) != std::string::npos ||
                l.find("\"True\"", valuePos) != std::string::npos ||
                l.find("\"true\"", valuePos) != std::string::npos)
                found = true;
        };
        isTruthy("dflash_mode", foundDflash);
        isTruthy("eagle3_mode", foundEagle3);
    });

    // DFlash takes priority over EAGLE3 (mirrors GenAI's CB pipeline strategy selection)
    if (foundDflash)
        return DS::DFLASH;
    if (foundEagle3)
        return DS::EAGLE3;
    return DS::FAST_DRAFT;
}

static std::optional<std::pair<uint32_t, uint32_t>> parseMajorMinor(const std::string& version) {
    uint32_t major = 0;
    uint32_t minor = 0;
    const char* end = version.data() + version.size();
    auto [majorEnd, majorError] = std::from_chars(version.data(), end, major);
    if (majorError != std::errc() || majorEnd == end || *majorEnd != '.')
        return std::nullopt;
    auto [minorEnd, minorError] = std::from_chars(majorEnd + 1, end, minor);
    if (minorError != std::errc() || (minorEnd != end && *minorEnd != '.' && *minorEnd != '-'))
        return std::nullopt;
    return std::make_pair(major, minor);
}

std::optional<std::string> findNewerModelVersion(const std::filesystem::path& modelsPath, const std::string& runtimeVersion) {
    static const std::string VERSION_TAG = "<Runtime_version value=\"";
    auto highest = parseMajorMinor(runtimeVersion);
    std::optional<std::string> newerVersion;
    if (!highest.has_value())
        return newerVersion;
    auto checkLine = [&](const std::string& line) {
        const auto tagPos = line.find(VERSION_TAG);
        if (tagPos == std::string::npos)
            return;
        const auto valuePos = tagPos + VERSION_TAG.size();
        const std::string version = line.substr(valuePos, line.find('"', valuePos) - valuePos);
        const auto parsed = parseMajorMinor(version);
        if (parsed.has_value() && *parsed > *highest) {
            highest = parsed;
            newerVersion = version;
        }
    };
    std::error_code ec;
    const std::filesystem::directory_iterator end;
    for (std::filesystem::directory_iterator it(modelsPath, ec); !ec && it != end; it.increment(ec)) {
        const auto& path = it->path();
        std::error_code fileError;
        if (path.extension() != ".xml" || path.filename().string().rfind("openvino_", 0) != 0 || !it->is_regular_file(fileError))
            continue;
        try {
            scanModelRtInfo(path, checkLine);
        } catch (const std::exception& e) {
            SPDLOG_LOGGER_DEBUG(modelmanager_logger, "Skipping OpenVINO version check: {}", e.what());
        }
    }
    if (ec)
        SPDLOG_LOGGER_DEBUG(modelmanager_logger, "Could not list {} to check its OpenVINO version: {}", modelsPath.string(), ec.message());
    return newerVersion;
}

static void warnIfModelIsNewerThanRuntime(const std::filesystem::path& modelsPath) {
    try {
        const std::string runtimeVersion = getOpenVINOVersion();
        const auto modelVersion = findNewerModelVersion(modelsPath, runtimeVersion);
        if (!modelVersion.has_value())
            return;
        SPDLOG_LOGGER_WARN(modelmanager_logger, "Model {} was converted with OpenVINO {}, which is newer than the running OpenVINO {}. Loading may fail or crash. If it does, use a model server version with a matching or newer OpenVINO.",
            modelsPath.string(), *modelVersion, runtimeVersion);
        // Loading an unsupported model can crash the process before the periodic flush.
        modelmanager_logger->flush();
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_DEBUG(modelmanager_logger, "Could not check OpenVINO version of model {}: {}", modelsPath.string(), e.what());
    }
}

static const std::string CHAT_TEMPLATE_WARNING_MESSAGE = "Chat template is unavailable. Servable will not respond to /chat/completions endpoint.";

static Status configureInputProcessingCapabilities(const std::shared_ptr<GenAiServableProperties>& properties,
    const mediapipe::LLMCalculatorOptions& nodeOptions) {
    VisionInputConfig videoConfig;
    Status status = configureVideoInputProcessing(videoConfig, nodeOptions);
    if (status != StatusCode::OK) {
        return status;
    }
    if (properties->inputProcessorContext.config.visionInputConfig.has_value()) {
        properties->inputProcessorContext.config.visionInputConfig = videoConfig;
    }
    const std::filesystem::path modelsPath(properties->modelsPath);
    if (!properties->inputProcessorContext.config.audioInputConfig.has_value() &&
        (std::filesystem::exists(modelsPath / "openvino_audio_embeddings_model.xml") ||
            std::filesystem::exists(modelsPath / "openvino_audio_encoder_model.xml"))) {
        properties->inputProcessorContext.config.audioInputConfig = AudioInputConfig::withResampling();
    }
    return StatusCode::OK;
}

// Dry-run probes: render the chat template with synthetic inputs to empirically
// detect what the template requires. This is model-agnostic and tests actual
// template behavior rather than relying solely on string pattern matching.
// Probes for:
//   - requiresObjectArguments (workaround: string→object conversion of tool_call arguments)
static void probeServableChatTemplateCaps(std::shared_ptr<GenAiServableProperties> properties) {
    if (properties->chatTemplateStatus != ChatTemplateStatus::AVAILABLE) {
        return;
    }
    if (!properties->chatTemplateCaps.supportsToolCalls) {
        return;
    }

    if (properties->chatTemplateEngine == ChatTemplateEngine::JINJA && properties->preparedChatTemplate.isPrepared()) {
        if (!probeChatTemplateCapsJinja([&templateProcessor = properties->preparedChatTemplate](const std::string& body, std::string& output) {
                return templateProcessor.apply(body, output);
            },
                properties->chatTemplateCaps)) {
            SPDLOG_LOGGER_WARN(llm_calculator_logger, "Jinja cannot render this template's tool calls correctly");
        }
        return;
    }

    // Minja path — use the shared probe component
    if (!probeChatTemplateCapsMinja(properties->tokenizer, properties->chatTemplateCaps)) {
        SPDLOG_LOGGER_WARN(llm_calculator_logger, "Minja cannot render this template's tool calls correctly");
    }

    if (!properties->reasoningParserName.empty() && !probeChatTemplateReasoning(properties->tokenizer, properties->chatTemplateCaps)) {
        SPDLOG_LOGGER_WARN(llm_calculator_logger, "Chat template does not support reasoning_content field");
    }

    if (!probeChatTemplateToolResponse(properties->tokenizer, properties->chatTemplateCaps)) {
        SPDLOG_LOGGER_WARN(llm_calculator_logger, "Chat template does not support tool response field correctly");
    }
}

Status GenAiServableInitializer::loadChatTemplate(std::shared_ptr<GenAiServableProperties> properties, const std::string& chatTemplateDirectory) {
    properties->chatTemplateStatus = ChatTemplateStatus::NOT_CHECKED;
    properties->chatTemplateSource = ChatTemplateSource::NONE;

    const std::string genAiResolvedTemplate = properties->chatTemplateEngine == ChatTemplateEngine::JINJA ? properties->tokenizer.get_original_chat_template() : properties->tokenizer.get_chat_template();
    // Phase 1: choose exactly one source. GenAI has already resolved tokenizer/model metadata.
    std::string templateSource;
    std::string templateLoadError;
    ChatTemplateSource selectedSource = ChatTemplateSource::NONE;
    bool templateSourceReadFailed = false;
    const std::filesystem::path chatTemplateJinjaPath = std::filesystem::path(chatTemplateDirectory) / "chat_template.jinja";
    SPDLOG_LOGGER_INFO(llm_calculator_logger, "Checking chat template override: {}", chatTemplateJinjaPath.string());
    std::error_code fileStatusError;
    const bool fileExists = std::filesystem::exists(chatTemplateJinjaPath, fileStatusError);
    if (fileStatusError) {
        templateSourceReadFailed = true;
        SPDLOG_LOGGER_ERROR(llm_calculator_logger, "Failed to inspect chat template file {}: {}",
            chatTemplateJinjaPath.string(), fileStatusError.message());
    } else if (fileExists) {
        std::ifstream chatTemplateFile(chatTemplateJinjaPath);
        if (!chatTemplateFile.is_open()) {
            templateSourceReadFailed = true;
            SPDLOG_LOGGER_ERROR(llm_calculator_logger, "Failed to open chat template file: {}", chatTemplateJinjaPath.string());
        } else {
            bool fileReadFailed = false;
            try {
                templateSource.assign(std::istreambuf_iterator<char>(chatTemplateFile), std::istreambuf_iterator<char>());
            } catch (const std::ios_base::failure& e) {
                templateSource.clear();
                fileReadFailed = true;
                SPDLOG_LOGGER_ERROR(llm_calculator_logger, "Failed while reading chat template file {}: {}",
                    chatTemplateJinjaPath.string(), e.what());
            }
            if (!fileReadFailed && chatTemplateFile.bad()) {
                templateSource.clear();
                fileReadFailed = true;
                SPDLOG_LOGGER_ERROR(llm_calculator_logger, "Failed while reading chat template file: {}", chatTemplateJinjaPath.string());
            }
            if (fileReadFailed) {
                templateSourceReadFailed = true;
            } else if (templateSource.empty()) {
                SPDLOG_LOGGER_WARN(llm_calculator_logger, "Chat template file is empty; trying GenAI's resolved template");
            } else {
                selectedSource = ChatTemplateSource::CHAT_TEMPLATE_JINJA;
            }
        }
    } else {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Chat template file not found: {}", chatTemplateJinjaPath.string());
    }

    if (selectedSource == ChatTemplateSource::NONE) {
        templateSource = genAiResolvedTemplate;
        if (!templateSource.empty()) {
            selectedSource = ChatTemplateSource::GENAI_TOKENIZER;
        }
    }

    if (selectedSource != ChatTemplateSource::NONE) {
        SPDLOG_LOGGER_INFO(llm_calculator_logger, "Selected chat template source: {}",
            selectedSource == ChatTemplateSource::CHAT_TEMPLATE_JINJA ? "chat_template.jinja" : "GenAI tokenizer/model");
    }

    // Phase 2: load the chosen source with the selected engine. Apply adjustments if needed.
    if (selectedSource != ChatTemplateSource::NONE && !templateSource.empty()) {
        const bool isJinja = properties->chatTemplateEngine == ChatTemplateEngine::JINJA;
        ChatTemplateAdjusterConfig adjusterConfig = isJinja ? ChatTemplateAdjusterConfig::forJinja() : ChatTemplateAdjusterConfig::forMinja();
        ChatTemplateAdjuster(adjusterConfig).adjust(templateSource);
        properties->tokenizer.set_chat_template(templateSource);

        if (isJinja) {
            std::string errorMessage;
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Preparing selected chat template with Python Jinja");
            if (properties->preparedChatTemplate.prepare(
                    chatTemplateDirectory,
                    templateSource,
                    properties->tokenizer.get_bos_token(),
                    properties->tokenizer.get_eos_token(),
                    errorMessage)) {
                properties->chatTemplateStatus = ChatTemplateStatus::AVAILABLE;
            } else {
                properties->chatTemplateStatus = ChatTemplateStatus::LOAD_FAILED;
                templateLoadError = errorMessage;
            }
        } else {
            properties->chatTemplateStatus = probeChatTemplateBasicRenderMinja(properties->tokenizer) ? ChatTemplateStatus::AVAILABLE : ChatTemplateStatus::INCOMPATIBLE;
        }

        if (properties->chatTemplateStatus == ChatTemplateStatus::AVAILABLE) {
            properties->chatTemplateSource = selectedSource;
        }
    } else {
        properties->chatTemplateStatus = templateSourceReadFailed ? ChatTemplateStatus::LOAD_FAILED : ChatTemplateStatus::MISSING;
    }

    if (properties->chatTemplateStatus != ChatTemplateStatus::AVAILABLE) {
        if (properties->chatTemplateStatus == ChatTemplateStatus::MISSING) {
            SPDLOG_LOGGER_WARN(modelmanager_logger, "{} No configured template source was found.", CHAT_TEMPLATE_WARNING_MESSAGE);
        } else if (properties->chatTemplateStatus == ChatTemplateStatus::LOAD_FAILED) {
            SPDLOG_LOGGER_WARN(modelmanager_logger,
                "{} Selected template source failed to load. Error: {}",
                CHAT_TEMPLATE_WARNING_MESSAGE, templateLoadError.empty() ? "source could not be read" : templateLoadError);
        } else {
            SPDLOG_LOGGER_WARN(llm_calculator_logger,
                "Selected template source is incompatible with Minja; disabling /chat/completions endpoint.");
        }
        properties->tokenizer.set_chat_template("");
        templateSource.clear();
        selectedSource = ChatTemplateSource::NONE;
    }

    properties->inputProcessorContext.tokenizer = properties->tokenizer;
    properties->inputProcessorContext.templateProcessor =
        properties->preparedChatTemplate.isPrepared() ? &properties->preparedChatTemplate : nullptr;
    return StatusCode::OK;
}

ChatTemplateAnalysisResult GenAiServableInitializer::analyzeChatTemplate(std::shared_ptr<GenAiServableProperties> properties) {
    const std::string templateSource = properties->chatTemplateEngine == ChatTemplateEngine::JINJA ? properties->tokenizer.get_original_chat_template() : properties->tokenizer.get_chat_template();
    auto analysisResult = ChatTemplateAnalyzer::analyze(templateSource);
    properties->chatTemplateCaps = analysisResult.caps;
    SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Chat template capabilities: {}",
        analysisResult.caps.toString());

    probeServableChatTemplateCaps(properties);
    SPDLOG_LOGGER_INFO(llm_calculator_logger, "Chat template loaded successfully. Engine: {}, Source: {}",
        properties->chatTemplateEngine == ChatTemplateEngine::JINJA ? "JINJA" : "MINJA",
        properties->chatTemplateSource == ChatTemplateSource::CHAT_TEMPLATE_JINJA ? "chat_template.jinja" : "GenAI-resolved tokenizer/model template");

    properties->inputProcessorContext.tokenizer = properties->tokenizer;
    properties->inputProcessorContext.chatTemplateCaps = properties->chatTemplateCaps;
    properties->inputProcessorContext.templateProcessor =
        properties->preparedChatTemplate.isPrepared() ? &properties->preparedChatTemplate : nullptr;
    return analysisResult;
}

static void detectDefaultContentParser(const std::shared_ptr<GenAiServableProperties>& properties) {
    const std::string configPath = FileSystem::appendSlash(properties->modelsPath) + "config.json";
    std::ifstream ifs(configPath);
    if (!ifs.is_open()) {
        return;
    }
    rapidjson::Document modelConfig;
    rapidjson::IStreamWrapper isw(ifs);
    rapidjson::ParseResult parseResult = modelConfig.ParseStream(isw);
    if (parseResult.Code() || !modelConfig.IsObject() || !modelConfig.HasMember("architectures") || !modelConfig["architectures"].IsArray()) {
        return;
    }
    for (const auto& architecture : modelConfig["architectures"].GetArray()) {
        if (architecture.IsString() && std::string_view(architecture.GetString(), architecture.GetStringLength()) == "Qwen3ASRForConditionalGeneration") {
            properties->contentParserName = "qwen3asr";
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Auto-detected content_parser: {}", properties->contentParserName);
            break;
        }
    }
}

void GenAiServableInitializer::selectOutputParsers(
    const std::shared_ptr<GenAiServableProperties>& properties,
    const std::optional<ChatTemplateAnalysisResult>& analysisResult) {
    if (!isParserDisabled(properties->toolParserName)) {
        if (!properties->toolParserName.empty()) {
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Using manually configured tool_parser: {}", properties->toolParserName);
        } else if (analysisResult.has_value() && analysisResult->detectedToolParser.has_value()) {
            properties->toolParserName = analysisResult->detectedToolParser.value();
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Auto-detected tool_parser: {}", properties->toolParserName);
        }
    } else {
        SPDLOG_LOGGER_INFO(llm_calculator_logger, "Tool parser explicitly disabled");
        properties->toolParserName.clear();
    }

    if (!isParserDisabled(properties->reasoningParserName)) {
        if (!properties->reasoningParserName.empty()) {
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Using manually configured reasoning_parser: {}", properties->reasoningParserName);
        } else if (analysisResult.has_value() && analysisResult->detectedReasoningParser.has_value()) {
            properties->reasoningParserName = analysisResult->detectedReasoningParser.value();
            SPDLOG_LOGGER_INFO(llm_calculator_logger, "Auto-detected reasoning_parser: {}", properties->reasoningParserName);
        }
    } else {
        SPDLOG_LOGGER_INFO(llm_calculator_logger, "Reasoning parser explicitly disabled");
        properties->reasoningParserName.clear();
    }

    if (!properties->reasoningParserName.empty()) {
        properties->reasoningTagsAreSpecialTokens = hasSingleSpecialTokenTags(properties->tokenizer, getDefaultReasoningParsingConfig(properties->reasoningParserName));
        SPDLOG_LOGGER_INFO(llm_calculator_logger, "Reasoning parser {} tags are {}special tokens", properties->reasoningParserName,
            *properties->reasoningTagsAreSpecialTokens ? "" : "not ");
    }

    detectDefaultContentParser(properties);
}

Status GenAiServableInitializer::validateChatTemplateAvailability(
    const std::shared_ptr<GenAiServableProperties>& properties) {
    if (properties->chatTemplateStatus != ChatTemplateStatus::AVAILABLE) {
        const char* failureReason = "template availability could not be determined";
        if (properties->chatTemplateStatus == ChatTemplateStatus::LOAD_FAILED) {
            failureReason = "the selected template could not be loaded";
        } else if (properties->chatTemplateStatus == ChatTemplateStatus::INCOMPATIBLE) {
            failureReason = "the selected template is incompatible with the configured engine";
        } else if (properties->chatTemplateStatus == ChatTemplateStatus::MISSING) {
            failureReason = "no chat template was found";
        }
        return Status(StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED,
            "Explicit chat_template_engine requires a compatible chat template, but " + std::string(failureReason) + ".");
    }
    return StatusCode::OK;
}

void GenAiServableInitializer::applyGlobalCacheDir(std::shared_ptr<GenAiServableProperties> properties) {
    // Propagate the global --cache_dir (ServerSettings) into the pipeline plugin config.
    // Unlike the non-CB ModelInstance path (ModelInstance::setCacheOptions), these GenAI
    // initializers construct the pipeline directly, so the server-level cache_dir is
    // otherwise never applied and compiled-model cache artifacts are never persisted.
    // An explicit CACHE_DIR in the node's plugin_config remains authoritative.
    const std::string& globalCacheDir = Config::instance().cacheDir();
    if (globalCacheDir.empty()) {
        return;
    }
    if (properties->pluginConfig.find(ov::cache_dir.name()) == properties->pluginConfig.end()) {
        properties->pluginConfig[ov::cache_dir.name()] = globalCacheDir;
        SPDLOG_DEBUG("Applying global cache_dir to GenAI pipeline: {}", globalCacheDir);
    } else {
        SPDLOG_DEBUG("CACHE_DIR set explicitly in node plugin_config; keeping user value over global cache_dir");
    }
}

void GenAiServableInitializer::applyDefaultGGUFReader(std::shared_ptr<GenAiServableProperties> properties) {
    constexpr char ggufReaderProperty[] = "GGUF_READER";
    if (properties->pluginConfig.find(ggufReaderProperty) == properties->pluginConfig.end()) {
        properties->pluginConfig[ggufReaderProperty] = "FRONTEND";
    }
}

ChatTemplateEngine GenAiServableInitializer::determineChatTemplateEngine(
    const mediapipe::LLMCalculatorOptions& nodeOptions) {
    if (nodeOptions.has_chat_template_engine() &&
        nodeOptions.chat_template_engine() == mediapipe::LLMCalculatorOptions::MINJA) {
        return ChatTemplateEngine::MINJA;
    }
    std::string initializationError;
    const bool pythonRuntimeAvailable = ensurePythonRuntimeInitialized(initializationError);
    return determineChatTemplateModeWithRuntimeContext(nodeOptions, pythonRuntimeAvailable);
}

ChatTemplateEngine GenAiServableInitializer::determineChatTemplateModeWithRuntimeContext(
    const mediapipe::LLMCalculatorOptions& nodeOptions,
    bool pythonRuntimeAvailable) {
    if (!nodeOptions.has_chat_template_engine()) {
        return pythonRuntimeAvailable ? ChatTemplateEngine::JINJA : ChatTemplateEngine::MINJA;
    }
    if (nodeOptions.chat_template_engine() == mediapipe::LLMCalculatorOptions::JINJA) {
        if (!pythonRuntimeAvailable) {
            throw std::runtime_error("chat_template_engine=JINJA requires an available Python runtime");
        }
        return ChatTemplateEngine::JINJA;
    }
    return ChatTemplateEngine::MINJA;
}

Status GenAiServableInitializer::applyMoeOffloading(GenAiServableProperties& properties, const mediapipe::LLMCalculatorOptions& nodeOptions) {
    const std::string& ratio = nodeOptions.offload_moe_ratio();
    if (!isValidOffloadMoeRatio(ratio)) {
        SPDLOG_ERROR("offload_moe_ratio must be between 0 and 100");
        return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
    }
    if (properties.pluginConfig.count("OFFLOAD_RATIO")) {
        SPDLOG_WARN("OFFLOAD_RATIO in plugin_config takes precedence over offload_moe_ratio.");
    } else {
        properties.pluginConfig["OFFLOAD_RATIO"] = ratio;
    }
    if (properties.pluginConfig.count("WEIGHTS_PATH")) {
        SPDLOG_WARN("WEIGHTS_PATH in plugin_config takes precedence over the path generated by offload_moe_ratio.");
    } else {
        const std::filesystem::path modelDirectory = std::filesystem::canonical(properties.modelsPath);
        const bool hasLanguageModel = std::filesystem::exists(modelDirectory / "openvino_language_model.xml");
        const bool hasStandardModel = std::filesystem::exists(modelDirectory / "openvino_model.xml");
        const std::filesystem::path weightsPath = modelDirectory / (hasLanguageModel || !hasStandardModel ? "openvino_language_model.bin" : "openvino_model.bin");
        properties.pluginConfig["WEIGHTS_PATH"] = weightsPath.string();
        SPDLOG_DEBUG("Applying WEIGHTS_PATH for MoE offloading: {}", weightsPath.string());
    }
    return StatusCode::OK;
}

Status parseModelsPath(std::string& outPath, const std::string& modelsPath, const std::string& graphPath) {
    auto fsModelsPath = std::filesystem::path(modelsPath);
    if (fsModelsPath.is_relative()) {
        outPath = (std::filesystem::path(graphPath) / fsModelsPath).string();
    } else {
        outPath = fsModelsPath.string();
    }

    if (outPath.empty()) {
        SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node models_path: {} is empty. ", outPath);
        return StatusCode::LLM_NODE_DIRECTORY_DOES_NOT_EXIST;
    }
    if (!std::filesystem::exists(outPath)) {
        SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node models_path: {} does not exist. ", outPath);
        return StatusCode::LLM_NODE_DIRECTORY_DOES_NOT_EXIST;
    }
    if (std::filesystem::is_directory(outPath) || (std::filesystem::path(outPath).extension() == ".gguf")) {
        return StatusCode::OK;
    }
    SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node models_path: {} is not a directory nor GGUF file ", outPath);
    return StatusCode::LLM_NODE_PATH_DOES_NOT_EXIST_AND_NOT_GGUFFILE;
}

static std::optional<uint32_t> findMaxLengthField(const rapidjson::Value& config) {
    if (!config.IsObject()) {
        return std::nullopt;
    }
    static const std::vector<std::string> maxLengthFields = {"max_position_embeddings", "n_positions", "seq_len", "seq_length", "n_ctx", "sliding_window"};
    for (const auto& field : maxLengthFields) {
        auto it = config.FindMember(field.c_str());
        if (it != config.MemberEnd() && it->value.IsUint()) {
            return it->value.GetUint();
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> parseMaxModelLength(std::string& modelsPath) {
    std::string configPath = FileSystem::appendSlash(modelsPath) + "config.json";
    std::optional<uint32_t> maxModelLength;
    if (std::filesystem::exists(configPath.c_str())) {
        std::ifstream ifs(configPath);
        if (!ifs.is_open()) {
            return maxModelLength;
        }
        rapidjson::Document modelConfig;
        rapidjson::IStreamWrapper isw(ifs);
        rapidjson::ParseResult parseResult = modelConfig.ParseStream(isw);
        if (parseResult.Code()) {
            return maxModelLength;
        }
        maxModelLength = findMaxLengthField(modelConfig);
        // Composite VLM/omni configs (e.g. Qwen3.5-Omni) nest the language model's
        // parameters under "text_config" instead of the top level.
        if (!maxModelLength.has_value() && modelConfig.HasMember("text_config") && modelConfig["text_config"].IsObject()) {
            maxModelLength = findMaxLengthField(modelConfig["text_config"]);
        }
    }
    return maxModelLength;
}

Status determinePipelineTypeFromGGUF(const std::filesystem::path& ggufPath, const mediapipe::LLMCalculatorOptions& nodeOptions, PipelineType& pipelineType) {
    // Default to continuous batching unless the legacy pipeline is explicitly requested.
    pipelineType = nodeOptions.pipeline_type() == mediapipe::LLMCalculatorOptions::LM ? PipelineType::LM : PipelineType::LM_CB;

    if (nodeOptions.device() == "NPU") {
        if (nodeOptions.pipeline_type() != mediapipe::LLMCalculatorOptions::AUTO && nodeOptions.pipeline_type() != mediapipe::LLMCalculatorOptions::LM) {
            SPDLOG_LOGGER_ERROR(modelmanager_logger, "GGUF models on NPU device support only LM pipeline type.");
            return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
        }
        pipelineType = PipelineType::LM;
    }

    return StatusCode::OK;
}

Status determinePipelineTypeFromIR(const std::filesystem::path& irPath, const mediapipe::LLMCalculatorOptions& nodeOptions, const std::string& graphPath, PipelineType& pipelineType) {
    // Assuming that models_path is always set
    std::string parsedModelsPath;
    auto status = parseModelsPath(parsedModelsPath, nodeOptions.models_path(), graphPath);
    if (status != StatusCode::OK) {
        return status;
    }

    std::filesystem::path parsedModelsPathFs(parsedModelsPath);

    // Existence of talker model indicates omni pipeline
    const bool hasTalkerModel = std::filesystem::exists(parsedModelsPathFs / "openvino_talker_model.xml");
    const bool hasAudioDecoderModel = std::filesystem::exists(parsedModelsPathFs / "openvino_audio_decoder_model.xml");
    const bool hasTextEmbeddingsModel = std::filesystem::exists(parsedModelsPathFs / "openvino_text_embeddings_model.xml");
    const bool hasVisionEmbeddingsModel = std::filesystem::exists(parsedModelsPathFs / "openvino_vision_embeddings_model.bin");
    const bool hasAudioEmbeddingsModel = std::filesystem::exists(parsedModelsPathFs / "openvino_audio_embeddings_model.xml");
    const bool hasAudioEncoderModel = std::filesystem::exists(parsedModelsPathFs / "openvino_audio_encoder_model.xml");
    SPDLOG_LOGGER_DEBUG(modelmanager_logger, "Model capabilities for {}: talker={}, audio decoder={}, text embeddings={}, vision embeddings={}, audio embeddings={}, audio encoder={}",
        parsedModelsPath, hasTalkerModel, hasAudioDecoderModel, hasTextEmbeddingsModel, hasVisionEmbeddingsModel, hasAudioEmbeddingsModel, hasAudioEncoderModel);
    const bool isMultimodal = hasTextEmbeddingsModel &&
                              (hasVisionEmbeddingsModel || hasAudioEmbeddingsModel || hasAudioEncoderModel);

    // Text embeddings plus vision embeddings, audio embeddings, or an audio encoder
    // indicates a multimodal pipeline.
    // But if it has talker model, it means it is Omni pipeline which is built out of VLM Pipeline and Talker
    bool isOmni = (hasTalkerModel || hasAudioDecoderModel) && isMultimodal;

    // If pipeline type is not explicitly defined by the user, we need to determine it based on the content of the models directory and configuration
    if (nodeOptions.pipeline_type() == mediapipe::LLMCalculatorOptions::AUTO) {
        if (isOmni) {
            pipelineType = PipelineType::OMNI;
        } else if (nodeOptions.device() == "NPU") {
            if (isMultimodal) {
                pipelineType = PipelineType::VLM;
            } else {
                pipelineType = PipelineType::LM;
            }
        } else {
            if (isMultimodal) {
                pipelineType = PipelineType::VLM_CB;
            } else {
                pipelineType = PipelineType::LM_CB;
            }
        }
    } else {
        switch (nodeOptions.pipeline_type()) {
        case mediapipe::LLMCalculatorOptions::LM:
            pipelineType = PipelineType::LM;
            break;
        case mediapipe::LLMCalculatorOptions::VLM:
            pipelineType = PipelineType::VLM;
            break;
        case mediapipe::LLMCalculatorOptions::LM_CB:
            pipelineType = PipelineType::LM_CB;
            break;
        case mediapipe::LLMCalculatorOptions::VLM_CB:
            pipelineType = PipelineType::VLM_CB;
            break;
        case mediapipe::LLMCalculatorOptions::OMNI:
            pipelineType = PipelineType::OMNI;
            break;
        default:
            SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node options do not contain any recognized pipeline configuration.");
            return StatusCode::INTERNAL_ERROR;
        }

        if (!isMultimodal && (pipelineType == PipelineType::VLM || pipelineType == PipelineType::VLM_CB)) {
            SPDLOG_LOGGER_ERROR(modelmanager_logger, "Model does not have multimodal capabilities required by pipeline {}. Use an LM or LM_CB pipeline instead.",
                mediapipe::LLMCalculatorOptions_PipelineType_Name(nodeOptions.pipeline_type()));
            return StatusCode::INTERNAL_ERROR;
        }

        if (pipelineType == PipelineType::OMNI && !isOmni) {
            SPDLOG_LOGGER_ERROR(modelmanager_logger, "The OMNI pipeline requires multimodal capabilities and a talker or audio decoder. Use {} instead.",
                isMultimodal ? "a VLM or VLM_CB pipeline" : "an LM or LM_CB pipeline");
            return StatusCode::INTERNAL_ERROR;
        }
    }
    // GenAI selects its embedding-input backend when a separate text embeddings model is present.
    if (hasTextEmbeddingsModel && (pipelineType == PipelineType::LM || pipelineType == PipelineType::LM_CB)) {
        SPDLOG_LOGGER_ERROR(modelmanager_logger, "Model at {} requires inputs_embeds, but the {} pipeline supplies input_ids. Use VLM or VLM_CB with a compatible multimodal export, or a text-only export accepting input_ids.",
            parsedModelsPath, pipelineType == PipelineType::LM ? "LM" : "LM_CB");
        return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
    }
    return StatusCode::OK;
}

Status determinePipelineType(PipelineType& pipelineType, const mediapipe::LLMCalculatorOptions& nodeOptions, const std::string& graphPath, ModelsFormat& detectedFormat) {
    // Assuming that models_path is always set
    std::string parsedModelsPath;
    auto status = parseModelsPath(parsedModelsPath, nodeOptions.models_path(), graphPath);
    if (status != StatusCode::OK) {
        return status;
    }

    std::filesystem::path parsedModelsPathFs(parsedModelsPath);

    const bool isGGUF = parsedModelsPathFs.extension() == ".gguf";
    status = isGGUF ? determinePipelineTypeFromGGUF(parsedModelsPathFs, nodeOptions, pipelineType) : determinePipelineTypeFromIR(parsedModelsPathFs, nodeOptions, graphPath, pipelineType);
    detectedFormat = isGGUF ? ModelsFormat::GGUF : ModelsFormat::IR;

    return status;
}

Status configureVideoInputProcessing(VisionInputConfig& config, const mediapipe::LLMCalculatorOptions& nodeOptions) {
    const auto& visionOptions = nodeOptions.input_vision();
    if ((visionOptions.has_video_fps() && (!std::isfinite(visionOptions.video_fps()) || visionOptions.video_fps() <= 0.0F)) || visionOptions.video_max_frames() == 0) {
        SPDLOG_ERROR("input_vision.video_fps must be finite and greater than zero when provided, and input_vision.video_max_frames must be greater than zero");
        return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
    }
    config.videoMaxFrames = visionOptions.video_max_frames();
    config.videoFps = visionOptions.has_video_fps() ? std::optional<float>{visionOptions.video_fps()} : std::nullopt;
    return StatusCode::OK;
}

Status initializeGenAiServable(std::shared_ptr<GenAiServable>& servable, const ::mediapipe::CalculatorGraphConfig::Node& graphNodeConfig,
    const std::string& graphPath, std::optional<LLMMetricReporterFactory> createMetricReporter) {
    mediapipe::LLMCalculatorOptions nodeOptions;
    graphNodeConfig.node_options(0).UnpackTo(&nodeOptions);
    ModelsFormat modelsFormat{ModelsFormat::NONE};
    Status status = StatusCode::OK;

    if (nodeOptions.has_models_path()) {
        // Need to initialize pipelineType with some value to avoid compiler warning;
        // determinePipelineType will set it properly.
        PipelineType pipelineType{PipelineType::LM_CB};
        status = determinePipelineType(pipelineType, nodeOptions, graphPath, modelsFormat);
        if (status != StatusCode::OK) {
            return status;
        }
        warnIfModelIsNewerThanRuntime(std::filesystem::path(graphPath) / nodeOptions.models_path());
        if (!nodeOptions.draft_models_path().empty()) {
            warnIfModelIsNewerThanRuntime(std::filesystem::path(graphPath) / nodeOptions.draft_models_path());
        }
        if (pipelineType == PipelineType::LM_CB) {
            SPDLOG_LOGGER_INFO(modelmanager_logger, "Initializing Language Model Continuous Batching servable");
            ContinuousBatchingServableInitializer cbServableInitializer(std::move(createMetricReporter));
            servable = std::make_shared<ContinuousBatchingServable>();
            status = cbServableInitializer.initialize(servable, nodeOptions, graphPath, modelsFormat);
            if (status != StatusCode::OK) {
                SPDLOG_LOGGER_ERROR(modelmanager_logger, "Error during LLM node resources initialization: {}", status.string());
                return status;
            }
        } else if (pipelineType == PipelineType::VLM_CB) {
            // VLM uses CB engine, so initialization part is shared (both servables share the same properties),
            // therefore we can use CB servable initializer to initialize VLM servable
            if (!nodeOptions.draft_models_path().empty()) {
                // Only plain Fast Draft is unsupported for VLM; EAGLE3, DFlash and MTP all work
                auto fsDraftPath = std::filesystem::path(nodeOptions.draft_models_path());
                if (!fsDraftPath.is_absolute())
                    fsDraftPath = std::filesystem::path(graphPath) / fsDraftPath;
                try {
                    auto strategy = detectDraftModelStrategy(fsDraftPath.string());
                    if (strategy == GenAiServableProperties::DraftModelStrategy::FAST_DRAFT) {
                        SPDLOG_LOGGER_ERROR(modelmanager_logger, "Fast Draft speculative decoding is not supported for VLM pipelines. Use an EAGLE3 head, DFlash, or an MTP model instead.");
                        return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
                    }
                } catch (const std::exception& e) {
                    SPDLOG_LOGGER_ERROR(modelmanager_logger, "Failed to detect draft model strategy: {}", e.what());
                    return StatusCode::LLM_NODE_RESOURCE_STATE_INITIALIZATION_FAILED;
                }
            }
            SPDLOG_LOGGER_INFO(modelmanager_logger, "Initializing Visual Language Model Continuous Batching servable");
            ContinuousBatchingServableInitializer cbServableInitializer(std::move(createMetricReporter));
            servable = std::make_shared<VisualLanguageModelServable>();
            status = cbServableInitializer.initialize(servable, nodeOptions, graphPath, modelsFormat);
            if (status != StatusCode::OK) {
                SPDLOG_LOGGER_ERROR(modelmanager_logger, "Error during LLM node resources initialization: {}", status.string());
                return status;
            }
        } else if (pipelineType == PipelineType::LM) {
            SPDLOG_LOGGER_INFO(modelmanager_logger, "Initializing Language Model Legacy servable");
            LegacyServableInitializer legacyServableInitializer;
            status = legacyServableInitializer.initialize(servable, nodeOptions, graphPath, modelsFormat);
            if (status != StatusCode::OK) {
                SPDLOG_LOGGER_ERROR(modelmanager_logger, "Error during LLM node resources initialization: {}", status.string());
                return status;
            }
        } else if (pipelineType == PipelineType::VLM) {
            SPDLOG_LOGGER_INFO(modelmanager_logger, "Initializing Visual Language Model Legacy servable");
            VisualLanguageModelLegacyServableInitializer legacyServableInitializer;
            status = legacyServableInitializer.initialize(servable, nodeOptions, graphPath, modelsFormat);
            if (status != StatusCode::OK) {
                SPDLOG_LOGGER_ERROR(modelmanager_logger, "Error during LLM node resources initialization: {}", status.string());
                return status;
            }
        } else if (pipelineType == PipelineType::OMNI) {
            SPDLOG_LOGGER_INFO(modelmanager_logger, "Initializing Omni Model Legacy servable");
            OmniModelLegacyServableInitializer omniServableInitializer;
            status = omniServableInitializer.initialize(servable, nodeOptions, graphPath, modelsFormat);
            if (status != StatusCode::OK) {
                SPDLOG_LOGGER_ERROR(modelmanager_logger, "Error during LLM node resources initialization: {}", status.string());
                return status;
            }
        } else {
            SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node options do not contain any recognized pipeline configuration.");
            return StatusCode::INTERNAL_ERROR;
        }
    } else {
        SPDLOG_LOGGER_ERROR(modelmanager_logger, "LLM node requires models_path to be set.");
        return StatusCode::INTERNAL_ERROR;
    }
    servable->getProperties()->modelsFormat = modelsFormat;
    servable->determineDecodingMethod();
    auto properties = servable->getProperties();
    status = configureInputProcessingCapabilities(properties, nodeOptions);
    if (status != StatusCode::OK) {
        return status;
    }
    return StatusCode::OK;
}
}  // namespace ovms
