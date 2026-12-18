#pragma once
//*****************************************************************************
// Copyright 2022 Intel Corporation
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
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ovms {

enum GraphExportType : unsigned int {
    TEXT_GENERATION_GRAPH,
    RERANK_GRAPH,
    EMBEDDINGS_GRAPH,
    IMAGE_GENERATION_GRAPH,
    TEXT_TO_SPEECH_GRAPH,
    SPEECH_TO_TEXT_GRAPH,
    UNKNOWN_GRAPH
};

enum ModelDownlaodType : unsigned int {
    GIT_CLONE_DOWNLOAD,
    OPTIMUM_CLI_DOWNLOAD,
    GGUF_DOWNLOAD,
    UNKNOWN_DOWNLOAD
};

const std::map<GraphExportType, std::string> typeToString = {
    {TEXT_GENERATION_GRAPH, "text_generation"},
    {RERANK_GRAPH, "rerank"},
    {EMBEDDINGS_GRAPH, "embeddings"},
    {IMAGE_GENERATION_GRAPH, "image_generation"},
    {TEXT_TO_SPEECH_GRAPH, "text2speech"},
    {SPEECH_TO_TEXT_GRAPH, "speech2text"},
    {UNKNOWN_GRAPH, "unknown_graph"}};

const std::map<std::string, GraphExportType> stringToType = {
    {"text_generation", TEXT_GENERATION_GRAPH},
    {"rerank", RERANK_GRAPH},
    {"embeddings", EMBEDDINGS_GRAPH},
    {"image_generation", IMAGE_GENERATION_GRAPH},
    {"text2speech", TEXT_TO_SPEECH_GRAPH},
    {"speech2text", SPEECH_TO_TEXT_GRAPH},
    {"unknown_graph", UNKNOWN_GRAPH}};

std::string enumToString(GraphExportType type);
GraphExportType stringToEnum(const std::string& inString);

enum ConfigExportType : int {
    ENABLE_MODEL,
    DISABLE_MODEL,
    DELETE_MODEL,
    UNKNOWN_MODEL
};

const std::map<ConfigExportType, std::string> configExportTypeToString = {
    {ENABLE_MODEL, "ENABLE_MODEL"},
    {DISABLE_MODEL, "DISABLE_MODEL"},
    {DELETE_MODEL, "DELETE_MODEL"},
    {UNKNOWN_MODEL, "UNKNOWN_MODEL"}};

const std::map<std::string, ConfigExportType> stringToConfigExportType = {
    {"ENABLE_MODEL", ENABLE_MODEL},
    {"DISABLE_MODEL", DISABLE_MODEL},
    {"DELETE_MODEL", DELETE_MODEL},
    {"UNKNOWN_MODEL", UNKNOWN_MODEL}};

std::string enumToString(ConfigExportType type);
ConfigExportType stringToConfigExportEnum(const std::string& inString);
bool isOptimumCliDownload(const std::string& sourceModel, std::optional<std::string> ggufFilename);

enum OvmsServerMode : int {
    SERVING_MODELS_MODE,
    HF_PULL_MODE,
    HF_PULL_AND_START_MODE,
    LIST_MODELS_MODE,
    MODIFY_CONFIG_MODE,
    IN_MEMORY_GRAPH_MODE,
    CONFIGURE_MODE,
    UNKNOWN_MODE
};

struct PluginConfigSettingsImpl {
    std::optional<std::string> manualString;
    std::optional<std::string> kvCachePrecision;
    std::optional<uint32_t> maxPromptLength;
    std::optional<std::string> modelDistributionPolicy;
    std::optional<uint32_t> numStreams;
    std::optional<std::string> cacheDir;
    std::optional<bool> useNpuPrefixCaching;
    bool empty() const {
        return !kvCachePrecision.has_value() &&
               !maxPromptLength.has_value() &&
               !modelDistributionPolicy.has_value() &&
               !numStreams.has_value() &&
               !cacheDir.has_value() &&
               !useNpuPrefixCaching.has_value() &&
               (!manualString.has_value() || manualString.value().empty());
    }
};

struct TextGenGraphSettingsImpl {
    uint32_t maxNumSeqs = 256;
    std::string enablePrefixCaching = "true";
    uint32_t cacheSize = 10;
    std::string dynamicSplitFuse = "true";
    std::optional<uint32_t> maxNumBatchedTokens;
    std::optional<std::string> draftModelDirName;
    bool draftEagle3Mode = false;  // deprecated: strategy is now auto-detected from model rt_info
    std::optional<std::string> draftDevice;
    std::optional<std::string> draftModelPath;
    std::optional<std::string> pipelineType;
    std::optional<std::string> reasoningParser;
    std::optional<std::string> toolParser;
    std::optional<std::string> chatTemplateEngine;
    std::string enableToolGuidedGeneration = "false";
    std::optional<uint64_t> cacheIntervalMultiplier;
    std::optional<std::string> prioritySchedulingPreemptionMode;
    std::optional<int64_t> prioritySchedulingPreemptionThreshold;
    std::optional<uint64_t> prioritySchedulingMaxLowerPriorityTokensPerStep;
    std::optional<std::string> shareInFlightPrefix;
    std::optional<std::string> linearAttentionCheckpointMode;
    std::optional<float> inputVideoFps;
    std::optional<uint32_t> inputVideoMaxFrames;
    std::optional<std::string> offloadMoeRatio;
    std::optional<std::string> kvCacheOffloadDir;
    std::optional<double> kvCacheOffloadSsdCapacityGb;
    std::optional<double> kvCacheOffloadDramCapacityGb;
    std::optional<std::string> kvCacheOffloadReuseSsdCache;
    std::optional<std::string> kvCacheOffloadWritePolicy;
    std::optional<std::string> kvCacheOffloadPluginConfig;
    std::optional<std::string> kvCacheOffloadPluginPath;
    std::optional<std::string> kvCacheOffloadPluginProvider;
    std::optional<uint32_t> kvCacheOffloadPluginTimeoutMs;
    std::optional<std::string> kvCacheOffloadPluginDebugLogPath;
    bool hasKvCacheOffloadPlugin() const {
        return kvCacheOffloadPluginConfig.has_value() ||
               kvCacheOffloadPluginPath.has_value() ||
               kvCacheOffloadPluginProvider.has_value() ||
               kvCacheOffloadPluginTimeoutMs.has_value() ||
               kvCacheOffloadPluginDebugLogPath.has_value();
    }
    bool hasKvCacheOffload() const {
        return kvCacheOffloadDir.has_value() ||
               kvCacheOffloadSsdCapacityGb.has_value() ||
               kvCacheOffloadDramCapacityGb.has_value() ||
               kvCacheOffloadReuseSsdCache.has_value() ||
               kvCacheOffloadWritePolicy.has_value() ||
               hasKvCacheOffloadPlugin();
    }
};

struct EmbeddingsGraphSettingsImpl {
    std::string normalize = "true";
    std::string truncate = "false";
    std::optional<std::string> pooling;
    std::optional<uint32_t> maxLength;
    std::optional<uint32_t> maxBatchSize;
};

struct TextToSpeechGraphSettingsImpl {
    uint32_t unused = 1;  // placeholder for future graph-level settings
};

struct SpeechToTextGraphSettingsImpl {
    uint32_t unused = 1;  // will be added
};

struct RerankGraphSettingsImpl {
    uint64_t maxAllowedChunks = 10000;
};

enum class LoraSourceType {
    HF_REPO,
    DIRECT_URL,
    LOCAL_FILE
};

struct LoraAdapterSettings {
    std::string alias;
    std::string sourceLora;                      // HF repo, direct URL, or local file path
    std::optional<std::string> safetensorsFile;  // user-specified filename (via @filename, extracted from URL/path)
    LoraSourceType sourceType = LoraSourceType::HF_REPO;
    std::optional<float> alpha;
    std::optional<std::string> resolvedSafetensorsFile;  // auto-resolved by HF API during pull

    // Returns the effective filename: user-specified takes priority over auto-resolved.
    const std::optional<std::string>& effectiveSafetensorsFile() const {
        return safetensorsFile.has_value() ? safetensorsFile : resolvedSafetensorsFile;
    }
};

struct CompositeLoraComponent {
    std::string adapterAlias;  // references a LoraAdapterSettings alias
    float alpha = 1.0f;
};

struct CompositeLoraSettings {
    std::string alias;
    std::vector<CompositeLoraComponent> components;
};

struct ImageGenerationGraphSettingsImpl {
    std::string resolution = "";
    std::string maxResolution = "";
    std::string defaultResolution = "";
    std::optional<uint32_t> numImagesPerPrompt;
    std::optional<float> guidanceScale;
    std::optional<uint32_t> maxNumberImagesPerPrompt;
    std::optional<uint32_t> defaultNumInferenceSteps;
    std::optional<uint32_t> maxNumInferenceSteps;
    std::vector<LoraAdapterSettings> loraAdapters;
    std::vector<CompositeLoraSettings> compositeLoraAdapters;
};

struct ExportSettings {
    std::string modelName = "";
    std::string modelPath = "./";
    std::string targetDevice;
    std::optional<uint32_t> restWorkers;
    std::optional<std::string> extraQuantizationParams;
    std::optional<std::string> vocoder;
    std::string modelType = "speecht5";  // text2speech only: "speecht5" or "kokoro"
    std::string precision = "int8";
    PluginConfigSettingsImpl pluginConfig;
};

struct HFSettingsImpl {
    ExportSettings exportSettings;
    std::string sourceModel = "";
    std::optional<std::string> ggufFilename;
    std::string downloadPath = "";
    std::optional<std::string> sourceLoras;
    bool overwriteModels = false;
    ModelDownlaodType downloadType = GIT_CLONE_DOWNLOAD;
    GraphExportType task = UNKNOWN_GRAPH;
    std::variant<TextGenGraphSettingsImpl, RerankGraphSettingsImpl, EmbeddingsGraphSettingsImpl, TextToSpeechGraphSettingsImpl, SpeechToTextGraphSettingsImpl, ImageGenerationGraphSettingsImpl> graphSettings;
};

constexpr uint64_t OVMS_DEFAULT_MAX_IMAGE_DECODE_PIXELS = 67108864;
constexpr uint64_t OVMS_DEFAULT_MAX_ENCODED_VIDEO_FILE_SIZE_BYTES = 268435456;
constexpr uint64_t OVMS_DEFAULT_MAX_VIDEO_DECODE_PIXELS = 134217728;

struct ServerSettingsImpl {
    uint32_t grpcPort = 0;
    uint32_t restPort = 0;
    uint32_t grpcWorkers = 1;
    std::string grpcBindAddress = "0.0.0.0";
    std::optional<uint32_t> restWorkers;
    std::optional<uint32_t> grpcMaxThreads;
    std::string restBindAddress = "0.0.0.0";
    bool metricsEnabled = false;
    std::string metricsList;
    std::string cpuExtensionLibraryPath;
    std::optional<std::string> allowedLocalMediaPath;
    std::optional<std::vector<std::string>> allowedMediaDomains;
    std::string logLevel = "INFO";
    std::string logPath;
    bool verboseResponse = false;
    bool allowCredentials = false;
    uint64_t maxImageDecodePixels = OVMS_DEFAULT_MAX_IMAGE_DECODE_PIXELS;
    uint64_t maxEncodedVideoFileSizeBytes = OVMS_DEFAULT_MAX_ENCODED_VIDEO_FILE_SIZE_BYTES;
    uint64_t maxVideoDecodePixels = OVMS_DEFAULT_MAX_VIDEO_DECODE_PIXELS;
    // When false, images whose decoded size cannot be estimated are rejected; when true they are decoded anyway.
    bool allowUnestimatableImageFormats = false;
    std::string allowedOrigins{"*"};
    std::string allowedMethods{"*"};
    std::string allowedHeaders{"*"};
    std::string apiKey;
    std::string priorityApiKey;
#ifdef MTR_ENABLED
    std::string tracePath;
#endif
    std::optional<size_t> grpcMemoryQuota;
    std::optional<size_t> jsonMaxComplexity;
    std::string grpcChannelArguments;
    uint32_t filesystemPollWaitMilliseconds = 1000;
    uint32_t memoryTrimmingIntervalSeconds = 300;
    uint32_t idleUnloadTimeoutSeconds = 0;
    std::string cacheDir;
    bool startedWithCLI = false;
    ConfigExportType exportConfigType = UNKNOWN_MODEL;
    HFSettingsImpl hfSettings;
    OvmsServerMode serverMode = SERVING_MODELS_MODE;
    // Populated once by Server::startModules when serverMode == IN_MEMORY_GRAPH_MODE
    // (task inferred, --model_path given, no HF download). Consumers (ModelManager,
    // MediapipeGraphDefinition, MediapipeGraphConfig) read this instead of taking a
    // dependency on //src/graph_export. Not mutated after startup, so no locking needed.
    std::optional<std::string> inMemoryGraphPbtxt;
};

struct ModelsSettingsImpl {
    std::string modelName;
    std::string modelPath;
    std::string batchSize;
    std::string shape;
    std::string layout;
    std::optional<std::string> mean;
    std::optional<std::string> scale;
    std::optional<std::string> colorFormat;
    std::optional<std::string> precision;
    std::optional<bool> disableInputCountValidation;
    std::string modelVersionPolicy;
    uint32_t nireq = 0;
    std::string targetDevice;
    std::string pluginConfig;
    std::optional<std::string> groupName;
    std::vector<std::string> userSetSingleModelArguments;

    std::string configPath;
};

}  // namespace ovms
