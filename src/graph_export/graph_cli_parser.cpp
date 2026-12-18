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
#include "graph_cli_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../capi_frontend/server_settings.hpp"
#include "../llm/io_processing/parser_config_validation.hpp"
#include "../ovms_exit_codes.hpp"
#include "../stringutils.hpp"
#include "src/status.hpp"

namespace ovms {

TextGenGraphSettingsImpl& GraphCLIParser::defaultGraphSettings() {
    static TextGenGraphSettingsImpl instance;
    return instance;
}

void GraphCLIParser::createOptions() {
    this->options = std::make_unique<cxxopts::Options>("ovms --pull --task text_generation [OPTIONS...]\n  ovms --configure --model_path <MODEL_PATH> --task text_generation [OPTIONS...]", "--task text_generation options");
    options->allow_unrecognised_options();

    // clang-format off
    options->add_options("text generation")
        ("max_num_seqs",
            "The maximum number of sequences that can be processed together. Default 256.",
            cxxopts::value<uint32_t>()->default_value("256"),
            "MAX_NUM_SEQS")
        ("pipeline_type",
            "Type of the pipeline to be used: Choices LM, LM_CB, VLM, VLM_CB, AUTO. AUTO is used by default.",
            cxxopts::value<std::string>(),
            "PIPELINE_TYPE")
        ("enable_prefix_caching",
            "This algorithm is used to cache the prompt tokens.",
            cxxopts::value<std::string>()->default_value("true"),
            "ENABLE_PREFIX_CACHING")
        ("max_num_batched_tokens",
            "empty or integer. The maximum number of tokens that can be batched together.",
            cxxopts::value<uint32_t>(),
            "MAX_NUM_BATCHED_TOKENS")
        ("cache_size",
            "KV cache size in GB, default is 0 which mean dynamic allocation.",
            cxxopts::value<uint32_t>()->default_value("0"),
            "CACHE_SIZE")
        ("draft_source_model",
            "HF model name or path to the local folder with PyTorch or OpenVINO draft model.",
            cxxopts::value<std::string>(),
            "DRAFT_SOURCE_MODEL")
        ("draft_model_path",
            "Absolute path to an already-exported OpenVINO draft model directory (use instead of --draft_source_model for local models).",
            cxxopts::value<std::string>(),
            "DRAFT_MODEL_PATH")
        ("draft_device",
            "Device to run the draft model on. Defaults to the same device as the main model.",
            cxxopts::value<std::string>(),
            "DRAFT_DEVICE")
        ("draft_eagle3_mode",
            "[Deprecated] Draft model strategy is now auto-detected from model artifacts; this flag is accepted but ignored.",
            cxxopts::value<bool>()->default_value("false")->implicit_value("true"),
            "DRAFT_EAGLE3_MODE")
        ("dynamic_split_fuse",
            "Dynamic split fuse algorithm enabled. Default true.",
            cxxopts::value<std::string>()->default_value("true"),
            "DYNAMIC_SPLIT_FUSE")
        ("reasoning_parser",
            "Reasoning parser",
            cxxopts::value<std::string>(),
            "REASONING_PARSER")
        ("tool_parser",
            "Tool parser",
            cxxopts::value<std::string>(),
            "TOOL_PARSER")
        ("chat_template_engine",
            "Chat template engine: jinja or minja. Defaults to jinja when Python is available.",
            cxxopts::value<std::string>(),
            "CHAT_TEMPLATE_ENGINE")
        ("enable_tool_guided_generation",
            "Enables enforcing tool schema during generation. Requires setting tool parser. Default: false.",
            cxxopts::value<std::string>()->default_value("false"),
            "ENABLE_TOOL_GUIDED_GENERATION")
        ("cache_interval_multiplier",
            "Multiplier for the KV cache block interval. Controls the granularity of cache allocation. Default: unset.",
            cxxopts::value<uint64_t>(),
            "CACHE_INTERVAL_MULTIPLIER")
        ("priority_scheduling_preemption_mode",
            "Priority scheduling preemption mode: KEEP or KEEP_IF_POSSIBLE.",
            cxxopts::value<std::string>(),
            "PRIORITY_SCHEDULING_PREEMPTION_MODE")
        ("priority_scheduling_preemption_threshold",
            "Minimum priority difference that permits KV cache preemption. Must be at least 1.",
            cxxopts::value<int64_t>(),
            "PRIORITY_SCHEDULING_PREEMPTION_THRESHOLD")
        ("priority_scheduling_max_lower_priority_tokens_per_step",
            "Maximum lower-priority tokens scheduled together with the highest active priority.",
            cxxopts::value<uint64_t>(),
            "PRIORITY_SCHEDULING_MAX_LOWER_PRIORITY_TOKENS_PER_STEP")
        ("share_in_flight_prefix",
            "Share a prompt prefix computed concurrently by multiple requests. Default false.",
            cxxopts::value<std::string>()->default_value("false"),
            "SHARE_IN_FLIGHT_PREFIX")
        ("linear_attention_checkpoint_mode",
            "Linear-attention checkpoint placement: INTERVAL or MESSAGE_BOUNDARY. MESSAGE_BOUNDARY requires prefix caching.",
            cxxopts::value<std::string>(),
            "LINEAR_ATTENTION_CHECKPOINT_MODE")
        ("input_video_fps",
            "Sampling rate for encoded video inputs. Must be greater than zero. Default: unset (frames are retained up to input_video_max_frames).",
            cxxopts::value<float>(),
            "INPUT_VIDEO_FPS")
        ("input_video_max_frames",
            "Maximum number of frames retained from one encoded video or supplied in a frame array. Must be greater than zero. Default: 32.",
            cxxopts::value<uint32_t>(),
            "INPUT_VIDEO_MAX_FRAMES")
        ("kv_cache_offload_dir",
            "Directory for the SSD tier of KV cache offload; created if missing. Relative paths are resolved against the graph directory. Required when kv_cache_offload_ssd_capacity_gb is greater than 0.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_DIR")
        ("kv_cache_offload_ssd_capacity_gb",
            "Capacity of the SSD tier of KV cache offload in GB; fractions are allowed. Setting any kv_cache_offload_ option enables KV cache offload, which requires prefix caching.",
            cxxopts::value<double>(),
            "KV_CACHE_OFFLOAD_SSD_CAPACITY_GB")
        ("kv_cache_offload_dram_capacity_gb",
            "Capacity of the DRAM tier of KV cache offload in GB; fractions are allowed.",
            cxxopts::value<double>(),
            "KV_CACHE_OFFLOAD_DRAM_CAPACITY_GB")
        ("kv_cache_offload_reuse_ssd_cache",
            "Reuse KV cache blocks stored in kv_cache_offload_dir by a previous run. Default: true.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_REUSE_SSD_CACHE")
        ("kv_cache_offload_write_policy",
            "When KV cache blocks are offloaded: on_evict or write_through. Default: on_evict.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_WRITE_POLICY")
        ("kv_cache_offload_plugin_config",
            "EXPERIMENTAL, may move to a server-wide setting. JSON object with KV cache store plugin settings: library_path, provider_name, debug_log_path, timeout_ms, properties. Keys must not repeat the kv_cache_offload_plugin_ options.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_PLUGIN_CONFIG")
        ("kv_cache_offload_plugin_path",
            "EXPERIMENTAL. Path to the KV cache store plugin library; loading it runs its native code in the server. Relative paths are resolved against the graph directory.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_PLUGIN_PATH")
        ("kv_cache_offload_plugin_provider",
            "EXPERIMENTAL. Provider to select from the KV cache store plugin. Default: the first provider of the plugin.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_PLUGIN_PROVIDER")
        ("kv_cache_offload_plugin_timeout_ms",
            "EXPERIMENTAL. Longest wait for one batch of the KV cache store plugin in milliseconds. Default: 10000.",
            cxxopts::value<uint32_t>(),
            "KV_CACHE_OFFLOAD_PLUGIN_TIMEOUT_MS")
        ("kv_cache_offload_plugin_debug_log_path",
            "EXPERIMENTAL. Directory for the debug logs of the KV cache store plugin. Relative paths are resolved against the graph directory.",
            cxxopts::value<std::string>(),
            "KV_CACHE_OFFLOAD_PLUGIN_DEBUG_LOG_PATH");

    options->add_options("plugin config")
        ("offload_moe_ratio",
            "Percentage of MoE expert weights to offload to disk, from 0 to 100.",
            cxxopts::value<std::string>(),
            "OFFLOAD_MOE_RATIO")
        ("max_prompt_len",
            "Sets NPU specific property for maximum number of tokens in the prompt.",
            cxxopts::value<uint32_t>(),
            "MAX_PROMPT_LEN")
        ("kv_cache_precision",
            "u8 or empty (model default). Reduced kv cache precision to u8 lowers the cache size consumption.",
            cxxopts::value<std::string>()->default_value(""),
            "KV_CACHE_PRECISION")
        ("model_distribution_policy",
            "TENSOR_PARALLEL, PIPELINE_PARALLEL or empty (model default). Sets model distribution policy for inference with multiple sockets/devices.",
            cxxopts::value<std::string>(),
            "MODEL_DISTRIBUTION_POLICY");
}

void GraphCLIParser::printHelp() {
    if (!this->options) {
        this->createOptions();
    }
    std::cout << options->help({"text generation", "plugin config"}) << std::endl;
}

std::vector<std::string> GraphCLIParser::parse(const std::vector<std::string>& unmatchedOptions) {
    if (!this->options) {
        this->createOptions();
    }
    std::vector<const char*> cStrArray;
    cStrArray.reserve(unmatchedOptions.size() + 1);
    cStrArray.push_back("ovms graph");
    std::transform(unmatchedOptions.begin(), unmatchedOptions.end(), std::back_inserter(cStrArray), [](const std::string& str) { return str.c_str(); });
    const char* const* args = cStrArray.data();
    result = std::make_unique<cxxopts::ParseResult>(options->parse(cStrArray.size(), args));

    return  result->unmatched();
}

void GraphCLIParser::prepare(OvmsServerMode serverMode, HFSettingsImpl& hfSettings, const std::string& modelName) {
    TextGenGraphSettingsImpl graphSettings = GraphCLIParser::defaultGraphSettings();
    hfSettings.exportSettings.targetDevice = hfSettings.exportSettings.targetDevice;
    // Deduct model name
    if (modelName != "") {
        hfSettings.exportSettings.modelName = modelName;
    } else {
        hfSettings.exportSettings.modelName = hfSettings.sourceModel;
    }

    if (nullptr == result) {
        // Pull with default arguments - no arguments from user
        if (serverMode != HF_PULL_MODE && serverMode != HF_PULL_AND_START_MODE && serverMode != CONFIGURE_MODE) {
            throw std::logic_error("Tried to prepare server and model settings without graph parse result");
        }
    } else {
        graphSettings.maxNumSeqs = result->operator[]("max_num_seqs").as<uint32_t>();
        graphSettings.enablePrefixCaching = result->operator[]("enable_prefix_caching").as<std::string>();
        if (graphSettings.enablePrefixCaching == "true" && hfSettings.exportSettings.targetDevice == "NPU") {
            hfSettings.exportSettings.pluginConfig.useNpuPrefixCaching = true;
        }
        graphSettings.cacheSize = result->operator[]("cache_size").as<uint32_t>();
        graphSettings.dynamicSplitFuse = result->operator[]("dynamic_split_fuse").as<std::string>();
        if (result->count("draft_source_model")) {
            graphSettings.draftModelDirName = result->operator[]("draft_source_model").as<std::string>();
        }
        if (result->count("draft_model_path")) {
            if (result->count("draft_source_model"))
                throw std::invalid_argument("--draft_model_path and --draft_source_model are mutually exclusive");
            graphSettings.draftModelPath = result->operator[]("draft_model_path").as<std::string>();
        }
        if (result->count("draft_device")) {
            graphSettings.draftDevice = result->operator[]("draft_device").as<std::string>();
        }
        if (result->count("draft_eagle3_mode") && result->operator[]("draft_eagle3_mode").as<bool>()) {
            std::cerr << "[WARNING] --draft_eagle3_mode is deprecated; draft model strategy is now auto-detected from model artifacts and this flag has no effect." << std::endl;
        }
        if (result->count("pipeline_type")) {
            graphSettings.pipelineType = result->operator[]("pipeline_type").as<std::string>();
        }
        if (result->count("max_num_batched_tokens")) {
            graphSettings.maxNumBatchedTokens = result->operator[]("max_num_batched_tokens").as<uint32_t>();
        }

        if (result->count("reasoning_parser")) {
            graphSettings.reasoningParser = result->operator[]("reasoning_parser").as<std::string>();
            if (!graphSettings.reasoningParser.value().empty() && !isSupportedReasoningParserName(graphSettings.reasoningParser.value())) {
                throw std::invalid_argument("Unsupported reasoning_parser: \"" + graphSettings.reasoningParser.value() +
                                            "\". Supported reasoning parsers are: " + getSupportedReasoningParserNamesAsString());
            }
        }
        if (result->count("tool_parser")) {
            graphSettings.toolParser = result->operator[]("tool_parser").as<std::string>();
            if (!graphSettings.toolParser.value().empty() && !isSupportedToolParserName(graphSettings.toolParser.value())) {
                throw std::invalid_argument("Unsupported tool_parser: \"" + graphSettings.toolParser.value() +
                                            "\". Supported tool parsers are: " + getSupportedToolParserNamesAsString());
            }
        }
        if (result->count("chat_template_engine")) {
            std::string engine = result->operator[]("chat_template_engine").as<std::string>();
            std::transform(engine.begin(), engine.end(), engine.begin(), [](unsigned char ch) { return std::toupper(ch); });
            if (engine != "JINJA" && engine != "MINJA") {
                throw std::invalid_argument("Unsupported chat template engine: \"" + engine + "\". Supported engines are: jinja, minja");
            }
            graphSettings.chatTemplateEngine = std::move(engine);
        }
        graphSettings.enableToolGuidedGeneration = result->operator[]("enable_tool_guided_generation").as<std::string>();
        if (result->count("cache_interval_multiplier")) {
            graphSettings.cacheIntervalMultiplier = result->operator[]("cache_interval_multiplier").as<uint64_t>();
        }
        if (result->count("priority_scheduling_preemption_mode")) {
            std::string mode = result->operator[]("priority_scheduling_preemption_mode").as<std::string>();
            std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char ch) { return std::toupper(ch); });
            if (mode != "KEEP" && mode != "KEEP_IF_POSSIBLE") {
                throw std::invalid_argument("Unsupported priority scheduling preemption mode: \"" + mode + "\". Supported modes are KEEP, KEEP_IF_POSSIBLE");
            }
            graphSettings.prioritySchedulingPreemptionMode = std::move(mode);
        }
        if (result->count("priority_scheduling_preemption_threshold")) {
            const int64_t threshold = result->operator[]("priority_scheduling_preemption_threshold").as<int64_t>();
            if (threshold < 1) {
                throw std::invalid_argument("priority_scheduling_preemption_threshold must be at least 1");
            }
            graphSettings.prioritySchedulingPreemptionThreshold = threshold;
        }
        if (result->count("priority_scheduling_max_lower_priority_tokens_per_step")) {
            graphSettings.prioritySchedulingMaxLowerPriorityTokensPerStep = result->operator[]("priority_scheduling_max_lower_priority_tokens_per_step").as<uint64_t>();
        }
        graphSettings.shareInFlightPrefix = result->operator[]("share_in_flight_prefix").as<std::string>();
        if (graphSettings.shareInFlightPrefix != "true" && graphSettings.shareInFlightPrefix != "false") {
            throw std::invalid_argument("share_in_flight_prefix must be true or false");
        }
        if (graphSettings.shareInFlightPrefix == "true" && graphSettings.enablePrefixCaching != "true") {
            throw std::invalid_argument("share_in_flight_prefix requires enable_prefix_caching=true");
        }
        if (result->count("linear_attention_checkpoint_mode")) {
            std::string mode = result->operator[]("linear_attention_checkpoint_mode").as<std::string>();
            std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char ch) { return std::toupper(ch); });
            if (mode != "INTERVAL" && mode != "MESSAGE_BOUNDARY") {
                throw std::invalid_argument("Unsupported linear attention checkpoint mode: \"" + mode + "\". Supported modes are INTERVAL, MESSAGE_BOUNDARY");
            }
            if (mode == "MESSAGE_BOUNDARY" && graphSettings.enablePrefixCaching != "true") {
                throw std::invalid_argument("MESSAGE_BOUNDARY linear attention checkpoints require enable_prefix_caching=true");
            }
            graphSettings.linearAttentionCheckpointMode = std::move(mode);
        }
        if (result->count("input_video_fps")) {
            const float fps = result->operator[]("input_video_fps").as<float>();
            if (!std::isfinite(fps) || fps <= 0.0F) {
                throw std::invalid_argument("input_video_fps must be finite and greater than zero");
            }
            graphSettings.inputVideoFps = fps;
        }
        if (result->count("input_video_max_frames")) {
            const uint32_t maxFrames = result->operator[]("input_video_max_frames").as<uint32_t>();
            if (maxFrames == 0) {
                throw std::invalid_argument("input_video_max_frames must be greater than zero");
            }
            graphSettings.inputVideoMaxFrames = maxFrames;
        }
        if (result->count("kv_cache_offload_dir")) {
            graphSettings.kvCacheOffloadDir = result->operator[]("kv_cache_offload_dir").as<std::string>();
        }
        if (result->count("kv_cache_offload_ssd_capacity_gb")) {
            graphSettings.kvCacheOffloadSsdCapacityGb = result->operator[]("kv_cache_offload_ssd_capacity_gb").as<double>();
        }
        if (result->count("kv_cache_offload_dram_capacity_gb")) {
            graphSettings.kvCacheOffloadDramCapacityGb = result->operator[]("kv_cache_offload_dram_capacity_gb").as<double>();
        }
        if (result->count("kv_cache_offload_reuse_ssd_cache")) {
            graphSettings.kvCacheOffloadReuseSsdCache = result->operator[]("kv_cache_offload_reuse_ssd_cache").as<std::string>();
        }
        if (result->count("kv_cache_offload_write_policy")) {
            std::string policy = result->operator[]("kv_cache_offload_write_policy").as<std::string>();
            std::transform(policy.begin(), policy.end(), policy.begin(), [](unsigned char ch) { return std::toupper(ch); });
            if (policy != "ON_EVICT" && policy != "WRITE_THROUGH") {
                throw std::invalid_argument("Unsupported kv_cache_offload_write_policy: \"" + policy + "\". Supported policies are: on_evict, write_through");
            }
            graphSettings.kvCacheOffloadWritePolicy = std::move(policy);
        }
        if (result->count("kv_cache_offload_plugin_config")) {
            graphSettings.kvCacheOffloadPluginConfig = result->operator[]("kv_cache_offload_plugin_config").as<std::string>();
        }
        if (result->count("kv_cache_offload_plugin_path")) {
            graphSettings.kvCacheOffloadPluginPath = result->operator[]("kv_cache_offload_plugin_path").as<std::string>();
        }
        if (result->count("kv_cache_offload_plugin_provider")) {
            graphSettings.kvCacheOffloadPluginProvider = result->operator[]("kv_cache_offload_plugin_provider").as<std::string>();
        }
        if (result->count("kv_cache_offload_plugin_timeout_ms")) {
            const uint32_t timeoutMs = result->operator[]("kv_cache_offload_plugin_timeout_ms").as<uint32_t>();
            if (timeoutMs == 0) {
                throw std::invalid_argument("kv_cache_offload_plugin_timeout_ms must be greater than zero");
            }
            graphSettings.kvCacheOffloadPluginTimeoutMs = timeoutMs;
        }
        if (result->count("kv_cache_offload_plugin_debug_log_path")) {
            graphSettings.kvCacheOffloadPluginDebugLogPath = result->operator[]("kv_cache_offload_plugin_debug_log_path").as<std::string>();
        }

        // Plugin configuration
        if (result->count("offload_moe_ratio")) {
            const std::string ratio = result->operator[]("offload_moe_ratio").as<std::string>();
            if (!isValidOffloadMoeRatio(ratio)) {
                throw std::invalid_argument("offload_moe_ratio must be between 0 and 100");
            }
            graphSettings.offloadMoeRatio = ratio;
        }
        if (result->count("max_prompt_len")) {
            hfSettings.exportSettings.pluginConfig.maxPromptLength = result->operator[]("max_prompt_len").as<uint32_t>();
        }
        if (result->count("model_distribution_policy")) {
            hfSettings.exportSettings.pluginConfig.modelDistributionPolicy = result->operator[]("model_distribution_policy").as<std::string>();
        }
        if (result->count("kv_cache_precision")) {
            hfSettings.exportSettings.pluginConfig.kvCachePrecision = result->operator[]("kv_cache_precision").as<std::string>();
        }
    }

    hfSettings.graphSettings = std::move(graphSettings);
}

}  // namespace ovms
