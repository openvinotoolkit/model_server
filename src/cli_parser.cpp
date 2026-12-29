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
#include "cli_parser.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <variant>

#include "capi_frontend/server_settings.hpp"
#include "default_task.hpp"
#include "logging.hpp"
#include "graph_export/graph_cli_parser.hpp"
#include "graph_export/rerank_graph_cli_parser.hpp"
#include "graph_export/embeddings_graph_cli_parser.hpp"
#include "graph_export/t2s_graph_cli_parser.hpp"
#include "graph_export/s2t_graph_cli_parser.hpp"
#include "graph_export/image_generation_graph_cli_parser.hpp"
#include "ovms_exit_codes.hpp"
#include "filesystem/filesystem.hpp"
#include "filesystem/localfilesystem.hpp"
#include "ov_version.hpp"
#include "version.hpp"

namespace ovms {

constexpr const char* CONFIG_MANAGEMENT_HELP_GROUP{"config management"};
constexpr const char* API_KEY_ENV_VAR{"API_KEY"};
constexpr const char* MODEL_CONFIG_FILENAME{"config.json"};
constexpr const char* MODEL_INDEX_FILENAME{"model_index.json"};

std::string getConfigPath(const std::string& configPath) {
    bool isDir = false;
    auto status = LocalFileSystem::isDir(configPath, &isDir);
    if (!status.ok()) {
        throw std::logic_error("Invalid path for the config: " + configPath);
    }
    if (isDir) {
        return FileSystem::joinPath({configPath, "config.json"});
    }
    return configPath;
}

std::string CLIParser::getEffectiveTaskParameter() const {
    if (result->count("task")) {
        return result->operator[]("task").as<std::string>();
    }
    if (inferredTaskParameter.has_value()) {
        return inferredTaskParameter.value();
    }
    throw std::logic_error("Could not infer model task - specify --task value explicitly");
}

std::variant<bool, std::pair<int, std::string>> CLIParser::parse(int argc, const char* const* argv) {
    std::stringstream ss;
    try {
        options = std::make_unique<cxxopts::Options>(argv[0], "OpenVINO Model Server");
        auto configOptions = std::make_unique<cxxopts::Options>("ovms --add_to_config --config_path <CONFIG_PATH> --model_name <MODEL_NAME> --model_repository_path <MODEL_REPO_PATH> \n  ovms --add_to_config --config_path <CONFIG_PATH> --model_path <MODEL_PATH> --model_name <MODEL_NAME> --group_name <GROUP> \n  ovms --remove_from_config --config_path <CONFIG_PATH> --model_name <MODEL_NAME>", "config management commands:");
        // Adding this option to parse unrecognised options in another parser
        options->allow_unrecognised_options();

        // clang-format off
        options->add_options()
            ("h, help",
                "Show this help message and exit")
            ("version",
                "Show binary version")
            ("port",
                "gRPC server port",
                cxxopts::value<uint32_t>()->default_value("0"),
                "PORT")
            ("grpc_bind_address",
                "Network interface address to bind to for the gRPC API",
                cxxopts::value<std::string>()->default_value("0.0.0.0"),
                "GRPC_BIND_ADDRESS")
            ("rest_port",
                "REST server port, the REST server will not be started if rest_port is blank or set to 0",
                cxxopts::value<uint32_t>()->default_value("0"),
                "REST_PORT")
            ("rest_bind_address",
                "Network interface address to bind to for the REST API",
                cxxopts::value<std::string>()->default_value("0.0.0.0"),
                "REST_BIND_ADDRESS")
            ("grpc_workers",
                "Number of gRPC servers. Default 1. Increase for multi client, high throughput scenarios",
                cxxopts::value<uint32_t>()->default_value("1"),
                "GRPC_WORKERS")
            ("grpc_max_threads",
                "Maximum number of threads which can be used by the gRPC server. Default value depends on number of CPUs.",
                cxxopts::value<uint32_t>(),
                "GRPC_MAX_THREADS")
            ("grpc_memory_quota",
                "GRPC server buffer memory quota. Default value set to 2147483648 (2GB).",
                cxxopts::value<size_t>(),
                "GRPC_MEMORY_QUOTA")
            ("json_max_complexity",
                "Maximum JSON SAX event count allowed before request parsing is rejected. Default value is 134217728.",
                cxxopts::value<size_t>(),
                "JSON_MAX_COMPLEXITY")
            ("rest_workers",
                "Number of worker threads in REST server - has no effect if rest_port is not set. Default value depends on number of CPUs. ",
                cxxopts::value<uint32_t>(),
                "REST_WORKERS")
            ("log_level",
                "serving log level - one of TRACE, DEBUG, INFO, WARNING, ERROR",
                cxxopts::value<std::string>()->default_value("INFO"), "LOG_LEVEL")
            ("log_path",
                "Optional path to the log file",
                cxxopts::value<std::string>(), "LOG_PATH")
            ("verbose_response",
                "When enabled, responses include an extra "
                "\"__verbose\" object with additional debug information.",
                cxxopts::value<bool>()->default_value("false"),
                "VERBOSE_RESPONSE")
#ifdef MTR_ENABLED
            ("trace_path",
                "Path to the trace file",
                cxxopts::value<std::string>(), "TRACE_PATH")
#endif
            ("grpc_channel_arguments",
                "A comma separated list of arguments to be passed to the gRPC server. (e.g. grpc.max_connection_age_ms=2000)",
                cxxopts::value<std::string>(), "GRPC_CHANNEL_ARGUMENTS")
            ("file_system_poll_wait_seconds",
                "Time interval between config and model versions changes detection. Default is 1. Zero or negative value disables changes monitoring.",
                cxxopts::value<uint32_t>()->default_value("1"),
                "FILE_SYSTEM_POLL_WAIT_SECONDS")
            ("memory_trimming_interval_seconds",
                "Time interval between memory trimming cycles. Default is 300.",
                cxxopts::value<uint32_t>()->default_value("300"),
                "MEMORY_TRIMMING_INTERVAL_SECONDS")
            ("idle_unload_timeout_seconds",
                "Idle timeout in seconds for model group unloading. When > 0, models not in the 'permanent' group are loaded on demand and unloaded after this idle period. Only effective with config.json multi-model setup. Default is 0 (disabled).",
                cxxopts::value<uint32_t>()->default_value("0"),
                "IDLE_UNLOAD_TIMEOUT_SECONDS")
            ("cache_dir",
                "Overrides model cache directory. By default cache files are saved into"
#ifdef __linux__
                 "/opt/cache"
#elif _WIN32
                 "c:\\Intel\\openvino_cache"
#endif
                 " if the directory is present. When enabled, first model load will produce cache files.",
                cxxopts::value<std::string>(),
                "CACHE_DIR")
            ("metrics_enable",
                "Flag enabling metrics endpoint on rest_port.",
                cxxopts::value<bool>()->default_value("false"),
                "METRICS")
            ("metrics_list",
                "Comma separated list of metrics. If unset, only default metrics will be enabled. Default metrics: ovms_requests_success, ovms_requests_fail, ovms_request_time_us, ovms_streams, ovms_inference_time_us, ovms_wait_for_infer_req_time_us. When set, only the listed metrics will be enabled. Optional metrics: ovms_infer_req_queue_size, ovms_infer_req_active.",
                cxxopts::value<std::string>()->default_value(""),
                "METRICS_LIST")
            ("cpu_extension",
                "A path to shared library containing custom CPU layer implementation. Default: empty.",
                cxxopts::value<std::string>()->default_value(""),
                "CPU_EXTENSION")
            ("allowed_media_domains",
                "Comma separated list of media domains from which URLs can be used as input for LLMs. Set to \"all\" to disable this restriction.",
                cxxopts::value<std::vector<std::string>>(),
                "ALLOWED_MEDIA_DOMAINS")
            ("allowed_local_media_path",
                "Path to directory that contains multimedia files that can be used as input for LLMs.",
                cxxopts::value<std::string>(),
                "ALLOWED_LOCAL_MEDIA_PATH")
            ("max_image_decode_pixels",
                    "Maximum total number of decoded input-image pixels (the sum of width x height across all images in a request). "
                    "Images that would make the request exceed this limit are rejected before decoding, guarding against decompression-bomb inputs. "
                "Default matches OpenCV's OPENCV_IO_MAX_IMAGE_PIXELS. Note: this does not change OpenCV's own internal limit, "
                "which is controlled separately by the OPENCV_IO_MAX_IMAGE_PIXELS environment variable read at startup.",
                cxxopts::value<uint64_t>()->default_value(std::to_string(OVMS_DEFAULT_MAX_IMAGE_DECODE_PIXELS)),
                "MAX_IMAGE_DECODE_PIXELS")
            ("max_encoded_video_file_size_bytes",
                "Maximum size in bytes of an encoded H.264/AVC MP4 source accepted for decoding, including downloaded remote sources.",
                cxxopts::value<uint64_t>()->default_value(std::to_string(OVMS_DEFAULT_MAX_ENCODED_VIDEO_FILE_SIZE_BYTES)),
                "MAX_ENCODED_VIDEO_FILE_SIZE_BYTES")
            ("max_video_decode_pixels",
                "Maximum total number of decoded video pixels (the sum of width x height across encoded-video frames in a request).",
                cxxopts::value<uint64_t>()->default_value(std::to_string(OVMS_DEFAULT_MAX_VIDEO_DECODE_PIXELS)),
                "MAX_VIDEO_DECODE_PIXELS")
            ("allow_unestimatable_image_formats",
                "Flag allowing input images whose decoded size cannot be estimated (formats OVMS cannot inspect the header of) "
                "to be decoded anyway. Disabled by default, so such images are rejected. Enable only if you must accept formats "
                "OVMS cannot pre-validate.",
                cxxopts::value<bool>()->default_value("false"),
                "ALLOW_UNESTIMATABLE_IMAGE_FORMATS")
            ("allow_credentials",
                "Flag enabling credentials on the API.",
                cxxopts::value<bool>()->default_value("false"),
                "ALLOW_CREDENTIALS")
            ("allowed_origins",
                "Comma separated list of origins that are allowed to access the API. Default: *.",
                cxxopts::value<std::string>()->default_value("*"),
                "ALLOWED_ORIGINS")
            ("allowed_methods",
                "Comma separated list of methods that are allowed to access the API. Default: *.",
                cxxopts::value<std::string>()->default_value("*"),
                "ALLOWED_METHODS")
            ("allowed_headers",
                "Comma separated list of headers that are allowed to access the API. Default: *.",
                cxxopts::value<std::string>()->default_value("*"),
                "ALLOWED_HEADERS")
            ("api_key_file",
                "path to the text file containing API key for authentication for generative endpoints. If not set, authentication is disabled.",
                cxxopts::value<std::string>()->default_value(""),
                "API_KEY");

        options->add_options("multi model")
            ("config_path",
                "Absolute path to json configuration file",
                cxxopts::value<std::string>(), "CONFIG_PATH");

        options->add_options(CONFIG_MANAGEMENT_HELP_GROUP)
            ("list_models",
                "Directive to show available servables in models repository",
                cxxopts::value<bool>()->default_value("false"),
                "LIST_MODELS")
            ("add_to_config",
                "Directive to add a model to configuration file. This parameter should be executed with --model_name, --config_path and either with --model_path or --model_repository_path.",
                cxxopts::value<bool>()->default_value("false"),
                "ADD_TO_CONFIG")
            ("remove_from_config",
                "Directive to remove a model from configuration file. This parameter should be executed with --config_path and --model_name to specify which model to remove.",
                cxxopts::value<bool>()->default_value("false"),
                "REMOVE_FROM_CONFIG")
            ("group_name",
                "Optional group name for idle model group management. Used with --add_to_config.",
                cxxopts::value<std::string>(),
                "GROUP_NAME");

        // Set default value for model_repository_path from environment variable if it exists and is not empty
        std::string defaultModelRepoPath = "";
        std::string defaultConfigPath = "";
        const char* envModelRepoPath = std::getenv("OVMS_MODEL_REPOSITORY_PATH");
        if (envModelRepoPath != nullptr && strlen(envModelRepoPath) > 0) {
            defaultModelRepoPath = envModelRepoPath;
            defaultConfigPath = std::string(envModelRepoPath) + "/config.json";
        }

        options->add_options("pull hf model")
            ("pull",
            "Pull model from HF. Uses optional environment variables: HF_TOKEN - when set used for authentication, HF_ENDPOINT - when set replaces huggingface.co for model download.",
            cxxopts::value<bool>()->default_value("false"),
            "PULL_HF")
            ("source_model",
            "HF source model path",
            cxxopts::value<std::string>(),
            "HF_SOURCE")
            ("source_loras",
            "LoRA adapters for image generation. Format: alias1=org1/repo1,alias2=org2/repo2@file.safetensors,alias3=https://url/file.safetensors,alias4=/local/path/file.safetensors",
            cxxopts::value<std::string>(),
            "SOURCE_LORAS")
            ("gguf_filename",
            "Name of the GGUF file",
            cxxopts::value<std::string>(),
            "GGUF_FILENAME")
            ("overwrite_models",
            "Overwrite the model if it already exists in the models repository",
            cxxopts::value<bool>()->default_value("false"),
            "OVERWRITE_MODELS")
            ("source_revision",
            "Repository branch, tag, or commit to pull (default: main)",
            cxxopts::value<std::string>()->default_value("main"),
            "SOURCE_REVISION")
            ("download_workers",
            "Maximum number of concurrent model file downloads",
            cxxopts::value<uint32_t>()->default_value("4"),
            "DOWNLOAD_WORKERS")
            ("source_include",
            "Repository-relative source file or glob pattern to include; may be repeated",
            cxxopts::value<std::vector<std::string>>(),
            "SOURCE_INCLUDE")
            ("source_exclude",
            "Repository-relative source file or glob pattern to exclude; may be repeated",
            cxxopts::value<std::vector<std::string>>(),
            "SOURCE_EXCLUDE")
            ("source_subfolder",
            "Repository source subfolder to use as the model root",
            cxxopts::value<std::string>(),
            "SOURCE_SUBFOLDER")
            ("include",
            "Deprecated compatibility alias for --source_include",
            cxxopts::value<std::vector<std::string>>(),
            "INCLUDE")
            ("exclude",
            "Deprecated compatibility alias for --source_exclude",
            cxxopts::value<std::vector<std::string>>(),
            "EXCLUDE")
            ("model_subfolder",
            "Deprecated compatibility alias for --source_subfolder",
            cxxopts::value<std::string>(),
            "MODEL_SUBFOLDER")
            ("update_models",
            "Incrementally update managed model files without replacing the whole repository",
            cxxopts::value<bool>()->default_value("false"),
            "UPDATE_MODELS")
            ("model_repository_path",
            "HF model destination download path",
            cxxopts::value<std::string>()->default_value(defaultModelRepoPath),
            "MODEL_REPOSITORY_PATH")
            ("weight-format",
            "Model precision used in optimum-cli export with conversion",
            cxxopts::value<std::string>()->default_value("int8"),
            "WEIGHT_FORMAT")
            ("extra_quantization_params",
                "Model quantization parameters used in optimum-cli export with conversion for text generation models",
                cxxopts::value<std::string>(),
                "EXTRA_QUANTIZATION_PARAMS");

        options->add_options("single model")
            ("model_name",
                "Name of the model",
                cxxopts::value<std::string>(),
                "MODEL_NAME")
            ("model_path",
                "Folder with AI model versions or with mediapipe graph",
                cxxopts::value<std::string>(),
                "MODEL_PATH")
            ("batch_size",
                "Resets models batchsize, int value or auto. This parameter will be ignored if shape is set",
                cxxopts::value<std::string>(),
                "BATCH_SIZE")
            ("shape",
                "Resets models shape (model must support reshaping). If set, batch_size parameter is ignored",
                cxxopts::value<std::string>(),
                "SHAPE")
            ("layout",
                "Resets model layout. It should be in format <TARGET_LAYOUT>:<SOURCE_LAYOUT> e.g. NCHW:NHWC",
                cxxopts::value<std::string>(),
                "LAYOUT")
            ("mean",
                "Resets model mean.",
                cxxopts::value<std::string>(),
                "MEAN")
            ("scale",
                "Resets model scale.",
                cxxopts::value<std::string>(),
                "SCALE")
            ("color_format",
                "Resets model color format. It should be in format <TARGET_COLOR_FORMAT>:<SOURCE_COLOR_FORMAT> e.g. BGR:RGB",
                cxxopts::value<std::string>(),
                "COLOR_FORMAT")
            ("precision",
                "Resets model precision.",
                cxxopts::value<std::string>(),
                "PRECISION")
            ("disable_input_count_validation",
                "When enabled, inference requests may include additional, unrecognized inputs beyond the model signature (extra inputs are ignored). Required inputs must still be present, and shape/precision validation is still performed for recognized inputs. Default: false (extra inputs cause the request to be rejected).",
                cxxopts::value<bool>(),
                "DISABLE_INPUT_COUNT_VALIDATION")
            ("model_version_policy",
                "Model version policy",
                cxxopts::value<std::string>(),
                "MODEL_VERSION_POLICY")
            ("nireq",
                "Size of inference request queue for model executions. Recommended to be >= parallel executions. Default value calculated by OpenVINO based on available resources. Request for 0 is treated as request for default value",
                cxxopts::value<uint32_t>(),
                "NIREQ")
            ("target_device",
                "Target device to run the inference. Default: auto-detected based on available devices.",
                cxxopts::value<std::string>()->default_value(""),
                "TARGET_DEVICE")
            ("plugin_config",
                "A dictionary of plugin configuration keys and their values, eg \"{\\\"NUM_STREAMS\\\": \\\"1\\\"}\". Default number of streams is optimized to optimal latency with low concurrency.",
                cxxopts::value<std::string>(),
                "PLUGIN_CONFIG");

        options->add_options("generative task (applies to: pull hf model, configure, single model)")
            ("task",
                "Specifies the generative task for the local model. It should be followed by task specific parameters. Supported tasks: text_generation, embeddings, rerank, image_generation, text2speech, speech2text. It creates the pipeline graph in memory based on the provided task-specific options. If not provided, default task value is inferred from model config.",
                cxxopts::value<std::string>(),
                "TASK")
            ("configure",
                "Create or update graph.pbtxt for the model specified by --model_path and --task. Does not start the server.",
                cxxopts::value<bool>()->default_value("false"),
                "CONFIGURE");
        configOptions->custom_help("");
        configOptions->add_options(CONFIG_MANAGEMENT_HELP_GROUP)
            ("list_models",
                "Directive to show available servables in models repository",
                cxxopts::value<bool>()->default_value("false"),
                "LIST_MODELS")
            ("add_to_config",
                "Directive to add a model to configuration file. This parameter should be executed with --model_name, --config_path and either with --model_path or --model_repository_path.",
                cxxopts::value<bool>()->default_value("false"),
                "ADD_TO_CONFIG")
            ("remove_from_config",
                "Directive to remove a model from configuration file. This parameter should be executed with --config_path and --model_name to specify which model to remove.",
                cxxopts::value<bool>()->default_value("false"),
                "REMOVE_FROM_CONFIG")
            ("model_repository_path",
                "Absolute or relative path from the config directory to the model repository",
                cxxopts::value<std::string>()->default_value(defaultModelRepoPath),
                "MODEL_REPOSITORY_PATH")
            ("model_path",
                "Absolute or relative path from the config directory to the model. By default is a combination of the model_repository_path and model_name.",
                cxxopts::value<std::string>(),
                "MODEL_PATH")
            ("model_name",
                "Name of the model",
                cxxopts::value<std::string>(),
                "MODEL_NAME")
            ("group_name",
                "Optional group name for idle model group management",
                cxxopts::value<std::string>(),
                "GROUP_NAME")
            ("config_path",
                "Path to json configuration file",
                cxxopts::value<std::string>()->default_value(defaultConfigPath),
                "CONFIG_PATH");

        result = std::make_unique<cxxopts::ParseResult>(options->parse(argc, argv));

        // HF pull mode, in-memory graph from local model path, pull-and-start, or configure mode
        if (isHFFlow(this->result) || isInMemoryGraphMode(this->result) || isConfigureMode(this->result)) {
            std::vector<std::string> unmatchedOptions;
            GraphExportType task;
            std::string taskValue;
            if (!result->count("task") && !result->count("help") && !result->count("version")) {
                const std::optional<std::string> modelPath = result->count("model_path") ? std::make_optional(result->operator[]("model_path").as<std::string>()) : std::nullopt;
                const std::optional<std::string> sourceModel = result->count("source_model") ? std::make_optional(result->operator[]("source_model").as<std::string>()) : std::nullopt;
                const std::optional<std::string> modelRepositoryPath = result->count("model_repository_path") ? std::make_optional(result->operator[]("model_repository_path").as<std::string>()) : std::nullopt;

                // For source_model (HF pull mode), always infer the task
                // For model_path in in-memory graph mode, check if task should be inferred based on parameters and graph.pbtxt
                bool shouldInferTask = false;
                if (sourceModel.has_value() && !sourceModel->empty()) {
                    // Always infer task when pulling from HuggingFace
                    shouldInferTask = true;
                } else if (isConfigureMode(this->result) && modelPath.has_value() && !modelPath->empty()) {
                    // Configure mode always infers task from model when --task not provided
                    shouldInferTask = true;
                } else if (modelPath.has_value() && !modelPath->empty()) {
                    // For local model_path, infer task if:
                    // 1. Unmatched options (task-specific parameters) are present, OR
                    // 2. graph.pbtxt doesn't exist (need to create in-memory graph)
                    bool hasUnmatchedOptions = ::ovms::hasTaskSpecificParameters(result->unmatched());
                    bool graphExists = ::ovms::graphPbtxtExists(*modelPath);
                    shouldInferTask = hasUnmatchedOptions || !graphExists;
                }

                if (result->count("gguf_filename")) {
                    // GGUF is preview feature in 2026.5, only one task is supported: text generation
                    // In next releases, support for additional tasks may be added and autodetection will be enhanced accordingly.
                    inferredTaskParameter = "text_generation";
                } else if (shouldInferTask) {
                    std::string taskInferenceError;
                    inferredTaskParameter = determineDefaultTaskParameter(modelPath, sourceModel, modelRepositoryPath, &taskInferenceError);
                    if (!result->count("task") && !inferredTaskParameter.has_value()) {
                        ss << "error parsing options - Could not infer model task - specify --task value explicitly";
                        if (!taskInferenceError.empty()) {
                            ss << ". " << taskInferenceError;
                        }
                        ss << std::endl;
                        return std::make_pair(OVMS_EX_USAGE, ss.str());
                    }
                }
            }
            if (result->count("task") || inferredTaskParameter.has_value()) {
                taskValue = getEffectiveTaskParameter();
                task = stringToEnum(taskValue);
                switch (task) {
                    case TEXT_GENERATION_GRAPH: {
                        GraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    case EMBEDDINGS_GRAPH: {
                        EmbeddingsGraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    case RERANK_GRAPH: {
                        RerankGraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    case IMAGE_GENERATION_GRAPH: {
                        ImageGenerationGraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    case TEXT_TO_SPEECH_GRAPH: {
                        TextToSpeechGraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    case SPEECH_TO_TEXT_GRAPH: {
                        SpeechToTextGraphCLIParser cliParser;
                        unmatchedOptions = cliParser.parse(result->unmatched());
                        this->graphOptionsParser = std::move(cliParser);
                        break;
                    }
                    default: {
                        ss << "error parsing options - --task parameter unsupported value: " + taskValue;
                        return std::make_pair(OVMS_EX_USAGE, ss.str());
                    }
                }

                if (unmatchedOptions.size()) {
                    ss << "task: " << enumToString(task) << " - error parsing options - unmatched arguments : ";
                    for (auto& argument : unmatchedOptions) {
                        ss << argument << ", ";
                    }
                    ss << std::endl;
                    return std::make_pair(OVMS_EX_USAGE, ss.str());
                }
            }
        } else if (result->unmatched().size()){
            ss << "error parsing options - unmatched arguments: ";
            for (auto& argument : result->unmatched()) {
                ss << argument << ", ";
            }
            ss << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if ((isHFFlow(this->result) || result->count("task")) && result->count("list_models")) {
            ss << "error parsing options - --list_models cannot be used with --pull or --task" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if ((isHFFlow(this->result) || result->count("task")) && result->count("remove_from_config")) {
            ss << "error parsing options - --remove_from_config cannot be used with --pull or --task" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if ((isHFFlow(this->result) || result->count("task")) && result->count("add_to_config")) {
            ss << "error parsing options - --add_to_config cannot be used with --pull or --task" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("configure") && !result->count("model_path")) {
            ss << "error parsing options - --configure requires --model_path" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("configure") && !result->count("task") && !inferredTaskParameter.has_value()) {
            ss << "error parsing options - --configure requires --task" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("configure") && result->count("pull")) {
            ss << "error parsing options - --configure cannot be used with --pull" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("configure") && result->count("model_name")) {
            ss << "error parsing options - --model_name cannot be used with --configure" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("add_to_config") && result->count("list_models")) {
            ss << "error parsing options - --list_models cannot be used with --add_to_config" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("remove_from_config") && result->count("list_models")) {
            ss << "error parsing options - --list_models cannot be used with --remove_from_config" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
        if (result->count("remove_from_config") && result->count("model_path")) {
            ss << "error parsing options - --model_path cannot be used with --remove_from_config" << std::endl;
            return std::make_pair(OVMS_EX_USAGE, ss.str());
        }
#pragma warning(push)
#pragma warning(disable : 4129)
        if (result->count("version")) {
            std::string project_name(PROJECT_NAME);
            std::string project_version(ovms::getProjectVersion());
            ss << project_name + " " + project_version << std::endl;
            ss << "OpenVINO backend " << ovms::getOpenVINOVersion() << std::endl;
            const char* genaiVersion = ovms::getGenAIVersion();
            if (genaiVersion[0] != '\0') {
                ss << "OpenVINO GenAI backend " << genaiVersion << std::endl;
            }
            ss << "Bazel build flags: " << ovms::getBazelBuildFlags() << std::endl;
#pragma warning(pop)
            return std::make_pair(OVMS_EX_OK, ss.str());
        }

        if (result->count("help") || result->arguments().size() == 0) {
            ss << options->help({"", "multi model", "single model", "pull hf model", "generative task (applies to: pull hf model, configure, single model)"}) << std::endl;
            ss << "configure mode (create or update graph.pbtxt for a local model):" << std::endl;
            ss << "  ovms --configure --model_path <MODEL_PATH> --task <TASK> [TASK OPTIONS ...]" << std::endl;
            ss << std::endl;
            ss << configOptions->help({CONFIG_MANAGEMENT_HELP_GROUP}) << std::endl;
            // Print main options first, then task-specific graph options
            std::cout << ss.str();
            GraphCLIParser parser1;
            RerankGraphCLIParser parser2;
            EmbeddingsGraphCLIParser parser3;
            ImageGenerationGraphCLIParser imageGenParser;
            TextToSpeechGraphCLIParser ttsParser;
            SpeechToTextGraphCLIParser sttParser;
            parser1.printHelp();
            parser2.printHelp();
            parser3.printHelp();
            imageGenParser.printHelp();
            ttsParser.printHelp();
            sttParser.printHelp();
            return std::make_pair(OVMS_EX_OK, "");
        }

        return true;
    } catch (const std::exception& e) {
        ss << "error parsing options: " << e.what() << std::endl;
        return std::make_pair(OVMS_EX_USAGE, ss.str());
    }
}

void CLIParser::prepareServer(ServerSettingsImpl& serverSettings) {
    // Server settings
    serverSettings.startedWithCLI = true;
    // list models mode
    if (result->count("list_models")) {
        serverSettings.serverMode = LIST_MODELS_MODE;
        std::cout << "Listing models in repository..." << std::endl;
        serverSettings.hfSettings.downloadPath = result->operator[]("model_repository_path").as<std::string>();
        std::cout << "Model repository path: " << serverSettings.hfSettings.downloadPath << std::endl;
        return;
    }

    std::string defaultConfigPath = "";
    const char* envModelRepoPath = std::getenv("OVMS_MODEL_REPOSITORY_PATH");
    if (envModelRepoPath != nullptr && strlen(envModelRepoPath) > 0) {
        defaultConfigPath = std::string(envModelRepoPath) + "/config.json";
    }
    if (result->count("add_to_config")) {
        serverSettings.serverMode = MODIFY_CONFIG_MODE;
        serverSettings.exportConfigType = ENABLE_MODEL;
    }

    if (result->count("remove_from_config")) {
        serverSettings.serverMode = MODIFY_CONFIG_MODE;
        serverSettings.exportConfigType = DISABLE_MODEL;
    }

    serverSettings.grpcPort = result->operator[]("port").as<uint32_t>();
    serverSettings.restPort = result->operator[]("rest_port").as<uint32_t>();
    serverSettings.metricsEnabled = result->operator[]("metrics_enable").as<bool>();
    serverSettings.metricsList = result->operator[]("metrics_list").as<std::string>();
    serverSettings.filesystemPollWaitMilliseconds = result->operator[]("file_system_poll_wait_seconds").as<uint32_t>() * 1000;
    serverSettings.memoryTrimmingIntervalSeconds = result->operator[]("memory_trimming_interval_seconds").as<uint32_t>();

    serverSettings.idleUnloadTimeoutSeconds = result->operator[]("idle_unload_timeout_seconds").as<uint32_t>();
    serverSettings.grpcWorkers = result->operator[]("grpc_workers").as<uint32_t>();

    if (result->count("log_level"))
        serverSettings.logLevel = result->operator[]("log_level").as<std::string>();
    if (result->count("log_path"))
        serverSettings.logPath = result->operator[]("log_path").as<std::string>();
    if (result->count("verbose_response"))
        serverSettings.verboseResponse = result->operator[]("verbose_response").as<bool>();

    if (result->count("grpc_channel_arguments"))
        serverSettings.grpcChannelArguments = result->operator[]("grpc_channel_arguments").as<std::string>();

    if (result != nullptr && result->count("cache_dir")) {
        serverSettings.cacheDir = result->operator[]("cache_dir").as<std::string>();
    }
    if (result->count("cpu_extension")) {
        serverSettings.cpuExtensionLibraryPath = result->operator[]("cpu_extension").as<std::string>();
    }
    if (result->count("allowed_media_domains")) {
        serverSettings.allowedMediaDomains = result->operator[]("allowed_media_domains").as<std::vector<std::string>>();
    }
    if (result->count("allowed_local_media_path")) {
        serverSettings.allowedLocalMediaPath = FileSystem::normalizeConfiguredPath(result->operator[]("allowed_local_media_path").as<std::string>());
    }

    if (result->count("grpc_bind_address"))
        serverSettings.grpcBindAddress = result->operator[]("grpc_bind_address").as<std::string>();

    if (result->count("rest_bind_address"))
        serverSettings.restBindAddress = result->operator[]("rest_bind_address").as<std::string>();

    if (result->count("grpc_max_threads"))
        serverSettings.grpcMaxThreads = result->operator[]("grpc_max_threads").as<uint32_t>();

    if (result->count("grpc_memory_quota"))
        serverSettings.grpcMemoryQuota = result->operator[]("grpc_memory_quota").as<size_t>();

    serverSettings.maxImageDecodePixels = result->operator[]("max_image_decode_pixels").as<uint64_t>();
    serverSettings.maxEncodedVideoFileSizeBytes = result->operator[]("max_encoded_video_file_size_bytes").as<uint64_t>();
    serverSettings.maxVideoDecodePixels = result->operator[]("max_video_decode_pixels").as<uint64_t>();
    serverSettings.allowUnestimatableImageFormats = result->operator[]("allow_unestimatable_image_formats").as<bool>();
    if (result->count("json_max_complexity"))
        serverSettings.jsonMaxComplexity = result->operator[]("json_max_complexity").as<size_t>();

    if (result->count("rest_workers"))
        serverSettings.restWorkers = result->operator[]("rest_workers").as<uint32_t>();

#ifdef MTR_ENABLED
    if (result->count("trace_path"))
        serverSettings.tracePath = result->operator[]("trace_path").as<std::string>();
#endif

    serverSettings.allowCredentials = result->operator[]("allow_credentials").as<bool>();
    serverSettings.allowedOrigins = result->operator[]("allowed_origins").as<std::string>();
    serverSettings.allowedMethods = result->operator[]("allowed_methods").as<std::string>();
    serverSettings.allowedHeaders = result->operator[]("allowed_headers").as<std::string>();
    std::filesystem::path apiKeyFile = result->operator[]("api_key_file").as<std::string>();
    serverSettings.apiKey = "";
    if (!apiKeyFile.empty()) {
        std::ifstream file(apiKeyFile);
        if (file.is_open()) {
            std::getline(file, serverSettings.apiKey);
            // Use first line and trim whitespace characters from both ends
            size_t endpos = serverSettings.apiKey.find_last_not_of(" \n\r\t");
            if (endpos != std::string::npos) {
                serverSettings.apiKey = serverSettings.apiKey.substr(0, endpos + 1);
            }
            file.close();
        } else {
            throw std::filesystem::filesystem_error("Error reading API key file: Unable to open file ", apiKeyFile, std::error_code(2, std::generic_category()));
        }
    } else {
        const char* envApiKey = std::getenv(API_KEY_ENV_VAR);
        if (envApiKey != nullptr) {
            serverSettings.apiKey = envApiKey;
        }
    }
}

void CLIParser::prepareModel(ModelsSettingsImpl& modelsSettings, HFSettingsImpl& hfSettings) {
    // Model settings
    if (result->count("model_name")) {
        modelsSettings.modelName = result->operator[]("model_name").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("model_name");
    }
    if (result->count("model_path")) {
        modelsSettings.modelPath = result->operator[]("model_path").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("model_path");
    }


    if (result->count("batch_size")) {
        modelsSettings.batchSize = result->operator[]("batch_size").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("batch_size");
    }

    if (result->count("shape")) {
        modelsSettings.shape = result->operator[]("shape").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("shape");
    }

    if (result->count("layout")) {
        modelsSettings.layout = result->operator[]("layout").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("layout");
    }

    if (result->count("mean")) {
        if (modelsSettings.layout.empty() && !result->count("add_to_config")) {
            throw std::logic_error("error parsing options - --mean parameter requires --layout to be set");
        }
        modelsSettings.mean = result->operator[]("mean").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("mean");
    }

    if (result->count("scale")) {
        if (modelsSettings.layout.empty() && !result->count("add_to_config")) {
            throw std::logic_error("error parsing options - --scale parameter requires --layout to be set");
        }
        modelsSettings.scale = result->operator[]("scale").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("scale");
    }

    if (result->count("color_format")) {
        if (modelsSettings.layout.empty() && !result->count("add_to_config")) {
            throw std::logic_error("error parsing options - --color_format parameter requires --layout to be set");
        }
        modelsSettings.colorFormat = result->operator[]("color_format").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("color_format");
    }

    if (result->count("precision")) {
        if (modelsSettings.layout.empty() && !result->count("add_to_config")) {
            throw std::logic_error("error parsing options - --precision parameter requires --layout to be set");
        }
        modelsSettings.precision = result->operator[]("precision").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("precision");
    }

    if (result->count("disable_input_count_validation")) {
        modelsSettings.disableInputCountValidation = result->operator[]("disable_input_count_validation").as<bool>();
        modelsSettings.userSetSingleModelArguments.push_back("disable_input_count_validation");
    }

    if (result->count("model_version_policy")) {
        modelsSettings.modelVersionPolicy = result->operator[]("model_version_policy").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("model_version_policy");
    }

    if (result->count("nireq")) {
        modelsSettings.nireq = result->operator[]("nireq").as<uint32_t>();
        modelsSettings.userSetSingleModelArguments.push_back("nireq");
    }

    if (result->count("target_device")) {
        modelsSettings.targetDevice = result->operator[]("target_device").as<std::string>();
        if (!modelsSettings.targetDevice.empty()) {
            if (isHFFlow(this->result) || isInMemoryGraphMode(this->result)) {
                hfSettings.exportSettings.targetDevice = modelsSettings.targetDevice;
            } else {
                modelsSettings.userSetSingleModelArguments.push_back("target_device");
            }
        }
    }

    if (result->count("plugin_config")) {
        modelsSettings.pluginConfig = result->operator[]("plugin_config").as<std::string>();
        hfSettings.exportSettings.pluginConfig.manualString = modelsSettings.pluginConfig;
        modelsSettings.userSetSingleModelArguments.push_back("plugin_config");
    }
    if (result->count("config_path")) {
            modelsSettings.configPath = result->operator[]("config_path").as<std::string>();
            modelsSettings.userSetSingleModelArguments.push_back("config_path");
    }
}

bool CLIParser::isHFFlow(const std::unique_ptr<cxxopts::ParseResult>& result) {
    // True when the model originates from HuggingFace (--pull or --source_model).
    // In HF flows the graph.pbtxt is written to disk alongside the downloaded model
    // and persists across restarts. Contrast with isInMemoryGraphMode() where the
    // graph is held only in process memory and rebuilt from CLI args on each startup.
    return result->count("pull") || result->count("source_model");
}

bool CLIParser::isInMemoryGraphMode(const std::unique_ptr<cxxopts::ParseResult>& result) {
    // True for local-model deployments where the graph config is generated at startup
    // and held ONLY in process memory (writeToFile=false; graph.pbtxt never touches disk).
    // On each restart the graph is rebuilt from CLI arguments.
    // Contrast with HF flows (isHFFlow) where graph.pbtxt is written to disk and persists.
    if (result->count("source_model") || result->count("pull")) return false;
    // Info/management commands do not create in-memory graphs.
    if (result->count("help") || result->count("version")) return false;
    if (result->count("add_to_config") || result->count("remove_from_config") || result->count("list_models")) return false;
    // Explicit --task always drives in-memory graph creation.
    if (result->count("task")) return true;
    // Local model_path without explicit --task: needs an in-memory graph when
    // graph.pbtxt is absent (first deployment) or when task-specific parameters
    // are provided (user wants to update the deployment configuration).
    if (!result->count("model_path")) return false;
    const auto& modelPath = result->operator[]("model_path").as<std::string>();
    const auto configPath = std::filesystem::path(modelPath) / MODEL_CONFIG_FILENAME;
    const auto indexPath = std::filesystem::path(modelPath) / MODEL_INDEX_FILENAME;
    if (!std::filesystem::exists(configPath) && !std::filesystem::exists(indexPath)) return false;
    return !::ovms::graphPbtxtExists(modelPath) || ::ovms::hasTaskSpecificParameters(result->unmatched());
}

bool CLIParser::isConfigureMode(const std::unique_ptr<cxxopts::ParseResult>& result) {
    return result->count("configure") && !result->count("pull") && !result->count("source_model");
}

void CLIParser::prepareGraph(ServerSettingsImpl& serverSettings, HFSettingsImpl& hfSettings, const std::string& modelName) {
    // Always propagate source_model so validation can detect misuse
    if (result->count("source_model")) {
        hfSettings.sourceModel = result->operator[]("source_model").as<std::string>();
    }
    // Ovms Pull models mode || pull and start models mode || configure mode
    if (isHFFlow(this->result) || isInMemoryGraphMode(this->result) || isConfigureMode(this->result)) {
        if (isConfigureMode(this->result)) {
            serverSettings.serverMode = CONFIGURE_MODE;
        } else if (isInMemoryGraphMode(this->result)) {
            serverSettings.serverMode = IN_MEMORY_GRAPH_MODE;
        } else if (result->count("pull")) {
            const uint32_t port = result->operator[]("port").as<uint32_t>();
            const uint32_t restPort = result->operator[]("rest_port").as<uint32_t>();
            serverSettings.serverMode = (port != 0 || restPort != 0)
                ? HF_PULL_AND_START_MODE
                : HF_PULL_MODE;
        } else {
            serverSettings.serverMode = HF_PULL_AND_START_MODE;
        }
        if (result->count("gguf_filename")) {
            hfSettings.ggufFilename = result->operator[]("gguf_filename").as<std::string>();
            hfSettings.downloadType = GGUF_DOWNLOAD;
        }
        if (result->count("overwrite_models")) {
            hfSettings.overwriteModels = result->operator[]("overwrite_models").as<bool>();
        }
        if (result->count("update_models")) {
            hfSettings.updateModels = result->operator[]("update_models").as<bool>();
        }
        if (result->count("pull") && !hfSettings.overwriteModels) {
            hfSettings.updateModels = true;
        }
        if (result->count("source_revision")) {
            hfSettings.sourceRevision = result->operator[]("source_revision").as<std::string>();
            if (hfSettings.sourceRevision.empty()) {
                throw std::logic_error("--source_revision must not be empty");
            }
        }
        if (result->count("download_workers")) {
            hfSettings.downloadWorkers = result->operator[]("download_workers").as<uint32_t>();
            if (hfSettings.downloadWorkers == 0) {
                throw std::logic_error("--download_workers must be greater than zero");
            }
        }
        if (result->count("source_include") || result->count("include")) {
            if (result->count("source_include")) {
                hfSettings.includePatterns = result->operator[]("source_include").as<std::vector<std::string>>();
            } else {
                hfSettings.includePatterns = result->operator[]("include").as<std::vector<std::string>>();
            }
        }
        if (result->count("source_exclude") || result->count("exclude")) {
            if (result->count("source_exclude")) {
                hfSettings.excludePatterns = result->operator[]("source_exclude").as<std::vector<std::string>>();
            } else {
                hfSettings.excludePatterns = result->operator[]("exclude").as<std::vector<std::string>>();
            }
        }
        if (result->count("source_subfolder") || result->count("model_subfolder")) {
            if (result->count("source_subfolder")) {
                hfSettings.modelSubfolder = result->operator[]("source_subfolder").as<std::string>();
            } else {
                hfSettings.modelSubfolder = result->operator[]("model_subfolder").as<std::string>();
            }
            std::filesystem::path subfolder(*hfSettings.modelSubfolder);
            if (hfSettings.modelSubfolder->empty() || subfolder.is_absolute() || subfolder.has_root_path()) {
                throw std::logic_error("--source_subfolder must be a safe relative repository path");
            }
            for (const auto& component : subfolder) {
                if (component == "..") {
                    throw std::logic_error("--source_subfolder must be a safe relative repository path");
                }
            }
        }
        for (const auto& pattern : hfSettings.includePatterns) {
            if (std::filesystem::path(pattern).is_absolute()) {
                throw std::logic_error("--source_include patterns must be repository-relative");
            }
        }
        for (const auto& pattern : hfSettings.excludePatterns) {
            if (std::filesystem::path(pattern).is_absolute()) {
                throw std::logic_error("--source_exclude patterns must be repository-relative");
            }
        }
        if (result->count("source_model")) {
            // Already set above, but keep the original flow for downloadType logic
            hfSettings.sourceModel = result->operator[]("source_model").as<std::string>();
            if (hfSettings.sourceModel.compare(0, 6, "oci://") == 0) {
                hfSettings.downloadType = OCI_DOWNLOAD;
            }
        } else if (result->count("model_name") && !result->count("model_path")) {
            // Only use model_name as source_model when model_path is not set
            // (when model_path is set, user wants to use local model without HF pull)
            hfSettings.sourceModel = result->operator[]("model_name").as<std::string>();
        }
        if (result->count("source_loras")) {
            hfSettings.sourceLoras = result->operator[]("source_loras").as<std::string>();
        }
        if ((result->count("weight-format") || result->count("extra_quantization_params")) && isOptimumCliDownload(hfSettings.sourceModel, hfSettings.ggufFilename)) {
            hfSettings.downloadType = OPTIMUM_CLI_DOWNLOAD;
        }
        if (result->count("weight-format") && hfSettings.downloadType == GIT_CLONE_DOWNLOAD) {
            throw std::logic_error("--weight-format parameter unsupported for OpenVINO models.");
        }
        if (result->count("extra_quantization_params") && hfSettings.downloadType == GIT_CLONE_DOWNLOAD) {
            throw std::logic_error("--extra_quantization_params parameter unsupported for OpenVINO models.");
        }

        if (result->count("weight-format"))
            hfSettings.exportSettings.precision = result->operator[]("weight-format").as<std::string>();
        if (result->count("extra_quantization_params"))
            hfSettings.exportSettings.extraQuantizationParams = result->operator[]("extra_quantization_params").as<std::string>();
        hfSettings.exportSettings.restWorkers = serverSettings.restWorkers;
        hfSettings.downloadPath = result->operator[]("model_repository_path").as<std::string>();
        // When --task is used with --model_path but without --pull/--source_model,
        // use model_path as the model location (no HF download needed)
        if (!result->count("pull") && !result->count("source_model") && result->count("model_path")) {
            const auto configuredModelPath = std::filesystem::path(result->operator[]("model_path").as<std::string>());
            hfSettings.exportSettings.modelPath = std::filesystem::absolute(configuredModelPath).lexically_normal().string();
            SPDLOG_DEBUG("Using local absolute model path for graph export: {}", hfSettings.exportSettings.modelPath);
        }
        const std::string taskValue = getEffectiveTaskParameter();
        if (result->count("task")) {
            SPDLOG_DEBUG("Task '{}' provided by user", taskValue);
        } else {
            SPDLOG_DEBUG("Task '{}' inferred from model config", taskValue);
        }
        if (!taskValue.empty()) {
            hfSettings.task = stringToEnum(taskValue);
            switch (hfSettings.task) {
                case TEXT_GENERATION_GRAPH: {
                    if (std::holds_alternative<GraphCLIParser>(this->graphOptionsParser)) {
                        std::get<GraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case EMBEDDINGS_GRAPH: {
                    if (std::holds_alternative<EmbeddingsGraphCLIParser>(this->graphOptionsParser)) {
                        std::get<EmbeddingsGraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case RERANK_GRAPH: {
                    if (std::holds_alternative<RerankGraphCLIParser>(this->graphOptionsParser)) {
                        std::get<RerankGraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case IMAGE_GENERATION_GRAPH: {
                    if (std::holds_alternative<ImageGenerationGraphCLIParser>(this->graphOptionsParser)) {
                        std::get<ImageGenerationGraphCLIParser>(this->graphOptionsParser).prepare(serverSettings, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case TEXT_TO_SPEECH_GRAPH: {
                    if (std::holds_alternative<TextToSpeechGraphCLIParser>(this->graphOptionsParser)) {
                        std::get<TextToSpeechGraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case SPEECH_TO_TEXT_GRAPH: {
                    if (std::holds_alternative<SpeechToTextGraphCLIParser>(this->graphOptionsParser)) {
                        std::get<SpeechToTextGraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
                    } else {
                        throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
                    }
                    break;
                }
                case UNKNOWN_GRAPH: {
                    throw std::logic_error("Error: --task parameter unsupported value: " + taskValue);
                    break;
                }
            }
        } else {
            if (std::holds_alternative<GraphCLIParser>(this->graphOptionsParser)) {
                std::get<GraphCLIParser>(this->graphOptionsParser).prepare(serverSettings.serverMode, hfSettings, modelName);
            } else {
                throw std::logic_error("Tried to prepare graph settings without graph parser initialization");
            }
        }
        if (!serverSettings.cacheDir.empty()) {
            hfSettings.exportSettings.pluginConfig.cacheDir = serverSettings.cacheDir;
        }

    // No pull nor pull and start mode and no start with local model_path
    } else {
        if (result->count("weight-format")) {
            throw std::logic_error("--weight-format parameter unsupported for Openvino huggingface organization models.");
        }
        if (result->count("extra_quantization_params")) {
            throw std::logic_error("--extra_quantization_params parameter unsupported for Openvino huggingface organization models.");
        }
    }
}

void CLIParser::prepareConfigExport(ModelsSettingsImpl& modelsSettings) {
    // Export config.json mode
    if (result->count("model_name")) {
        modelsSettings.modelName = result->operator[]("model_name").as<std::string>();
    }
    if (result->count("model_path")) {
        modelsSettings.modelPath = result->operator[]("model_path").as<std::string>();
    } else if (!result->operator[]("model_repository_path").as<std::string>().empty() && result->count("model_name")) {
        modelsSettings.modelPath = FileSystem::joinPath({result->operator[]("model_repository_path").as<std::string>(), modelsSettings.modelName});
    }
    if (result->count("group_name")) {
        modelsSettings.groupName = result->operator[]("group_name").as<std::string>();
        modelsSettings.userSetSingleModelArguments.push_back("group_name");
    }
    std::string defaultConfigPath = "";
    const char* envModelRepoPath = std::getenv("OVMS_MODEL_REPOSITORY_PATH");
    if (envModelRepoPath != nullptr && std::string(envModelRepoPath).length() > 0) {
        defaultConfigPath = FileSystem::joinPath({std::string(envModelRepoPath), "config.json"});
    }
    if (result->count("add_to_config") || result->count("remove_from_config")) {
        if (result->count("config_path")) {
            modelsSettings.configPath = result->operator[]("config_path").as<std::string>();
            modelsSettings.userSetSingleModelArguments.push_back("config_path");
        } else {
            modelsSettings.configPath = defaultConfigPath;
            std::cout << "Using default config path: " << modelsSettings.configPath << std::endl;
        }
    }
}

void CLIParser::prepareGraphStart(HFSettingsImpl& hfSettings, ModelsSettingsImpl& modelsSettings) {
    // Ovms pull and start models mode
    // Model settings
    if (result->count("model_name")) {
        modelsSettings.modelName = result->operator[]("model_name").as<std::string>();
    } else if (!hfSettings.sourceModel.empty()) {
        modelsSettings.modelName = hfSettings.sourceModel;
    }

    // Only override modelPath if it wasn't already set via --model_path
    if (!result->count("model_path")) {
        modelsSettings.modelPath = FileSystem::joinPath({hfSettings.downloadPath, hfSettings.sourceModel});
    }
}

void CLIParser::prepare(ServerSettingsImpl* serverSettings, ModelsSettingsImpl* modelsSettings) {
    if (nullptr == result) {
        throw std::logic_error("Tried to prepare server and model settings without parse result");
    }
    this->prepareServer(*serverSettings);

    this->prepareModel(*modelsSettings, serverSettings->hfSettings);

    this->prepareGraph(*serverSettings, serverSettings->hfSettings, modelsSettings->modelName);

    if (serverSettings->serverMode == HF_PULL_AND_START_MODE)
        this->prepareGraphStart(serverSettings->hfSettings, *modelsSettings);

    if (serverSettings->exportConfigType != UNKNOWN_MODEL)
        this->prepareConfigExport(*modelsSettings);
}

}  // namespace ovms
