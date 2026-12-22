//****************************************************************************
// Copyright 2020-2022 Intel Corporation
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
#include "server.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/server_context.h>
#include <signal.h>
#include <stdlib.h>

#ifdef __linux__
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sysexits.h>
#elif _WIN32
#include <csignal>
#include <system_error>
#include <cstdio>
#include <io.h>

#include <ntstatus.h>
#include <winsock2.h>
#pragma comment(lib, "ws2_32.lib")
#include <windows.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

#include "capi_frontend/capimodule.hpp"
#include "capi_frontend/server_settings.hpp"
#include "cli_parser.hpp"
#include "config.hpp"
#include "curl_global_initializer.hpp"
#include "execution_engine.hpp"
#include "grpcservermodule.hpp"
#include "http_server.hpp"
#include "httpservermodule.hpp"
#include "kfs_frontend/kfs_grpc_inference_service.hpp"
#include "logging.hpp"
#include "metrics/metric_module.hpp"
#include "ovms_exit_codes.hpp"
#include "profiler.hpp"
#include "profilermodule.hpp"
#include "pull_module/hf_pull_model_module.hpp"
#include "python/python_runtime_loader.hpp"
#include "python/python_runtime_module_api.hpp"
#include "mediapipe_runtime_api.hpp"
#include "src/servable_management/servablemanagermodule.hpp"
#include "shutdown_state.hpp"
#include "servables_config_manager_module/servablesconfigmanagermodule.hpp"
#include "stringutils.hpp"
#include "utils/env_guard.hpp"
#include "ov_version.hpp"
#include "version.hpp"

using grpc::ServerBuilder;

namespace ovms {

// On Windows the import declarations must be marked dllimport so MSVC binds
// them to the git2.dll exports rather than (silently) to a duplicate
// static-archive copy with its own backing storage for g_lfs_cancel_requested.
#if defined(_WIN32)
#define OVMS_LIBGIT2_LFS_IMPORT __declspec(dllimport)
#else
#define OVMS_LIBGIT2_LFS_IMPORT
#endif
extern "C" {
OVMS_LIBGIT2_LFS_IMPORT void git_lfs_cancel_set(int value);
OVMS_LIBGIT2_LFS_IMPORT int git_lfs_cancel_get(void);
}

static void setLfsCancelRequestedFromSignal(int value) {
    git_lfs_cancel_set(value != 0 ? 1 : 0);
}

static void requestShutdownFromSignal(int value) {
    // setShutdownRequestValue is an std::atomic store — async-signal-safe on POSIX
    // and safe on Windows where CTRL_C_EVENT fires in a dedicated OS thread.
    // git_lfs_cancel_set is likewise a single atomic store.
    setShutdownRequestValue(value);
    setLfsCancelRequestedFromSignal(value);
}

Server& Server::instance() {
    static Server global;
    return global;
}

static void logConfig(const Config& config) {
    std::string project_name(PROJECT_NAME);
    std::string project_version(ovms::getProjectVersion());
    SPDLOG_INFO(project_name + " " + project_version);
    SPDLOG_INFO("OpenVINO backend {}", ovms::getOpenVINOVersion());
    const char* genaiVersion = ovms::getGenAIVersion();
    if (genaiVersion[0] != '\0') {
        SPDLOG_INFO("OpenVINO GenAI backend {}", genaiVersion);
    }
    SPDLOG_DEBUG("Bazel build flags: {}", ovms::getBazelBuildFlags());
    SPDLOG_DEBUG("CLI parameters passed to ovms server");
    if (config.getServerSettings().serverMode == HF_PULL_MODE) {
        SPDLOG_DEBUG("source_model: {}", config.getServerSettings().hfSettings.sourceModel);
        SPDLOG_DEBUG("model_repository_path: {}", config.getServerSettings().hfSettings.downloadPath);
        return;
    }
    if (config.getServerSettings().serverMode == CONFIGURE_MODE) {
        SPDLOG_DEBUG("model_path: {}", config.modelPath());
        return;
    }
    if (config.configPath().empty()) {
        SPDLOG_DEBUG("model_path: {}", config.modelPath());
        SPDLOG_DEBUG("model_name: {}", config.modelName());
        SPDLOG_DEBUG("batch_size: {}", config.batchSize());
        SPDLOG_DEBUG("shape: {}", config.shape());
        SPDLOG_DEBUG("model_version_policy: {}", config.modelVersionPolicy());
        SPDLOG_DEBUG("nireq: {}", config.nireq());
        SPDLOG_DEBUG("target_device: {}", config.targetDevice());
        SPDLOG_DEBUG("plugin_config: {}", config.pluginConfig());
        SPDLOG_DEBUG("metrics_enabled: {}", config.metricsEnabled());
        SPDLOG_DEBUG("metrics_list: {}", config.metricsList());
    } else {
        SPDLOG_DEBUG("config_path: {}", config.configPath());
    }
    SPDLOG_DEBUG("gRPC port: {}", config.port());
    SPDLOG_DEBUG("REST port: {}", config.restPort());
    SPDLOG_DEBUG("gRPC bind address: {}", config.grpcBindAddress());
    SPDLOG_DEBUG("REST bind address: {}", config.restBindAddress());
    SPDLOG_DEBUG("REST workers: {}", config.restWorkers());
    SPDLOG_DEBUG("gRPC workers: {}", config.grpcWorkers());
    SPDLOG_DEBUG("gRPC channel arguments: {}", config.grpcChannelArguments());
    SPDLOG_DEBUG("log level: {}", config.logLevel());
    SPDLOG_DEBUG("log path: {}", config.logPath());
    SPDLOG_TRACE("API key: {}", config.getServerSettings().apiKey);
    SPDLOG_DEBUG("file system poll wait milliseconds: {}", config.filesystemPollWaitMilliseconds());
    SPDLOG_DEBUG("model_repository_path: {}", config.getServerSettings().hfSettings.downloadPath);
}

static void onInterrupt(int status) {
    requestShutdownFromSignal(1);
}

static void onTerminate(int status) {
    requestShutdownFromSignal(1);
}

static void onIllegal(int status) {
    requestShutdownFromSignal(2);
    (void)status;
    const char msg[] = "SIGILL received: illegal instruction. This may indicate an unsupported CPU or device or an internal error. Terminating.\n";
#ifdef __linux__
    ssize_t ret = write(STDERR_FILENO, msg, sizeof(msg) - 1);
#elif _WIN32
    int ret = _write(_fileno(stderr), msg, sizeof(msg) - 1);
#endif
    (void)ret;
    // Exit code 128+N is the standard shell convention for signal-terminated
    // processes (bash, dash, Docker, Kubernetes all follow this).
    // For SIGILL(4) this gives exit code 132.
    std::_Exit(128 + SIGILL);
}

#ifdef __linux__

static void installSignalHandlers() {
    static struct sigaction sigIntHandler;
    sigIntHandler.sa_handler = onInterrupt;
    sigemptyset(&sigIntHandler.sa_mask);
    sigIntHandler.sa_flags = 0;
    sigaction(SIGINT, &sigIntHandler, NULL);

    static struct sigaction sigTermHandler;
    sigTermHandler.sa_handler = onTerminate;
    sigemptyset(&sigTermHandler.sa_mask);
    sigTermHandler.sa_flags = 0;
    sigaction(SIGTERM, &sigTermHandler, NULL);

    static struct sigaction sigIllHandler;
    sigIllHandler.sa_handler = onIllegal;
    sigemptyset(&sigIllHandler.sa_mask);
    sigIllHandler.sa_flags = 0;
    sigaction(SIGILL, &sigIllHandler, NULL);
}
#elif _WIN32

static BOOL WINAPI onConsoleEvent(DWORD event) {
    switch (event) {
    case CTRL_C_EVENT:
        onInterrupt(SIGINT);
        return TRUE;
    case CTRL_CLOSE_EVENT:
    case CTRL_SHUTDOWN_EVENT:
        onTerminate(SIGTERM);
        return TRUE;
    default:
        return FALSE;
    }
}

static void installSignalHandlers() {
    SetConsoleCtrlHandler(onConsoleEvent, TRUE);
    signal(SIGINT, onInterrupt);
    signal(SIGTERM, onTerminate);
    signal(SIGILL, onIllegal);
}

#endif

ModuleState Module::getState() const {
    return state;
}

bool Server::isReady() const {
    std::shared_lock lock(modulesMtx);
    auto it = modules.find(SERVABLE_MANAGER_MODULE_NAME);
    if (it == modules.end())
        return false;
    if (ModuleState::INITIALIZED != it->second->getState())
        return false;
    return true;
}

bool Server::isLive(const std::string& moduleName) const {
    std::shared_lock lock(modulesMtx);
    if (modules.size() == 0) {
        return false;
    }
    auto it = modules.find(moduleName);
    if (it == modules.end()) {
        return false;
    }
    if (ModuleState::INITIALIZED != it->second->getState()) {
        return false;
    }
    return true;
}

ModuleState Server::getModuleState(const std::string& name) const {
    std::shared_lock lock(modulesMtx);
    auto it = modules.find(name);
    if (it == modules.end())
        return ModuleState::NOT_INITIALIZED;
    return it->second->getState();
}

const Module* Server::getModule(const std::string& name) const {
    std::shared_lock lock(modulesMtx);
    auto it = modules.find(name);
    if (it == modules.end())
        return nullptr;
    return it->second.get();
}

void Server::setShutdownRequest(int i) {
    std::unique_lock lock{Server::shutdownMtx, std::defer_lock};
    int counter = 11;
    // 2 seconds to try to lock exit mutex
    while (counter-- && !lock.try_lock()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (counter) {
        setShutdownRequestValue(i);
        setLfsCancelRequestedFromSignal(i);
        SPDLOG_TRACE("Ovms shutdown request set to: {}", i);
    } else {
        SPDLOG_ERROR("Server shutdown mutex lock failed.");
    }
}

int Server::getShutdownStatus() {
    std::unique_lock lock{Server::shutdownMtx, std::defer_lock};
    auto locked = lock.try_lock();
    // Wait in windows thread until we can get the lock and check if ovms exited
    if (!locked) {
        return 0;
    }

    return getShutdownRequestValue();
}

int Server::getExitStatus() {
    std::unique_lock lock{Server::exitMtx, std::defer_lock};
    auto locked = lock.try_lock();
    // Wait in windows thread until we can get the lock and check if ovms exited
    if (!locked) {
        return 0;
    }

    return getExitStatusValue();
}

void Server::setExitStatus(int i) {
    std::unique_lock lock{Server::exitMtx, std::defer_lock};
    int counter = 11;
    // 2 seconds to try to lock exit mutex
    while (counter-- && !lock.try_lock()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (counter) {
        setExitStatusValue(i);
        SPDLOG_TRACE("Ovms exit status set to: {}", getExitStatusValue());
    } else {
        SPDLOG_ERROR("Server shutdown mutex lock failed.");
    }
}

Server::Server() :
    executionEngine(std::make_unique<ExecutionEngine>()) {}

Server::~Server() {
    this->shutdownModules();
    if (curlGlobalInitialized) {
        cleanupCurlGlobal();
    }
}

Status Server::ensureGlobalInit() {
    std::call_once(globalInitFlag, [this]() {
        setDefaultEspeakDataPath();
        if (GetEnvVar("OPENCV_IO_MAX_IMAGE_PIXELS").empty()) {
            SetEnvironmentVar("OPENCV_IO_MAX_IMAGE_PIXELS", std::to_string(OVMS_DEFAULT_MAX_IMAGE_DECODE_PIXELS));
        }
        curlGlobalInitialized = initializeCurlGlobal().ok();
    });
    return curlGlobalInitialized ? StatusCode::OK : StatusCode::INTERNAL_ERROR;
}

std::unique_ptr<Module> Server::createModule(const std::string& name) {
#ifdef MTR_ENABLED
    if (name == PROFILER_MODULE_NAME)
        return std::make_unique<ProfilerModule>();
#endif
    if (name == GRPC_SERVER_MODULE_NAME)
        return std::make_unique<GRPCServerModule>(*this);
    if (name == HTTP_SERVER_MODULE_NAME)
        return std::make_unique<HTTPServerModule>(*this);
    if (name == SERVABLE_MANAGER_MODULE_NAME)
        return std::make_unique<ServableManagerModule>(*this);
    if (name == PYTHON_INTERPRETER_MODULE_NAME) {
        auto pythonModule = ensurePythonRuntimeLoaded();
        if (pythonModule == nullptr) {
            return nullptr;
        }
        return std::unique_ptr<Module>(pythonModule);
    }
    if (name == METRICS_MODULE_NAME)
        return std::make_unique<MetricModule>();
    if (name == CAPI_MODULE_NAME)
        return std::make_unique<CAPIModule>(*this);
    if (name == HF_MODEL_PULL_MODULE_NAME)
        return std::make_unique<HfPullModelModule>(*executionEngine);
    if (name == SERVABLES_CONFIG_MANAGER_MODULE_NAME)
        return std::make_unique<ServablesConfigManagerModule>();
    return nullptr;
}

#define INSERT_MODULE(MODULE_NAME, IT_NAME)                                                  \
    {                                                                                        \
        auto module = this->createModule(MODULE_NAME);                                       \
        std::unique_lock lock(modulesMtx);                                                   \
        std::tie(IT_NAME, inserted) = this->modules.emplace(MODULE_NAME, std::move(module)); \
    }                                                                                        \
    if (!inserted)                                                                           \
    return Status(StatusCode::MODULE_ALREADY_INSERTED, MODULE_NAME)

#define START_MODULE(IT_NAME)                \
    status = IT_NAME->second->start(config); \
    if (!status.ok())                        \
        return status;

#define GET_MODULE(MODULE_NAME, IT_NAME)                                                              \
    {                                                                                                 \
        std::shared_lock lock(modulesMtx);                                                            \
        IT_NAME = modules.find(MODULE_NAME);                                                          \
        if (IT_NAME == modules.end()) {                                                               \
            return Status(StatusCode::INTERNAL_ERROR, std::string("Could not find: ") + MODULE_NAME); \
        }                                                                                             \
    }

Status Server::startModules(ovms::Config& config) {
    // The order of starting modules is slightly different from inserting modules
    // due to dependency of modules on each other during runtime
    // To avoid unnecessary runtime calls in eg. prediction we have different order
    // of modules creation than start
    // CAPI module is required for MP to work
    // CAPI should start after SERVABLE is added
    // HTTP depends on GRPC, SERVABLE, METRICS
    // GRPC depends on SERVABLE
    // SERVABLE depends on metrics, python
    // while we want to start the server as quickly as possible to respond with liveness probe
    // that's why we delay starting the servable until the very end while we need to create it before
    // GRPC & REST
    Status status;
    bool inserted = false;
    auto it = modules.end();
    if (config.getServerSettings().serverMode == UNKNOWN_MODE) {
        SPDLOG_ERROR("Server mode is not set.");
        return StatusCode::INTERNAL_ERROR;
    }
    if (config.getServerSettings().serverMode == LIST_MODELS_MODE || config.getServerSettings().serverMode == MODIFY_CONFIG_MODE) {
        INSERT_MODULE(SERVABLES_CONFIG_MANAGER_MODULE_NAME, it);
        START_MODULE(it);
        return status;
    }
    if (config.getServerSettings().serverMode == HF_PULL_MODE) {
        INSERT_MODULE(HF_MODEL_PULL_MODULE_NAME, it);
        START_MODULE(it);
        auto hfModule = dynamic_cast<HfPullModelModule*>(it->second.get());
        status = hfModule->clone();
        return status;
    }
    if (config.getServerSettings().serverMode == CONFIGURE_MODE) {
        MediapipeRuntimeApi runtimeApi(*executionEngine);
        HFSettingsImpl hfSettings = config.getServerSettings().hfSettings;
        std::string modelPath = config.modelPath();
        hfSettings.exportSettings.modelPath = ".";
        status = runtimeApi.createServableConfig(modelPath, hfSettings);
        if (!status.ok()) {
            SPDLOG_ERROR("Failed to create graph config: {}", status.string());
            return status;
        }
        std::cout << "Graph: graph.pbtxt created in: " << modelPath << std::endl;
        return status;
    }

    auto pythonModule = this->createModule(PYTHON_INTERPRETER_MODULE_NAME);
    if (pythonModule == nullptr) {
        SPDLOG_DEBUG("Python runtime library is unavailable. Continuing with Python features disabled.");
    } else {
        // Try to start Python support first; if runtime is not operational,
        // continue without Python-dependent features instead of failing server startup.
        status = pythonModule->start(config);
        if (!status.ok()) {
            SPDLOG_WARN("Python runtime is not operational ({}). Continuing with Python features disabled.", status.string());
        } else {
            if (auto pythonRuntimeApi = dynamic_cast<const PythonRuntimeModuleApi*>(pythonModule.get())) {
                executionEngine->pythonBackend = pythonRuntimeApi->getPythonBackend();
            }
            std::unique_lock lock(modulesMtx);
            std::tie(it, inserted) = this->modules.emplace(PYTHON_INTERPRETER_MODULE_NAME, std::move(pythonModule));
            if (!inserted)
                return Status(StatusCode::MODULE_ALREADY_INSERTED, PYTHON_INTERPRETER_MODULE_NAME);
        }
    }
#if MTR_ENABLED
    INSERT_MODULE(PROFILER_MODULE_NAME, it);
    START_MODULE(it);
#endif
    // It is required to have the metrics module, it is used by ServableManagerModule.
    INSERT_MODULE(METRICS_MODULE_NAME, it);
    START_MODULE(it);

    // we need servable module during GRPC/HTTP requests so create it here
    // but start it later to quickly respond with liveness probe
    INSERT_MODULE(SERVABLE_MANAGER_MODULE_NAME, it);
    INSERT_MODULE(CAPI_MODULE_NAME, it);
    START_MODULE(it);
    INSERT_MODULE(GRPC_SERVER_MODULE_NAME, it);
    START_MODULE(it);
    // if we ever decide not to start GRPC module then we need to implement HTTP responses without using grpc implementations
    if (config.restPort() != 0) {
        INSERT_MODULE(HTTP_SERVER_MODULE_NAME, it);
        START_MODULE(it);
    }
    if (config.getServerSettings().serverMode == HF_PULL_AND_START_MODE) {
        INSERT_MODULE(HF_MODEL_PULL_MODULE_NAME, it);
        START_MODULE(it);
        auto hfModule = dynamic_cast<HfPullModelModule*>(it->second.get());
        status = hfModule->clone();
        // Return only on clone error; otherwise start the rest of modules
        if (!status.ok())
            return status;
    }
    if (config.getServerSettings().serverMode == IN_MEMORY_GRAPH_MODE) {
        // --task with --model_path: create graph in memory without HF download
        MediapipeRuntimeApi runtimeApi(*executionEngine);
        const auto& hfSettings = config.getServerSettings().hfSettings;
        std::string pbtxt;
        status = runtimeApi.createServableConfigInMemory(config.modelPath(), hfSettings, pbtxt);
        if (!status.ok()) {
            SPDLOG_ERROR("Failed to create in-memory graph config: {}", status.string());
            return status;
        }
        config.setInMemoryGraphPbtxt(std::move(pbtxt));
        SPDLOG_INFO("Graph config created in memory from model_path: {}", config.modelPath());
    }
    GET_MODULE(SERVABLE_MANAGER_MODULE_NAME, it);
    START_MODULE(it);
    return status;
}

void Server::ensureModuleShutdown(const std::string& name) {
    std::shared_lock lock(modulesMtx);
    auto it = modules.find(name);
    if (it == modules.end())
        return;
    try {
        it->second->shutdown();
    } catch (const std::exception& e) {
        SPDLOG_ERROR("Exception during shutdown of module: {} - {}", name, e.what());
    } catch (...) {
        SPDLOG_ERROR("Unknown exception during shutdown of module: {}", name);
    }
}

class ModulesShutdownGuard {
    Server& server;

public:
    ModulesShutdownGuard(Server& server) :
        server(server) {}
    ~ModulesShutdownGuard() {
        this->server.shutdownModules();
    }
    ModulesShutdownGuard(const ModulesShutdownGuard&) = delete;
    ModulesShutdownGuard& operator=(const ModulesShutdownGuard&) = delete;
    ModulesShutdownGuard(ModulesShutdownGuard&&) = delete;
    ModulesShutdownGuard& operator=(ModulesShutdownGuard&&) = delete;
};

class OvmsExitGuard {
    Server& server;

public:
    OvmsExitGuard() = delete;
    OvmsExitGuard(const OvmsExitGuard&) = delete;
    OvmsExitGuard& operator=(const OvmsExitGuard&) = delete;
    OvmsExitGuard& operator=(OvmsExitGuard&&) = delete;
    OvmsExitGuard(OvmsExitGuard&&) = delete;
    OvmsExitGuard(Server& server) :
        server(server) { server.setExitStatus(0); }
    ~OvmsExitGuard() { server.setExitStatus(1); }
};

void Server::shutdownModules() {
    // we want very precise order of modules shutdown
    // first we should stop incoming new requests
    ensureModuleShutdown(HF_MODEL_PULL_MODULE_NAME);
    ensureModuleShutdown(GRPC_SERVER_MODULE_NAME);
    ensureModuleShutdown(HTTP_SERVER_MODULE_NAME);
    ensureModuleShutdown(SERVABLE_MANAGER_MODULE_NAME);
    ensureModuleShutdown(PROFILER_MODULE_NAME);
    ensureModuleShutdown(PYTHON_INTERPRETER_MODULE_NAME);
    executionEngine->pythonBackend = nullptr;
    ovms::Config::instance().setInMemoryGraphPbtxt(std::nullopt);
    // we need to be able to quickly start grpc or start it without port
    // this is because the OS can have a delay between freeing up port before it can be requested and used again
    std::shared_lock lock(modulesMtx);
    modules.clear();
}

static int statusToExitCode(const Status& status) {
    if (status.ok()) {
        return OVMS_EX_OK;
    } else if (status == StatusCode::OPTIONS_USAGE_ERROR) {
        return OVMS_EX_USAGE;
    }
    return OVMS_EX_FAILURE;
}

std::variant<std::pair<ServerSettingsImpl, ModelsSettingsImpl>, std::pair<int, std::string>> Server::parseArgs(int argc, char** argv) {
    try {
        auto globalInitStatus = Server::instance().ensureGlobalInit();
        if (!globalInitStatus.ok()) {
            return std::make_pair(OVMS_EX_FAILURE, globalInitStatus.string());
        }
        CLIParser parser;
        ServerSettingsImpl serverSettings;
        ModelsSettingsImpl modelsSettings;
        auto successOrExit = parser.parse(argc, argv);
        // Check for error in parsing
        if (!std::holds_alternative<bool>(successOrExit)) {
            auto printAndExit = std::get<std::pair<int, std::string>>(successOrExit);
            return printAndExit;
        }
        parser.prepare(&serverSettings, &modelsSettings);
        return std::make_pair(serverSettings, modelsSettings);
    } catch (const std::exception& e) {
        return std::make_pair(OVMS_EX_USAGE, e.what());
    }
}

int Server::startServerFromSettings(ServerSettingsImpl& serverSettings, ModelsSettingsImpl& modelsSettings) {
    OvmsExitGuard exitStatusGuard(*this);
    installSignalHandlers();
    int result = OVMS_EX_OK;

    try {
        Status ret = startFromSettings(&serverSettings, &modelsSettings);
        ModulesShutdownGuard shutdownGuard(*this);
        if (!ret.ok()) {
            return statusToExitCode(ret);
        }
        while (!getShutdownStatus() &&
               (serverSettings.serverMode == HF_PULL_AND_START_MODE || serverSettings.serverMode == SERVING_MODELS_MODE || serverSettings.serverMode == IN_MEMORY_GRAPH_MODE)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    } catch (const std::exception& e) {
        SPDLOG_ERROR("Exception; {}", e.what());
        result = OVMS_EX_FAILURE;
        return result;
    }

    return EXIT_SUCCESS;
}

// OVMS Start
int Server::start(int argc, char** argv) {
    auto paramsOrExit = parseArgs(argc, argv);
    // Check for error in parsing
    if (std::holds_alternative<std::pair<int, std::string>>(paramsOrExit)) {
        auto printAndExit = std::get<std::pair<int, std::string>>(paramsOrExit);
        if (printAndExit.first > 0) {
            std::cerr << printAndExit.second;
        } else {
            std::cout << printAndExit.second;
        }
        exit(printAndExit.first);
    }
    std::pair<ovms::ServerSettingsImpl, ovms::ModelsSettingsImpl> parameters = std::get<std::pair<ovms::ServerSettingsImpl, ovms::ModelsSettingsImpl>>(paramsOrExit);
    return startServerFromSettings(parameters.first, parameters.second);
}

// C-API Start
Status Server::startFromSettings(ServerSettingsImpl* serverSettings, ModelsSettingsImpl* modelsSettings) {
    try {
        std::unique_lock lock{this->startMtx, std::defer_lock};
        auto locked = lock.try_lock();
        if (!locked) {
            SPDLOG_ERROR("Cannot start OVMS - server is already starting");
            return StatusCode::SERVER_ALREADY_STARTING;
        }
        auto globalInitStatus = ensureGlobalInit();
        if (!globalInitStatus.ok()) {
            return globalInitStatus;
        }
        std::unique_lock lockModules(modulesMtx);
        if (!modules.empty()) {
            SPDLOG_ERROR("Cannot start OVMS - server is already live");
            return StatusCode::SERVER_ALREADY_STARTED;
        }
        lockModules.unlock();
        auto& config = ovms::Config::instance();
        if (!config.parse(serverSettings, modelsSettings))
            return StatusCode::OPTIONS_USAGE_ERROR;
        configure_logger(config.logLevel(), config.logPath());
        if (serverSettings->serverMode == HF_PULL_AND_START_MODE || serverSettings->serverMode == SERVING_MODELS_MODE)
            logConfig(config);
        return this->startModules(config);
    } catch (std::exception& e) {
        SPDLOG_ERROR("Exception catch: {} - will now terminate.", e.what());
        return Status(StatusCode::INTERNAL_ERROR, e.what());
    } catch (...) {
        SPDLOG_ERROR("Unknown exception catch - will now terminate.");
        return StatusCode::INTERNAL_ERROR;
    }
}
}  // namespace ovms
