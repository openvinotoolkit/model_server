//*****************************************************************************
// Copyright 2020 Intel Corporation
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
#include "logging.hpp"

#include <mutex>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <vector>

#include "src/utils/env_guard.hpp"

namespace ovms {

std::shared_ptr<spdlog::logger> gcs_logger = std::make_shared<spdlog::logger>("gcs");
std::shared_ptr<spdlog::logger> azurestorage_logger = std::make_shared<spdlog::logger>("azurestorage");
std::shared_ptr<spdlog::logger> s3_logger = std::make_shared<spdlog::logger>("s3");
std::shared_ptr<spdlog::logger> modelmanager_logger = std::make_shared<spdlog::logger>("modelmanager");
std::shared_ptr<spdlog::logger> dag_executor_logger = std::make_shared<spdlog::logger>("dag_executor");
std::shared_ptr<spdlog::logger> capi_logger = std::make_shared<spdlog::logger>("C-API");
#ifdef OVMS_BUILD_WITH_WEBRTC
std::shared_ptr<spdlog::logger> webrtc_logger = std::make_shared<spdlog::logger>("webrtc");
#endif
#if (MEDIAPIPE_DISABLE == 0)
std::shared_ptr<spdlog::logger> mediapipe_logger = std::make_shared<spdlog::logger>("mediapipe");
std::shared_ptr<spdlog::logger> llm_executor_logger = std::make_shared<spdlog::logger>("llm_executor");
std::shared_ptr<spdlog::logger> llm_calculator_logger = std::make_shared<spdlog::logger>("llm_calculator");
std::shared_ptr<spdlog::logger> s2t_calculator_logger = std::make_shared<spdlog::logger>("s2t_calculator");
std::shared_ptr<spdlog::logger> t2s_calculator_logger = std::make_shared<spdlog::logger>("t2s_calculator");
std::shared_ptr<spdlog::logger> embeddings_calculator_logger = std::make_shared<spdlog::logger>("embeddings_calculator");
std::shared_ptr<spdlog::logger> rerank_calculator_logger = std::make_shared<spdlog::logger>("rerank_calculator");
#endif
#if (OV_TRACE == 1)
std::shared_ptr<spdlog::logger> ov_logger = std::make_shared<spdlog::logger>("openvino");
#endif
const std::string default_pattern = "[%Y-%m-%d %T.%e][%t][%n][%l][%s:%#] %v";

static void set_log_level(const std::string& log_level, std::shared_ptr<spdlog::logger> logger) {
    logger->set_level(spdlog::level::info);
    if (!log_level.empty()) {
        if (log_level == "DEBUG") {
            logger->set_level(spdlog::level::debug);
            logger->flush_on(spdlog::level::debug);
        } else if (log_level == "ERROR") {
            logger->set_level(spdlog::level::err);
            logger->flush_on(spdlog::level::err);
        } else if (log_level == "WARNING") {
            logger->set_level(spdlog::level::warn);
            logger->flush_on(spdlog::level::warn);
        } else if (log_level == "TRACE") {
            logger->set_level(spdlog::level::trace);
            logger->flush_on(spdlog::level::trace);
        }
    }
}

static void register_loggers(const std::string& log_level, std::vector<spdlog::sink_ptr> sinks) {
    auto serving_logger = std::make_shared<spdlog::logger>("serving", begin(sinks), end(sinks));
    serving_logger->set_pattern(default_pattern);
    gcs_logger->set_pattern(default_pattern);
    azurestorage_logger->set_pattern(default_pattern);
    s3_logger->set_pattern(default_pattern);
    modelmanager_logger->set_pattern(default_pattern);
    dag_executor_logger->set_pattern(default_pattern);
    capi_logger->set_pattern(default_pattern);
#ifdef OVMS_BUILD_WITH_WEBRTC
    webrtc_logger->set_pattern(default_pattern);
#endif
#if (MEDIAPIPE_DISABLE == 0)
    mediapipe_logger->set_pattern(default_pattern);
    llm_executor_logger->set_pattern(default_pattern);
    llm_calculator_logger->set_pattern(default_pattern);
    s2t_calculator_logger->set_pattern(default_pattern);
    t2s_calculator_logger->set_pattern(default_pattern);
    rerank_calculator_logger->set_pattern(default_pattern);
    embeddings_calculator_logger->set_pattern(default_pattern);
#endif
#if (OV_TRACE == 1)
    ov_logger->set_pattern(default_pattern);
#endif
    for (auto& sink : sinks) {
        gcs_logger->sinks().push_back(sink);
        azurestorage_logger->sinks().push_back(sink);
        s3_logger->sinks().push_back(sink);
        modelmanager_logger->sinks().push_back(sink);
        dag_executor_logger->sinks().push_back(sink);
        capi_logger->sinks().push_back(sink);
#ifdef OVMS_BUILD_WITH_WEBRTC
        webrtc_logger->sinks().push_back(sink);
#endif
#if (MEDIAPIPE_DISABLE == 0)
        mediapipe_logger->sinks().push_back(sink);
        llm_executor_logger->sinks().push_back(sink);
        llm_calculator_logger->sinks().push_back(sink);
        s2t_calculator_logger->sinks().push_back(sink);
        t2s_calculator_logger->sinks().push_back(sink);
        rerank_calculator_logger->sinks().push_back(sink);
        embeddings_calculator_logger->sinks().push_back(sink);
#endif
#if (OV_TRACE == 1)
        ov_logger->sinks().push_back(sink);
#endif
    }
    set_log_level(log_level, serving_logger);
    set_log_level(log_level, gcs_logger);
    set_log_level(log_level, azurestorage_logger);
    set_log_level(log_level, s3_logger);
    set_log_level(log_level, modelmanager_logger);
    set_log_level(log_level, dag_executor_logger);
    set_log_level(log_level, capi_logger);
#ifdef OVMS_BUILD_WITH_WEBRTC
    set_log_level(log_level, webrtc_logger);
#endif
#if (MEDIAPIPE_DISABLE == 0)
    set_log_level(log_level, mediapipe_logger);
    set_log_level(log_level, llm_executor_logger);
    set_log_level(log_level, llm_calculator_logger);
    set_log_level(log_level, s2t_calculator_logger);
    set_log_level(log_level, t2s_calculator_logger);
    set_log_level(log_level, rerank_calculator_logger);
    set_log_level(log_level, embeddings_calculator_logger);
#endif
#if (OV_TRACE == 1)
    set_log_level(log_level, ov_logger);
#endif
    spdlog::set_default_logger(serving_logger);
}

static void adopt_default_logger_settings(std::shared_ptr<spdlog::logger> logger,
    const std::shared_ptr<spdlog::logger>& defaultLogger) {
    if (logger == nullptr || defaultLogger == nullptr) {
        return;
    }

    if (logger->sinks().empty()) {
        logger->sinks() = defaultLogger->sinks();
    }
    logger->set_pattern(default_pattern);
    logger->set_level(defaultLogger->level());
}

void initialize_named_loggers_from_default() {
    static std::once_flag initNamedLoggersFlag;
    std::call_once(initNamedLoggersFlag, []() {
        auto defaultLogger = spdlog::default_logger();
        if (defaultLogger == nullptr || defaultLogger->sinks().empty()) {
            return;
        }

        adopt_default_logger_settings(gcs_logger, defaultLogger);
        adopt_default_logger_settings(azurestorage_logger, defaultLogger);
        adopt_default_logger_settings(s3_logger, defaultLogger);
        adopt_default_logger_settings(modelmanager_logger, defaultLogger);
        adopt_default_logger_settings(dag_executor_logger, defaultLogger);
        adopt_default_logger_settings(capi_logger, defaultLogger);
#ifdef OVMS_BUILD_WITH_WEBRTC
        adopt_default_logger_settings(webrtc_logger, defaultLogger);
#endif
#if (MEDIAPIPE_DISABLE == 0)
        adopt_default_logger_settings(mediapipe_logger, defaultLogger);
        adopt_default_logger_settings(llm_executor_logger, defaultLogger);
        adopt_default_logger_settings(llm_calculator_logger, defaultLogger);
        adopt_default_logger_settings(s2t_calculator_logger, defaultLogger);
        adopt_default_logger_settings(t2s_calculator_logger, defaultLogger);
        adopt_default_logger_settings(embeddings_calculator_logger, defaultLogger);
        adopt_default_logger_settings(rerank_calculator_logger, defaultLogger);
#endif
#if (OV_TRACE == 1)
        adopt_default_logger_settings(ov_logger, defaultLogger);
#endif
    });
}

void configure_logger(const std::string& log_level, const std::string& log_path) {
    static bool wasRun = false;
    if (wasRun) {
        SPDLOG_WARN("Tried to configure loggers twice. Keeping previous settings.");
        return;
    }
    wasRun = true;
    std::vector<spdlog::sink_ptr> sinks;
    sinks.push_back(std::make_shared<spdlog::sinks::stdout_sink_st>());
    if (!log_path.empty()) {
        sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_path));
    }
    register_loggers(log_level, sinks);
    const int OVMS_SPDLOG_FLUSH_EVERY_SECONDS = 1;
    spdlog::flush_every(std::chrono::seconds(OVMS_SPDLOG_FLUSH_EVERY_SECONDS));
    // Keep glog-based dependencies aligned with OVMS log level without direct glog API usage.
    if (log_level == "DEBUG" || log_level == "TRACE") {
        SetEnvironmentVar("GLOG_minloglevel", "0");
    } else if (log_level == "WARNING") {
        SetEnvironmentVar("GLOG_minloglevel", "1");
    } else {
        SetEnvironmentVar("GLOG_minloglevel", "2");
    }
    if (log_level == "DEBUG" || log_level == "TRACE") {
        SetEnvironmentVar("OPENVINO_LOG_LEVEL", "4");
    }
}

}  // namespace ovms
