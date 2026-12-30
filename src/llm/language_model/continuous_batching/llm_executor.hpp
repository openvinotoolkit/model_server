//*****************************************************************************
// Copyright 2024 Intel Corporation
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

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include <openvino/genai/continuous_batching_pipeline.hpp>

#include "../../../executor_failure.hpp"
#include "../../../logging.hpp"
#include "../../../metrics/llm_metric_reporter.hpp"
#include "../../../profiler.hpp"

namespace ovms {
struct LLMExecutor {
    bool isDynamicKVCache;
    // For logging purposes we could have more information about graph and node here
    std::mutex mutex;
    std::condition_variable cv;
    ExecutorFailureState failure;
    std::shared_ptr<ov::genai::ContinuousBatchingPipeline> pipe = nullptr;
    std::shared_ptr<LLMMetricReporter> metricReporter;

    LLMExecutor(std::shared_ptr<ov::genai::ContinuousBatchingPipeline> pipe, bool isDynamicKVCacheSet,
        std::shared_ptr<LLMMetricReporter> metricReporter) :
        isDynamicKVCache(isDynamicKVCacheSet),
        pipe(std::move(pipe)),
        metricReporter(std::move(metricReporter)) {}

    bool hasRequests() {
        return (pipe->has_non_finished_requests());
    }

    void step() {
        OVMS_PROFILE_FUNCTION();
        pipe->step();
    }

    void publishPipelineMetrics(bool idle, bool refreshCacheGauges) {
        constexpr size_t IDLE_SCHEDULED_REQUESTS = 0;
        if (!metricReporter) {
            return;
        }

        const bool updateCacheUtilization = refreshCacheGauges && metricReporter->isCacheUtilizationEnabled();
        const bool updateCacheSize = refreshCacheGauges && metricReporter->isCacheSizeEnabled();
        const bool updateScheduledRequests = metricReporter->isScheduledRequestsEnabled();
        if (!updateCacheUtilization && !updateCacheSize && !updateScheduledRequests) {
            return;
        }

        const ov::genai::PipelineMetrics& metrics = pipe->get_metrics();
        if (updateCacheUtilization) {
            metricReporter->setCacheUtilization(metrics.cache_usage);
        }
        if (updateCacheSize) {
            metricReporter->setCacheSizeBytes(metrics.kv_cache_size_in_bytes);
        }
        if (updateScheduledRequests) {
            metricReporter->setScheduledRequests(idle ? IDLE_SCHEDULED_REQUESTS : metrics.scheduled_requests);
        }
    }

    void waitForRequests(std::atomic<bool>* receivedEndSignal) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this, receivedEndSignal] { return (pipe->has_non_finished_requests() || *receivedEndSignal); });
    }

    void notify() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.notify_one();
    }

    std::string formatCacheInfo(float cacheUsage, size_t cacheBytes, bool isCacheDynamic) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);
        if (isCacheDynamic) {
            oss << "type: dynamic, cache usage: " << cacheUsage << "% of " << formatBytes(cacheBytes);
        } else {
            oss << "type: static, cache usage: " << cacheUsage << "% of " << formatBytes(cacheBytes);
        }

        return oss.str();
    }

    std::string formatBytes(size_t bytes) {
        const double KB = 1024.0;
        const double MB = KB * 1024.0;
        const double GB = MB * 1024.0;
        const double TB = GB * 1024.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1);

        if (bytes >= TB)
            oss << (bytes / TB) << " TB";
        else if (bytes >= GB)
            oss << (bytes / GB) << " GB";
        else if (bytes >= MB)
            oss << (bytes / MB) << " MB";
        else if (bytes >= KB)
            oss << (bytes / KB) << " KB";
        else
            oss << bytes << " B";

        return oss.str();
    }

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
    void printMetrics() {
        ov::genai::PipelineMetrics metrics = pipe->get_metrics();
        SPDLOG_LOGGER_INFO(llm_executor_logger, "All requests: {}; Scheduled requests: {}; Cache {};",
            metrics.requests, metrics.scheduled_requests, formatCacheInfo(metrics.cache_usage, metrics.kv_cache_size_in_bytes, this->isDynamicKVCache));
    }
};
#pragma GCC diagnostic pop

template <typename ExecutorT>
void runLLMExecutorLoop(ExecutorT& executor, std::atomic<bool>& receivedEndSignal) {
    constexpr uint8_t metricsEveryNumberOfSteps = 10;
    uint8_t stepCounter = 0;
    // Metrics are not critical for generation. Only the first error is a warning, so a permanent one does not flood the log.
    auto metricsErrorLevel = spdlog::level::warn;
    const auto reportMetrics = [&executor, &metricsErrorLevel](bool idle, bool refreshCacheGauges, bool print) {
        try {
            executor.publishPipelineMetrics(idle, refreshCacheGauges);
            if (print) {
                executor.printMetrics();
            }
        } catch (const std::exception& e) {
            SPDLOG_LOGGER_CALL(llm_executor_logger, metricsErrorLevel, "Reporting LLM executor metrics failed: {}. Next errors are logged on debug level.", e.what());
            metricsErrorLevel = spdlog::level::debug;
        }
    };
    try {
        while (!receivedEndSignal) {
            if (executor.hasRequests()) {
                executor.step();
                const bool everyNthStep = ++stepCounter == metricsEveryNumberOfSteps;
                if (everyNthStep) {
                    stepCounter = 0;
                }
                reportMetrics(false, everyNthStep, everyNthStep);
            } else {
                reportMetrics(true, true, false);
                SPDLOG_LOGGER_INFO(llm_executor_logger, "All requests: {}; Scheduled requests: {};", 0, 0);
                executor.waitForRequests(&receivedEndSignal);
            }
        }
    } catch (const std::exception& e) {
        // GenAI fails the handles of all active requests when the pipeline fails, so there is no queue to drain here.
        failExecutor(llm_executor_logger, executor.failure, e.what());
    } catch (...) {
        failExecutor(llm_executor_logger, executor.failure, "unknown error");
    }
}

class LLMExecutorWrapper {
    LLMExecutor llmExecutor;
    std::thread llmExecutorThread;
    std::atomic<bool> finishExecutorThread = false;

    static void run(LLMExecutor* llmExecutor, std::atomic<bool>* receivedEndSignal) {
        runLLMExecutorLoop(*llmExecutor, *receivedEndSignal);
    }

public:
    LLMExecutorWrapper(std::shared_ptr<ov::genai::ContinuousBatchingPipeline> pipe, bool isDynamicKVCache = false,
        std::shared_ptr<LLMMetricReporter> metricReporter = nullptr) :
        llmExecutor(std::move(pipe), isDynamicKVCache, std::move(metricReporter)) {
        llmExecutorThread = std::thread(LLMExecutorWrapper::run, &llmExecutor, &finishExecutorThread);
    }

    ~LLMExecutorWrapper() {
        finishExecutorThread = true;
        llmExecutor.notify();
        llmExecutorThread.join();
        // Series outlive the pipeline, so its state gauges must not keep the last published values.
        // The reporter ignores this reset if a replacement pipeline already owns the gauges.
        if (llmExecutor.metricReporter) {
            llmExecutor.metricReporter->resetCacheAndScheduledRequestsGauges();
        }
    }

    void notifyNewRequestArrived() {
        llmExecutor.notify();
    }

    bool isFailed() const {
        return llmExecutor.failure.isFailed();
    }

    std::string failureReason() const {
        return llmExecutor.failure.getReason();
    }
};

}  // namespace ovms
