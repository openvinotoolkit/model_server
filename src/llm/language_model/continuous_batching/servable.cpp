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

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../logging.hpp"
#include "../../../status.hpp"

#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 4005 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator.pb.h"
#include "mediapipe/framework/port/ret_check.h"
#pragma GCC diagnostic pop
#pragma warning(pop)

#include "../../../http_payload.hpp"
#include "../../../mediapipe_internal/mediapipe_utils.hpp"
#include "../../apis/openai_completions.hpp"
#include "../../text_utils.hpp"
#include "llm_executor.hpp"
#include "servable.hpp"
#include "../../../metrics/llm_metric_reporter.hpp"

namespace ovms {

namespace {

template <typename Pipeline, typename Config, typename = void>
struct HasCacheRetentionLifecycle : std::false_type {};

template <typename Pipeline, typename Config>
struct HasCacheRetentionLifecycle<Pipeline, Config, std::void_t<decltype(std::declval<Pipeline&>().get_prefix_cache().release_retention(std::declval<const std::string&>())), decltype(std::declval<Pipeline&>().get_prefix_cache().update_retention(*std::declval<Config&>().cache_retention))>> : std::true_type {};

template <typename Pipeline, typename Config>
absl::Status applyExecutionPlanImpl(Pipeline&, const Config&, const ExecutionPlan&, std::false_type) {
    return absl::InvalidArgumentError("Cache retention is not supported by this GenAI build");
}

template <typename Pipeline, typename Config>
absl::Status applyExecutionPlanImpl(Pipeline& pipeline, const Config& config, const ExecutionPlan& plan, std::true_type) {
    if (plan.action == ExecutionPlanAction::EVICT) {
        pipeline.get_prefix_cache().release_retention(plan.planId);
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Released prefix cache retention for plan '{}'", plan.planId);
    } else if (plan.action == ExecutionPlanAction::RETAIN) {
        if (!config.cache_retention.has_value()) {
            return absl::InternalError("Execution plan cache retention was not configured");
        }
        pipeline.get_prefix_cache().update_retention(*config.cache_retention);
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Updated prefix cache retention for plan '{}'", plan.planId);
    }
    return absl::OkStatus();
}

template <typename Pipeline, typename Config>
absl::Status applyExecutionPlan(Pipeline& pipeline, const Config& config, const ExecutionPlan& plan) {
    return applyExecutionPlanImpl(pipeline, config, plan, HasCacheRetentionLifecycle<Pipeline, const Config>{});
}

RequestMetricsSnapshot makeRequestMetricsSnapshot(ov::genai::PerfMetrics& perfMetrics) {
    const double ttftMilliseconds = perfMetrics.get_ttft().mean;
    return {
        perfMetrics.get_num_input_tokens(),
        perfMetrics.get_num_generated_tokens(),
        ttftMilliseconds,
        perfMetrics.get_tpot().mean};
}

}  // namespace

bool ContinuousBatchingServable::canRecordCompletedRequestMetrics(const GenAiServableExecutionContext& executionContext) const {
    const auto& cbExecutionContext = static_cast<const ContinuousBatchingServableExecutionContext&>(executionContext);
    const auto& metricReporter = properties->metricReporter;
    return metricReporter &&
           metricReporter->hasAnyCompletionMetricsEnabled() &&
           executionContext.perfMetrics &&
           !cbExecutionContext.completedMetricsRecorded;
}

void ContinuousBatchingServable::recordCompletedRequestMetrics(GenAiServableExecutionContext& executionContext) {
    auto& cbExecutionContext = static_cast<ContinuousBatchingServableExecutionContext&>(executionContext);
    const auto& metricReporter = properties->metricReporter;
    // Called only on successful completion; partial output from cancelled/failed requests is not accounted for.
    cbExecutionContext.completedMetricsRecorded = true;
    if (metricReporter->hasCompletedRequestMetricsEnabled()) {
        metricReporter->observeCompletedRequest(makeRequestMetricsSnapshot(*executionContext.perfMetrics));
    }
}

absl::Status ContinuousBatchingServable::validateEndpoint(Endpoint endpoint) const {
    if (endpoint == Endpoint::TRANSCRIPTIONS) {
        return absl::InvalidArgumentError("This servable does not support audio transcriptions");
    }
    return absl::OkStatus();
}

void ContinuousBatchingServable::logPerfMetrics(ov::genai::PerfMetrics& perfMetrics) {
    const size_t inputTokenCount = perfMetrics.get_num_input_tokens();
    const size_t outputTokenCount = perfMetrics.get_num_generated_tokens();
    // GenerationHandle metrics are scoped to this request; TTFT contains one sample.
    const double ttftMs = perfMetrics.get_ttft().mean;
    const double prefillSpeedTps = calculatePrefillSpeed(inputTokenCount, ttftMs);

    SPDLOG_LOGGER_DEBUG(
        llm_calculator_logger,
        "Request processing metrics | input_token_count: {} | output_token_count: {} | total_token_count: {} | ttft_ms: {:.3f} | prefill_speed_tps: {:.3f}",
        inputTokenCount,
        outputTokenCount,
        inputTokenCount + outputTokenCount,
        ttftMs,
        prefillSpeedTps);
}

void ContinuousBatchingServable::notifyExecutorThread() {
    SPDLOG_LOGGER_TRACE(llm_calculator_logger, "Notifying executor thread");
    if (properties->llmExecutorWrapper == nullptr) {
        SPDLOG_LOGGER_ERROR(llm_calculator_logger, "LLMExecutorWrapper is not initialized");
        return;
    }
    properties->llmExecutorWrapper->notifyNewRequestArrived();
}

void ContinuousBatchingServable::stopGenerationOnResponseError(const std::shared_ptr<ContinuousBatchingServableExecutionContext>& executionContext) {
    if (executionContext->generationHandle) {
        executionContext->generationHandle->stop();
    }
}

absl::Status ContinuousBatchingServable::addRequestToPipeline(std::shared_ptr<ContinuousBatchingServableExecutionContext>& executionContext) {
    // Additional validation for big prompt and setting without dynamic split fuse (GenAI checks it during scheduling which is too late for us)
    if (executionContext->pipelineInput.inputIds.get_size() > properties->schedulerConfig.max_num_batched_tokens && properties->schedulerConfig.dynamic_split_fuse == false) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Received request with more tokens than max_num_batch_tokens {} > {}. Without dynamic split fuse on, such request is invalid",
            executionContext->pipelineInput.inputIds.get_size(), properties->schedulerConfig.max_num_batched_tokens);
        return absl::InvalidArgumentError("Input length exceeds pipeline capabilities: " + std::to_string(executionContext->pipelineInput.inputIds.get_size()) +
                                          " > " + std::to_string(properties->schedulerConfig.max_num_batched_tokens));
    }
    executionContext->generationHandle = properties->pipeline->add_request(currentRequestId++,
        executionContext->pipelineInput.inputIds,
        executionContext->pipelineInput.generationConfig);
    return absl::OkStatus();
}

// Node resources interface start
std::shared_ptr<GenAiServableExecutionContext> ContinuousBatchingServable::createExecutionContext() {
    return std::make_shared<ContinuousBatchingServableExecutionContext>();
}

std::shared_ptr<GenAiServableProperties> ContinuousBatchingServable::getProperties() {
    return properties;
}

absl::Status ContinuousBatchingServable::scheduleExecution(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto cbExecutionContext = std::static_pointer_cast<ContinuousBatchingServableExecutionContext>(executionContext);
    if (cbExecutionContext->payload.client->isDisconnected()) {
        return absl::CancelledError();
    }

    const auto& request = cbExecutionContext->apiHandler->getRequest();
    if (request.executionPlan.has_value()) {
        const auto& plan = *request.executionPlan;
        try {
            auto status = applyExecutionPlan(*properties->pipeline, cbExecutionContext->pipelineInput.generationConfig, plan);
            if (!status.ok()) {
                return status;
            }
        } catch (const std::exception& exception) {
            SPDLOG_LOGGER_ERROR(llm_calculator_logger, "Failed to apply execution plan: {}", exception.what());
            return absl::InternalError("Failed to apply execution plan cache retention");
        }
    }

    auto status = addRequestToPipeline(cbExecutionContext);
    if (!status.ok()) {
        return status;
    }

    cbExecutionContext->payload.client->registerDisconnectionCallback([genHandle = cbExecutionContext->generationHandle]() {
        genHandle->stop();
    });
    notifyExecutorThread();

    return absl::OkStatus();
}

// This should probably be moved to GenAI
static ov::genai::GenerationOutput prepareEmptyStopReasonOutput() {
    static ov::genai::GenerationOutput out = {
        std::vector<int64_t>(),  // generated_ids
        std::vector<float>(),    // generated_log_probs
        0.0f,                    // score
        ov::genai::GenerationFinishReason::STOP};
    return out;
}

absl::Status ContinuousBatchingServable::readCompleteExecutionResults(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto cbExecutionContext = std::static_pointer_cast<ContinuousBatchingServableExecutionContext>(executionContext);
    if (cbExecutionContext->payload.client->isDisconnected()) {
        return absl::CancelledError();
    }

    cbExecutionContext->generationOutputs = cbExecutionContext->generationHandle->read_all();
    const auto generationStatus = cbExecutionContext->generationHandle->get_status();
    if (generationStatus == ov::genai::GenerationStatus::STOP || generationStatus == ov::genai::GenerationStatus::CANCEL) {
        return absl::CancelledError();
    }
    if (cbExecutionContext->generationOutputs.size() == 0) {
        cbExecutionContext->generationOutputs = {prepareEmptyStopReasonOutput()};
    }
    executionContext->perfMetrics = std::make_unique<ov::genai::PerfMetrics>(cbExecutionContext->generationHandle->get_perf_metrics());
    return absl::OkStatus();
}

absl::Status ContinuousBatchingServable::readPartialExecutionResults(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto cbExecutionContext = std::static_pointer_cast<ContinuousBatchingServableExecutionContext>(executionContext);
    if (cbExecutionContext->payload.client->isDisconnected()) {
        return absl::CancelledError();
    }
    // Streaming scenario
    // Each iteration is single execution of Process() method in the calculator
    const auto generationStatus = cbExecutionContext->generationHandle->get_status();
    if (generationStatus == ov::genai::GenerationStatus::STOP || generationStatus == ov::genai::GenerationStatus::CANCEL) {
        return absl::CancelledError();
    }

    if (cbExecutionContext->generationHandle->get_status() == ov::genai::GenerationStatus::RUNNING || cbExecutionContext->generationHandle->can_read()) {
        // Subsequent iteration
        OVMS_PROFILE_SCOPE("Generation of subsequent streaming response");
        ov::genai::GenerationOutputs generationOutputs = cbExecutionContext->generationHandle->read();
        const auto statusAfterRead = cbExecutionContext->generationHandle->get_status();
        if (statusAfterRead == ov::genai::GenerationStatus::STOP || statusAfterRead == ov::genai::GenerationStatus::CANCEL) {
            return absl::CancelledError();
        } else {
            RET_CHECK(generationOutputs.size() <= 1);
            if (generationOutputs.size() == 0) {
                cbExecutionContext->generationOutputs = {prepareEmptyStopReasonOutput()};
            } else {
                cbExecutionContext->generationOutputs = {generationOutputs.begin()->second};
            }
            if (cbExecutionContext->generationOutputs[0].finish_reason != ov::genai::GenerationFinishReason::NONE) {
                executionContext->perfMetrics = std::make_unique<ov::genai::PerfMetrics>(cbExecutionContext->generationHandle->get_perf_metrics());
            }
        }
    }
    return absl::OkStatus();
}

absl::Status ContinuousBatchingServable::prepareCompleteResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto status = GenAiServable::prepareCompleteResponse(executionContext);
    if (status.ok() && canRecordCompletedRequestMetrics(*executionContext)) {
        recordCompletedRequestMetrics(*executionContext);
    }
    if (status.ok() && executionContext->perfMetrics && llm_calculator_logger->should_log(spdlog::level::debug)) {
        logPerfMetrics(*executionContext->perfMetrics);
    }
    return status;
}

absl::Status ContinuousBatchingServable::preparePartialResponse(std::shared_ptr<GenAiServableExecutionContext>& executionContext) {
    auto status = GenAiServable::preparePartialResponse(executionContext);
    if (!status.ok()) {
        stopGenerationOnResponseError(std::static_pointer_cast<ContinuousBatchingServableExecutionContext>(executionContext));
        return status;
    }
    if (!executionContext->sendLoopbackSignal && canRecordCompletedRequestMetrics(*executionContext)) {
        recordCompletedRequestMetrics(*executionContext);
    }
    if (status.ok() &&
        !executionContext->sendLoopbackSignal &&
        executionContext->perfMetrics &&
        llm_calculator_logger->should_log(spdlog::level::debug)) {
        logPerfMetrics(*executionContext->perfMetrics);
    }
    return status;
}

}  // namespace ovms
