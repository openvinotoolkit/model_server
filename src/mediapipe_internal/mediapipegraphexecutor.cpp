//*****************************************************************************
// Copyright 2023 Intel Corporation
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
#include "mediapipegraphexecutor.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "graph_executor_constants.hpp"

#pragma warning(push)
#pragma warning(disable : 4324 6001 6385 6386 6326 6011 4309 4005 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator_graph.h"
#pragma GCC diagnostic pop
#pragma warning(pop)

#include "src/llm/execution_context_utils.hpp"

namespace ovms {

// Without a graph queue every request runs a graph of its own, but the LLM execution context holders in
// sidePacketMaps are the ones of the graph definition, shared by every executor made from it. Two requests running
// at the same time would set, read and reset the same holder: the calculator of one request picks up the context of
// the other (swapped or mixed answers) or finds it reset (request failure). Each executor of this path gets holders
// of its own. The queue path does not use these holders: every graph in the queue has its own.
static void usePrivateLlmExecutionContextHolders(GenAiExecutionContextMap& executionContextMap) {
    for (auto& [nodeName, holder] : executionContextMap) {
        holder = std::make_shared<GenAiExecutionContextHolder>();
    }
}

MediapipeGraphExecutor::MediapipeGraphExecutor(
    const std::string& name,
    const std::string& version,
    const ::mediapipe::CalculatorGraphConfig& config,
    stream_types_mapping_t inputTypes,
    stream_types_mapping_t outputTypes,
    std::vector<std::string> inputNames,
    std::vector<std::string> outputNames,
    const GraphSidePackets& sidePacketMaps,
    PythonBackend* pythonBackend,
    MediapipeServableMetricReporter* mediapipeServableMetricReporter,
    GraphIdGuard&& guard,
    std::shared_ptr<std::atomic<int64_t>> activeInferenceCount,
    std::shared_ptr<std::atomic<int64_t>> lastActivityTimeNs) :
    name(name),
    version(version),
    config(config),
    inputTypes(std::move(inputTypes)),
    outputTypes(std::move(outputTypes)),
    inputNames(std::move(inputNames)),
    outputNames(std::move(outputNames)),
    sidePacketMaps(sidePacketMaps),
    pythonBackend(pythonBackend),
    currentStreamTimestamp(::mediapipe::Timestamp(STARTING_TIMESTAMP_VALUE)),
    mediapipeServableMetricReporter(mediapipeServableMetricReporter),
    guard(std::move(guard)),
    activeInferenceGuard(activeInferenceCount
                             ? std::optional<ActiveInferenceGuard>(ActiveInferenceGuard(std::move(activeInferenceCount), std::move(lastActivityTimeNs)))
                             : std::nullopt) {}
MediapipeGraphExecutor::MediapipeGraphExecutor(
    const std::string& name,
    const std::string& version,
    const ::mediapipe::CalculatorGraphConfig& config,
    stream_types_mapping_t inputTypes,
    stream_types_mapping_t outputTypes,
    std::vector<std::string> inputNames,
    std::vector<std::string> outputNames,
    const GraphSidePackets& sidePacketMaps,
    PythonBackend* pythonBackend,
    MediapipeServableMetricReporter* mediapipeServableMetricReporter,
    std::shared_ptr<std::atomic<int64_t>> activeInferenceCount,
    std::shared_ptr<std::atomic<int64_t>> lastActivityTimeNs) :
    name(name),
    version(version),
    config(config),
    inputTypes(std::move(inputTypes)),
    outputTypes(std::move(outputTypes)),
    inputNames(std::move(inputNames)),
    outputNames(std::move(outputNames)),
    sidePacketMaps(sidePacketMaps),
    pythonBackend(pythonBackend),
    currentStreamTimestamp(::mediapipe::Timestamp(STARTING_TIMESTAMP_VALUE)),
    mediapipeServableMetricReporter(mediapipeServableMetricReporter),
    activeInferenceGuard(activeInferenceCount
                             ? std::optional<ActiveInferenceGuard>(ActiveInferenceGuard(std::move(activeInferenceCount), std::move(lastActivityTimeNs)))
                             : std::nullopt) {
    usePrivateLlmExecutionContextHolders(this->sidePacketMaps.genAiExecutionContextMap);
}

}  // namespace ovms
