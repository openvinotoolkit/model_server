//*****************************************************************************
// Copyright 2026 Intel Corporation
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

#include "src/mediapipe_internal/graph_side_packets.hpp"
#include "src/status.hpp"

namespace ovms {

Status initializeLlmExecutionContexts(const GenAiServableMap& servableMap, GenAiExecutionContextMap& executionContextMap);
void resetLlmExecutionContexts(GenAiExecutionContextMap& executionContextMap);

// Resets LLM execution contexts on scope exit, after the graph finished processing the request.
class LlmExecutionContextsScope {
    GenAiExecutionContextMap& executionContextMap;

public:
    explicit LlmExecutionContextsScope(GenAiExecutionContextMap& executionContextMap) :
        executionContextMap(executionContextMap) {}
    Status initialize(const GenAiServableMap& servableMap) {
        return initializeLlmExecutionContexts(servableMap, executionContextMap);
    }
    ~LlmExecutionContextsScope() {
        resetLlmExecutionContexts(executionContextMap);
    }
    LlmExecutionContextsScope(const LlmExecutionContextsScope&) = delete;
    LlmExecutionContextsScope& operator=(const LlmExecutionContextsScope&) = delete;
};

}  // namespace ovms
