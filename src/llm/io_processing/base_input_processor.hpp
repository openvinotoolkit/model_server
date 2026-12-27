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

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 6001 4324 6385 6386)
#endif
#include "absl/status/status.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "input_request.hpp"

namespace ovms {

// Abstract bases for a single step in the input processing chain.
// Read or normalize the task request and write backend-ready values to PipelineInput.

class BaseCompletionInputProcessor {
public:
    virtual ~BaseCompletionInputProcessor() = default;

    virtual absl::Status process(CompletionRequest& request, PipelineInput& pipelineInput) = 0;
};

class BaseConversationInputProcessor {
public:
    virtual ~BaseConversationInputProcessor() = default;

    virtual absl::Status process(ConversationRequest& request, PipelineInput& pipelineInput) = 0;
};

class BaseSpeechToTextInputProcessor {
public:
    virtual ~BaseSpeechToTextInputProcessor() = default;

    virtual absl::Status process(const SpeechToTextRequest& request, PipelineInput& pipelineInput) = 0;
};

}  // namespace ovms
