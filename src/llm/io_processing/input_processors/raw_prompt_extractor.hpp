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

#include <string>
#include <utility>
#include "../base_input_processor.hpp"

namespace ovms {

// Moves the raw prompt string from the consumed task input into PipelineInput::promptText.
// Active for completion requests.
class RawPromptExtractor : public BaseCompletionInputProcessor {
public:
    absl::Status process(CompletionRequest& request, PipelineInput& pipelineInput) override {
        pipelineInput.promptText = std::move(request.prompt);
        return absl::OkStatus();
    }
};

}  // namespace ovms
