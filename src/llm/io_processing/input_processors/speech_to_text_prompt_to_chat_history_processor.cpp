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

#include "speech_to_text_prompt_to_chat_history_processor.hpp"

#include <utility>

namespace ovms {

absl::Status SpeechToTextPromptToChatHistoryProcessor::process(const SpeechToTextRequest& request, PipelineInput& pipelineInput) {
    ov::genai::ChatHistory history;
    if (request.prompt.has_value()) {
        history.push_back({{"role", "system"}, {"content", *request.prompt}});
    }
    pipelineInput.chatHistory = std::move(history);
    return absl::OkStatus();
}

}  // namespace ovms
