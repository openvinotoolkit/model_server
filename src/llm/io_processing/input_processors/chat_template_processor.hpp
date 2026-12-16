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

#include <openvino/genai/tokenizer.hpp>

#include "../base_input_processor.hpp"

namespace ovms {

class PreparedChatTemplateRuntime;

// Applies the chat template to ChatHistory, producing pipelineInput.promptText.
// Active when: input is ChatHistory variant (CHAT_COMPLETIONS and RESPONSES).
// Uses Python Jinja when a processor is available; otherwise use Minja.
class ChatTemplateProcessor : public BaseConversationInputProcessor, public BaseSpeechToTextInputProcessor {
public:
    ChatTemplateProcessor(ov::genai::Tokenizer& tokenizer,
        PreparedChatTemplateRuntime* templateProcessor = nullptr);

    absl::Status process(ConversationRequest& request, PipelineInput& pipelineInput) override;
    absl::Status process(const SpeechToTextRequest& request, PipelineInput& pipelineInput) override;

private:
    ov::genai::Tokenizer& tokenizer;  // non-owning; lifetime tied to InputProcessorContext
    PreparedChatTemplateRuntime* templateProcessor = nullptr;

    absl::Status processChatHistory(const ov::genai::ChatHistory& chatHistory, PipelineInput& pipelineInput);

    static std::string serializeForJinja(const ov::genai::ChatHistory& chatHistory);

    // add_generation_prompt lives inside chat_template_kwargs; MINJA's apply_chat_template
    // takes it as a dedicated argument, so this extracts it out and drops it from the returned
    // kwargs so it isn't supplied twice.
    static absl::Status extractAddGenerationPrompt(const ov::genai::ChatHistory& chatHistory,
        ov::genai::JsonContainer& kwargs, bool& addGenerationPrompt);
};

}  // namespace ovms
