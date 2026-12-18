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

#include <utility>

#include "tokenization_processor.hpp"

namespace ovms {

TokenizationProcessor::TokenizationProcessor(ov::genai::Tokenizer& tokenizer, bool addSpecialTokens) :
    tokenizer(tokenizer),
    addSpecialTokens(addSpecialTokens) {}

absl::Status TokenizationProcessor::process(CompletionRequest&, PipelineInput& pipelineInput) {
    return fillInputIds(pipelineInput);
}

absl::Status TokenizationProcessor::process(ConversationRequest&, PipelineInput& pipelineInput) {
    return fillInputIds(pipelineInput);
}

absl::Status TokenizationProcessor::process(const SpeechToTextRequest&, PipelineInput& pipelineInput) {
    return fillInputIds(pipelineInput);
}

absl::Status TokenizationProcessor::fillInputIds(PipelineInput& pipelineInput) {
    pipelineInput.inputIds = tokenizer.encode(pipelineInput.promptText,
                                          ov::genai::add_special_tokens(addSpecialTokens))
                                 .input_ids;
    return absl::OkStatus();
}

}  // namespace ovms
