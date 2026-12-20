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

#include "../base_input_processor.hpp"

namespace ovms {

// Decodes audio inputs into backend tensors and replaces inline request media with template tags.
class AudioDecodingProcessor : public BaseConversationInputProcessor, public BaseSpeechToTextInputProcessor {
public:
    explicit AudioDecodingProcessor(bool resamplingRequired = true) :
        resamplingRequired(resamplingRequired) {}

    absl::Status process(ConversationRequest& request, PipelineInput& pipelineInput) override;
    absl::Status process(const SpeechToTextRequest& request, PipelineInput& pipelineInput) override;

private:
    bool resamplingRequired;
};

}  // namespace ovms
