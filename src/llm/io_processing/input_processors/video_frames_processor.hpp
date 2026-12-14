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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../base_input_processor.hpp"

namespace ovms {

// Decodes video_url content entries from ChatHistory messages into video tensors
// and injects <ov_genai_video_N> tags into message content.
// Active when: config.visionInputConfig has a value and input is a ChatHistory variant.
class VideoFramesProcessor : public BaseConversationInputProcessor {
public:
    VideoFramesProcessor(std::optional<std::string> allowedLocalMediaPath,
        std::optional<std::vector<std::string>> allowedMediaDomains,
        std::optional<float> requestedFps, uint32_t maxDecodedFrames);
    absl::Status process(ConversationRequest& request, PipelineInput& pipelineInput) override;

private:
    std::optional<std::string> allowedLocalMediaPath;
    std::optional<std::vector<std::string>> allowedMediaDomains;
    std::optional<float> requestedFps;
    uint32_t maxDecodedFrames;
};

}  // namespace ovms
