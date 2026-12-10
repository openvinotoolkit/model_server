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
#include <vector>

#include "openai_api_handler.hpp"

namespace ovms {

struct HttpPayload;

class OpenAITranscriptionsHandler : public OpenAIApiHandler {
    static std::string transcriptionText(const std::vector<Delta>& deltas);
    std::string streamingText;

protected:
    absl::Status parseRequestImpl(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit,
        std::optional<uint32_t> maxModelLength, std::optional<std::string> allowedLocalMediaPath,
        std::optional<std::vector<std::string>> allowedMediaDomains) override;

public:
    using OpenAIApiHandler::OpenAIApiHandler;

    static absl::Status normalizeMultipartRequest(HttpPayload& payload);
    absl::StatusOr<SpeechToTextRequest> extractRequest(const HttpPayload& payload) const;

    std::string serializeUnaryResponse(const std::vector<Delta>& deltas,
        ov::genai::GenerationFinishReason finishReason) override;
    std::string serializeUnaryResponse(const std::vector<std::vector<Delta>>& allDeltas,
        const std::vector<ov::genai::GenerationFinishReason>& finishReasons,
        const std::vector<UnaryChoiceLogprobs>& logprobData) override;
    std::string serializeStreamingChunk(Delta delta, ov::genai::GenerationFinishReason finishReason) override;
    bool requiresSeparateStreamingFinishEvent() const override { return true; }
    std::string serializeStreamingUsageChunk() override;
    std::string serializeStreamingHandshakeChunk() override;
};

}  // namespace ovms
