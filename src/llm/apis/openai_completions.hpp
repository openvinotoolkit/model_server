//*****************************************************************************
// Copyright 2024 Intel Corporation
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

// Handler for OpenAI Completions (/v3/completions) and Chat Completions (/v3/chat/completions) APIs.
class OpenAIChatCompletionsHandler : public OpenAITextGenerationHandler {
    bool toolCallsDetectedInStream = false;  // tracks whether tool calls were detected in any streaming chunk
    size_t processedTokens = 0;              // tracks overall number of tokens processed by the pipeline (echo-aware)
    // TODO: This is completions-only member, so it shall be moved as API refactor splits completions and chat completions handlers.
    size_t streamedTextBytes = 0;

    absl::Status parseCompletionsPart();
    absl::Status parseChatCompletionsPart(std::optional<uint32_t> maxTokensLimit, std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains);

    // Builds the "delta" object of a streaming chat-completions chunk from a typed Delta variant.
    static Value serializeDeltaValue(const Delta& delta, Document::AllocatorType& allocator);
    // Builds the endpoint-specific "logprobs" object of a choice. textOffsetBase is the number of
    // bytes of choice text preceding the text covered by logprobs (Completions only).
    Document serializeTokenLogprobs(const std::vector<TokenLogprob>& logprobs);
    Value serializeChoiceLogprobs(const std::vector<TokenLogprob>& logprobs, size_t textOffsetBase, Document::AllocatorType& allocator);

public:
    using OpenAITextGenerationHandler::OpenAITextGenerationHandler;  // Inherit constructors

    absl::Status parseRequestImpl(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
        std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) override;
    absl::Status parseMessages(std::optional<std::string> allowedLocalMediaPath = std::nullopt, std::optional<std::vector<std::string>> allowedMediaDomains = std::nullopt);

    std::string serializeUnaryResponse(const std::vector<Delta>& deltas, ov::genai::GenerationFinishReason finishReason) override;
    std::string serializeUnaryResponse(const std::vector<std::vector<Delta>>& allDeltas,
        const std::vector<ov::genai::GenerationFinishReason>& finishReasons,
        const std::vector<UnaryChoiceLogprobs>& logprobData) override;
    std::string serializeStreamingChunk(Delta delta, ov::genai::GenerationFinishReason finishReason) override;
    std::string serializeStreamingUsageChunk() override;
    std::string serializeStreamingHandshakeChunk() override;
    std::string serializeStreamingError(const std::string& errorMessage) override;
    void incrementProcessedTokens(size_t numTokens = 1) override;
};
}  // namespace ovms
