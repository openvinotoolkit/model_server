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

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openai_api_handler.hpp"

namespace ovms {

// Encapsulates all mutable state accumulated during Responses API streaming.
struct ResponsesStreamingState {
    size_t sequenceNumber = 1;
    bool createdSent = false;
    bool inProgressSent = false;
    bool reasoningInitialized = false;
    bool reasoningCompleted = false;
    bool messageInitialized = false;
    std::string outputText;
    std::vector<TokenLogprob> logprobs;
    std::string reasoningText;
    ToolCalls_t toolCalls;
    std::optional<uint64_t> messageOutputIndex;
    std::vector<uint64_t> toolCallOutputIndices;

    uint64_t nextOutputIndex() const {
        return (reasoningInitialized ? 1 : 0) + toolCallOutputIndices.size() + (messageOutputIndex.has_value() ? 1 : 0);
    }
    uint64_t toolCallOutputIndex(size_t toolCallIndex) const {
        if (toolCallIndex < toolCallOutputIndices.size())
            return toolCallOutputIndices[toolCallIndex];
        return (reasoningInitialized ? 1 : 0) + toolCallIndex;
    }
};

// Handler for OpenAI Responses API (/v3/responses).
// Implements Responses-specific request parsing and response serialization.
class OpenAIResponsesHandler : public OpenAITextGenerationHandler {
    ResponsesStreamingState responsesState;

    // Responses-specific request parsing
    absl::Status parseInput(std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains);
    absl::Status parseResponsesPart(std::optional<uint32_t> maxTokensLimit, std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains);

    // Responses serialization helpers
    void serializeToolChoice(Writer<StringBuffer>& writer) const;
    void serializeTools(Writer<StringBuffer>& writer) const;
    void serializeCommonResponseParameters(Writer<StringBuffer>& writer, const std::string& responseId, int64_t createdAt,
        const std::string& status,
        const std::optional<std::string>& incompleteReason = std::nullopt, const std::optional<std::string>& errorMessage = std::nullopt, ResponsesErrorCode errorCode = ResponsesErrorCode::SERVER_ERROR) const;
    void serializeResponseObject(Writer<StringBuffer>& writer, const std::string& responseId, int64_t createdAt,
        const std::string& status, const std::string& fullOutputText, bool includeUsage, const std::optional<Document>& serializedLogprobs,
        const std::optional<std::string>& incompleteReason = std::nullopt, const std::optional<std::string>& errorMessage = std::nullopt,
        ResponsesErrorCode errorCode = ResponsesErrorCode::SERVER_ERROR);
    void serializeOutputItem(Writer<StringBuffer>& writer, const std::string& outputItemId,
        const std::string& text, const std::string& status, const std::optional<Document>& serializedLogprobs);
    Document serializeTokenLogprobs(const std::vector<TokenLogprob>& logprobs);
    void writeLogprobs(Writer<StringBuffer>& writer, const std::vector<TokenLogprob>& logprobs, const std::optional<Document>& serializedLogprobs);
    void serializeTextPart(Writer<StringBuffer>& writer, const std::string& text, const std::vector<TokenLogprob>* logprobs, const std::optional<Document>& serializedLogprobs);
    std::string serializeUnaryResponseImpl(const std::vector<ParsedOutput>& parsedOutputs,
        const std::vector<std::vector<TokenLogprob>>& logprobs,
        ov::genai::GenerationFinishReason finishReason = ov::genai::GenerationFinishReason::STOP);

    // Streaming event building blocks
    void writeEventHeader(Writer<StringBuffer>& writer, const char* eventType);
    static void writeContentLocation(Writer<StringBuffer>& writer, const std::string& itemId, uint64_t outputIndex = 0);
    static void writeReasoningLocation(Writer<StringBuffer>& writer, const std::string& itemId);

    // Individual streaming event serializers
    std::string serializeOutputItemAddedEvent(const std::string& outputItemId, uint64_t outputIndex = 0);
    std::string serializeContentPartAddedEvent(const std::string& outputItemId, uint64_t outputIndex = 0);
    std::string serializeOutputTextDeltaEvent(const std::string& outputItemId, const ContentDelta& delta, uint64_t outputIndex = 0);
    std::string serializeOutputTextDoneEvent(const std::string& outputItemId, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs);
    std::string serializeContentPartDoneEvent(const std::string& outputItemId, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs);
    std::string serializeOutputItemDoneEvent(const std::string& outputItemId, ov::genai::GenerationFinishReason finishReason, uint64_t outputIndex, const std::optional<Document>& serializedLogprobs);
    std::string serializeCompletedEvent(const std::string& responseId, int64_t createdAt, ov::genai::GenerationFinishReason finishReason, const std::optional<Document>& serializedLogprobs);
    std::string serializeFailedEventBody(const std::string& responseId, int64_t createdAt, const std::string& errorMessage, ResponsesErrorCode errorCode);

    // Reasoning streaming event serializers
    std::string serializeReasoningOutputItemAddedEvent(const std::string& reasoningItemId);
    std::string serializeReasoningSummaryPartAddedEvent(const std::string& reasoningItemId);
    std::string serializeReasoningSummaryTextDeltaEvent(const std::string& reasoningItemId, const std::string& delta);
    std::string serializeReasoningSummaryTextDoneEvent(const std::string& reasoningItemId);
    std::string serializeReasoningSummaryPartDoneEvent(const std::string& reasoningItemId);
    std::string serializeReasoningOutputItemDoneEvent(const std::string& reasoningItemId);

    // Function call streaming event serializers
    std::string serializeFunctionCallOutputItemAddedEvent(const ToolCall& toolCall, uint64_t outputIndex);
    std::string serializeFunctionCallArgumentsDeltaEvent(const std::string& callId, const std::string& delta, uint64_t outputIndex);
    std::string serializeFunctionCallArgumentsDoneEvent(const ToolCall& toolCall, uint64_t outputIndex);
    std::string serializeFunctionCallOutputItemDoneEvent(const ToolCall& toolCall, ov::genai::GenerationFinishReason finishReason, uint64_t outputIndex);

    // Audio streaming event serializers
    std::string serializeAudioDeltaEvent(const std::string& audioB64);

    // Per-delta-type event composition for serializeStreamingChunk
    void appendAudioDeltaEvents(const AudioDelta& delta, std::vector<std::string>& events);
    void appendReasoningDeltaEvents(const ReasoningDelta& delta, std::vector<std::string>& events, const std::string& reasoningItemId);
    void appendContentDeltaEvents(const ContentDelta& delta, std::vector<std::string>& events, const std::string& outputItemId, const std::string& reasoningItemId);
    void appendToolCallDeltaEvents(const ToolCallDelta& delta, std::vector<std::string>& events, const std::string& reasoningItemId);

public:
    using OpenAITextGenerationHandler::OpenAITextGenerationHandler;  // Inherit constructors

    absl::Status parseRequestImpl(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
        std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) override;

    std::string serializeUnaryResponse(const std::vector<Delta>& deltas, ov::genai::GenerationFinishReason finishReason) override;
    std::string serializeUnaryResponse(const std::vector<std::vector<Delta>>& allDeltas,
        const std::vector<ov::genai::GenerationFinishReason>& finishReasons,
        const std::vector<UnaryChoiceLogprobs>& logprobData) override;
    std::string serializeStreamingChunk(Delta delta, ov::genai::GenerationFinishReason finishReason) override;
    std::string serializeStreamingUsageChunk() override;
    std::string serializeStreamingHandshakeChunk() override;
    std::string serializeStreamingCreatedEvent() override;
    std::string serializeStreamingInProgressEvent() override;
    std::string serializeFailedEvent(const std::string& errorMessage, ResponsesErrorCode errorCode = ResponsesErrorCode::SERVER_ERROR) override;
};

}  // namespace ovms
