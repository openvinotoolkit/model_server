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

#include <limits>
#include <optional>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <openvino/genai/generation_config.hpp>
#include <openvino/genai/generation_handle.hpp>
#include <openvino/genai/json_container.hpp>
#include <openvino/genai/tokenizer.hpp>
#include "src/port/rapidjson_document.hpp"
#include "src/port/rapidjson_writer.hpp"
#pragma warning(push)
#pragma warning(disable : 6001 4324 6385 6386)
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#pragma warning(pop)
#include "../io_processing/output_parser.hpp"
#include "../io_processing/input_request.hpp"
#include "../io_processing/text_generation_response.hpp"
#include "openai_request.hpp"

// Forward declarations for types only used by reference in virtual method signatures
namespace ov {
namespace genai {
class EncodedResults;
class VLMDecodedResults;
}  // namespace genai
}  // namespace ov

using namespace rapidjson;

namespace ovms {

ov::genai::JsonContainer rapidJsonValueToJsonContainer(const rapidjson::Value& value);

enum class Endpoint {
    CHAT_COMPLETIONS,
    COMPLETIONS,
    RESPONSES,
    TRANSCRIPTIONS,
    TOKENIZE,
};

enum class ResponsesErrorCode {
    SERVER_ERROR,
    INVALID_PROMPT,
};

inline const char* responsesErrorCodeToString(ResponsesErrorCode code) {
    switch (code) {
    case ResponsesErrorCode::SERVER_ERROR:
        return "server_error";
    case ResponsesErrorCode::INVALID_PROMPT:
        return "invalid_prompt";
    default:
        return "server_error";
    }
}

struct CompletionUsageStatistics {
    size_t promptTokens = 0;
    size_t completionTokens = 0;
    size_t cachedPromptTokens = 0;

    size_t calculateTotalTokens() const {
        return promptTokens + completionTokens;
    }
};

// Abstract base class for OpenAI API handlers.
// Holds common state (request, doc, tokenizer, usage, output parser) and implements
// shared parsing logic. Endpoint-specific parsing and serialization are pure virtual.
class OpenAIApiHandler {
protected:
    Document& doc;
    Endpoint endpoint;
    CompletionUsageStatistics usage;
    OpenAIRequest request;
    std::chrono::time_point<std::chrono::system_clock> created;
    ov::genai::Tokenizer tokenizer;
    const std::string toolParserName;
    const std::string reasoningParserName;
    std::optional<uint32_t> videoMaxFrames;

    // Output parser is used to parse chat completions response to extract specific fields like tool calls and reasoning.
    std::shared_ptr<OutputParser> outputParser = nullptr;

    // Verbose response support (enabled via --verbose_response). When set, the
    // serialized response includes a "__verbose" object with the raw prompt
    // (post chat template application) and raw decoded model output
    // (before tool/reasoning parsing).
    bool verboseResponse = false;

    std::string verbosePrompt;
    // Streaming accumulators for raw model output.
    std::vector<int64_t> verboseRawTokens;
    std::string verboseRawText;

    virtual absl::Status parseRequestImpl(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
        std::optional<std::string> allowedLocalMediaPath, std::optional<std::vector<std::string>> allowedMediaDomains) = 0;
    // Shared parsing helpers
    absl::Status parseCommonPart(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength);
    absl::Status parseResponseFormat();
    absl::Status parseThinkingFromChatTemplateKwargs();
    // Validates effort against the OpenAI reasoning_effort enum and merges its chat-template
    // representation (reasoning_effort, reasoning_strength mapped onto low/medium/high/xhigh,
    // enable_thinking) into doc's chat_template_kwargs, without overwriting keys the request
    // already set explicitly.
    absl::Status applyReasoningEffort(const std::string& effort);
    absl::Status ensureArgumentsInToolCalls(Value& messageObj);
    // Assemble a ParsedOutput from a sequence of streaming Delta variants produced by OVMSTextStreamer.
    static ParsedOutput parsedOutputFromDeltas(const std::vector<Delta>& deltas);
    // Serializes selected-token logprobs in the Chat Completions / Responses entry format.
    Value serializeTokenLogprobs(const std::vector<TokenLogprob>& logprobs, Document::AllocatorType& allocator);
    // Converts unary generation output to per-token entries; byte offsets (Completions only) are relative to the generated text.
    std::vector<TokenLogprob> toTokenLogprobs(const UnaryChoiceLogprobs& choiceLogprobs);
    // JSON value of a single logprob: null when unavailable, otherwise clamped to <= 0.
    static Value serializeLogprobValue(float logprob);

public:
    OpenAIApiHandler(Document& doc, Endpoint endpoint, std::chrono::time_point<std::chrono::system_clock> creationTime,
        ov::genai::Tokenizer tokenizer, const std::string& toolParserName = "", const std::string& reasoningParserName = "") :
        doc(doc),
        endpoint(endpoint),
        created(creationTime),
        tokenizer(tokenizer),
        toolParserName(toolParserName),
        reasoningParserName(reasoningParserName) {}

    virtual ~OpenAIApiHandler() = default;

    // Non-copyable, non-movable (holds Document reference)
    OpenAIApiHandler(const OpenAIApiHandler&) = delete;
    OpenAIApiHandler& operator=(const OpenAIApiHandler&) = delete;
    OpenAIApiHandler(OpenAIApiHandler&&) = delete;
    OpenAIApiHandler& operator=(OpenAIApiHandler&&) = delete;

    // Request parsing only; output parsing is initialized after input and generation setup.
    absl::Status parseRequest(std::optional<uint32_t> maxTokensLimit, uint32_t bestOfLimit, std::optional<uint32_t> maxModelLength,
        std::optional<std::string> allowedLocalMediaPath = std::nullopt, std::optional<std::vector<std::string>> allowedMediaDomains = std::nullopt,
        std::optional<uint32_t> videoMaxFrames = std::nullopt);

    // Shared parsing (non-virtual)
    absl::Status parseTools();
    absl::StatusOr<std::optional<ov::genai::JsonContainer>> parseToolsToJsonContainer();
    absl::StatusOr<std::optional<ov::genai::JsonContainer>> parseChatTemplateKwargsToJsonContainer();
    const bool areToolsAvailable() const;

    // Accessors (non-virtual)
    const OpenAIRequest& getRequest() const;
    std::optional<std::string> getPrompt() const;
    std::optional<int> getNumReturnSequences() const;
    StreamOptions getStreamOptions() const;
    // Parsed history is consumed during task extraction; access only beforehand.
    ov::genai::ChatHistory& getChatHistory();
    std::optional<uint32_t> getMaxTokens() const;
    std::optional<std::string> getResponseFormat() const;
    bool isStream() const;
    Endpoint getEndpoint() const;
    std::string getModel() const;
    std::string getToolChoice() const;
    const std::shared_ptr<OutputParser>& getOutputParser() const;
    // Typed entry point for the prototype; currently delegates to the existing virtual
    // serializer. Endpoint handlers can migrate to the task response directly later.
    std::string serializeUnaryResponse(const CompletionResponse& response);
    std::string serializeUnaryResponse(const ConversationResponse& response);

    /** Constructs output parsers after generation setup and applies the detected prompt state. */
    void initOutputParser(const ModelGenerationContext& generationContext, std::string contentParserName = {});

    // Verbose response configuration
    void enableVerboseResponse(const std::string& promptAfterTemplate) {
        verboseResponse = true;
        verbosePrompt = promptAfterTemplate;
    }
    bool isVerboseResponse() const { return verboseResponse; }
    const std::string& getVerbosePrompt() const { return verbosePrompt; }
    // Accumulators used to assemble the "raw model output" for streaming responses.
    void appendVerboseRawTokens(const std::vector<int64_t>& tokens) {
        verboseRawTokens.insert(verboseRawTokens.end(), tokens.begin(), tokens.end());
    }
    void appendVerboseRawText(const std::string& chunk) {
        verboseRawText.append(chunk);
    }
    void setVerboseRawText(std::string text) {
        verboseRawText = std::move(text);
    }
    const std::vector<int64_t>& getVerboseRawTokens() const { return verboseRawTokens; }
    const std::string& getVerboseRawText() const { return verboseRawText; }

    // Usage tracking
    void setPromptTokensUsage(size_t promptTokens);
    void setCompletionTokensUsage(size_t completionTokens);
    void setCachedPromptTokensUsage(size_t cachedPromptTokens);
    virtual void incrementProcessedTokens(size_t numTokens = 1);

    // Serialization - pure virtual, each handler produces its own response format
    // Delta-based unary serialisation — assembles a complete response from streaming
    // deltas collected via deltaChannel after OVMSTextStreamer finishes.
    // Single-choice variant (used by Legacy servables).
    virtual std::string serializeUnaryResponse(const std::vector<Delta>& deltas, ov::genai::GenerationFinishReason finishReason) = 0;
    // Multi-choice variant: N delta-vectors (one per sequence) + per-sequence finish reasons.
    // logprobData may be empty when logprobs are not requested; otherwise its size equals
    // allDeltas.size(). Used by ContinuousBatchingServable for both n=1 and n>1.
    virtual std::string serializeUnaryResponse(const std::vector<std::vector<Delta>>& allDeltas,
        const std::vector<ov::genai::GenerationFinishReason>& finishReasons,
        const std::vector<UnaryChoiceLogprobs>& logprobData) = 0;
    // Convenience overload: no logprobs (delegates to the virtual above with empty logprobData).
    std::string serializeUnaryResponse(const std::vector<std::vector<Delta>>& allDeltas,
        const std::vector<ov::genai::GenerationFinishReason>& finishReasons);
    virtual std::string serializeStreamingChunk(Delta delta, ov::genai::GenerationFinishReason finishReason) = 0;
    virtual bool requiresSeparateStreamingFinishEvent() const { return false; }
    virtual std::string serializeStreamingUsageChunk() = 0;
    virtual std::string serializeStreamingHandshakeChunk() = 0;

    // Streaming lifecycle events - default no-ops for non-responses handlers
    virtual std::string serializeStreamingCreatedEvent();
    virtual std::string serializeStreamingInProgressEvent();
    virtual std::string serializeFailedEvent(const std::string& errorMessage, ResponsesErrorCode errorCode = ResponsesErrorCode::SERVER_ERROR);

    // Endpoint-specific error payload for a streaming generation failure.
    // The default preserves lifecycle-based Responses API failure serialization.
    virtual std::string serializeStreamingError(const std::string& errorMessage);
};

class OpenAITextGenerationHandler : public OpenAIApiHandler {
public:
    using OpenAIApiHandler::OpenAIApiHandler;

    absl::StatusOr<CompletionOrConversationRequest> extractRequest();
};

// Free functions shared across handlers
void updateUsage(CompletionUsageStatistics& usage, const std::vector<int64_t>& generatedIds, bool echoPrompt);
std::optional<std::string> mapFinishReason(ov::genai::GenerationFinishReason finishReason, bool hasToolCalls);
std::string convertOpenAIResponseFormatToStructuralTagStringFormat(const rapidjson::Value& openAIFormat);

}  // namespace ovms
