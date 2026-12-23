//*****************************************************************************
// Copyright 2025 Intel Corporation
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

// Type that holds vector of pairs where first element is chat turn index and second is image tensor
// this way we store information about which image is associated with which chat turn
#pragma once
#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <set>
#include <utility>
#include <vector>

#include <openvino/runtime/tensor.hpp>
#include <openvino/genai/tokenizer.hpp>

#include "src/port/rapidjson_document.hpp"

#include "../io_processing/input_request.hpp"
#include "tool_schema_wrapper.hpp"

namespace ovms {
enum class OpenAIServiceTier {
    NORMAL,
    FAST,
};

struct PromptCacheOptions {
    std::optional<std::chrono::milliseconds> ttl;
    std::string session;
    int64_t priority = 0;
};

enum class ExecutionPlanAction {
    PIN,
    RETAIN,
    EVICT,
};

struct ExecutionPlan {
    std::string planId;
    ExecutionPlanAction action;
};

struct StreamOptions {
    bool includeUsage = false;
};
// Class that maps OpenAI request content.
struct OpenAIRequest {
    ov::genai::ChatHistory chatHistory;
    std::optional<std::string> prompt{std::nullopt};
    bool stream{false};
    StreamOptions streamOptions;
    OpenAIServiceTier serviceTier{OpenAIServiceTier::NORMAL};
    std::optional<PromptCacheOptions> promptCacheOptions;
    std::optional<ExecutionPlan> executionPlan;
    std::string model;
    std::optional<uint32_t> maxTokens{std::nullopt};
    bool logprobs{false};
    int logprobschat{0};
    bool echo{false};
    std::optional<bool> ignoreEOS{std::nullopt};
    std::optional<std::set<std::string>> stop{std::nullopt};
    std::optional<bool> includeStopStrInOutput{std::nullopt};
    std::optional<int> numReturnSequences{std::nullopt};  // effective for beam search and multinomial decoding
    // Multinomial decoding specific
    std::optional<float> temperature{std::nullopt};
    std::optional<float> topP{std::nullopt};
    std::optional<float> minP{std::nullopt};
    std::optional<int> topK{std::nullopt};
    std::optional<uint32_t> seed{std::nullopt};
    std::optional<float> frequencyPenalty{std::nullopt};
    std::optional<float> presencePenalty{std::nullopt};
    std::optional<float> repetitionPenalty{std::nullopt};
    // Beam search specific
    std::optional<int> bestOf{std::nullopt};
    std::optional<float> lengthPenalty{std::nullopt};

    // Assisted decoding specific (only with speculative decoding or prompt lookup pipeline)
    std::optional<int> numAssistantTokens{std::nullopt};
    std::optional<float> assistantConfidenceThreshold{std::nullopt};
    std::optional<int> maxNgramSize{std::nullopt};
    // EAGLE3 tree drafting (tree_depth > 0 enables tree mode; branching_factor controls top-k per layer)
    std::optional<size_t> branchingFactor{std::nullopt};
    std::optional<size_t> treeDepth{std::nullopt};

    std::optional<uint32_t> maxModelLength;

    // Guided generation specific
    // String representation of response format object
    std::optional<std::string> responseFormat{std::nullopt};
    std::optional<bool> enableThinking{std::nullopt};
    // Map that holds tool names and schemas for their arguments
    ToolsSchemas_t toolNameSchemaMap;
    // Holds value for tool_choice field as described in https://platform.openai.com/docs/api-reference/chat/create#chat_create-tool_choice
    ToolChoiceMode toolChoice = ToolChoiceMode::Auto;
    std::optional<std::string> toolChoiceFunctionName{std::nullopt};

    bool skipSpecialTokens{true};

    // Audio output (Omni pipeline)
    using AudioFormat = AudioOutputFormat;
    static constexpr AudioFormat DEFAULT_AUDIO_FORMAT = AudioFormat::WAV;
    bool audioOutputRequested{false};
    bool textOutputRequested{true};  // false when modalities is ["audio"] without "text"
    std::string audioVoice;          // maps to OmniTalkerSpeechConfig::speaker
    AudioFormat audioFormat{DEFAULT_AUDIO_FORMAT};
    size_t audioChunkFrames{AudioOutputOptions::DEFAULT_CHUNK_FRAMES};  // Number of codec frames per streaming audio chunk (each frame = 80ms @ 24kHz)

    OpenAIRequest() = default;
    ~OpenAIRequest() = default;

    TokenGenerationOptions toTokenGenerationOptions() const {
        TokenGenerationOptions options;
        if (promptCacheOptions.has_value()) {
            options.cacheRetentionSet = true;
            options.cacheRetentionTtl = promptCacheOptions->ttl;
            options.cacheRetentionScope = promptCacheOptions->session;
            options.cacheRetentionPriority = promptCacheOptions->priority;
        }
        options.stopping.maxTokens = maxTokens;
        options.returnLogprobs = logprobs || logprobschat;
        options.skipSpecialTokens = skipSpecialTokens;
        options.stopping.ignoreEOS = ignoreEOS;
        options.stopping.stop = stop;
        options.stopping.includeStopStrInOutput = includeStopStrInOutput;
        options.decoding.numReturnSequences = numReturnSequences;
        options.sampling.temperature = temperature;
        options.sampling.topP = topP;
        options.sampling.minP = minP;
        options.sampling.topK = topK;
        options.sampling.seed = seed;
        options.sampling.frequencyPenalty = frequencyPenalty;
        options.sampling.presencePenalty = presencePenalty;
        options.sampling.repetitionPenalty = repetitionPenalty;
        options.decoding.bestOf = bestOf;
        options.decoding.lengthPenalty = lengthPenalty;
        options.decoding.numAssistantTokens = numAssistantTokens;
        options.decoding.assistantConfidenceThreshold = assistantConfidenceThreshold;
        options.decoding.maxNgramSize = maxNgramSize;
        options.decoding.branchingFactor = branchingFactor;
        options.decoding.treeDepth = treeDepth;
        options.maxModelLength = maxModelLength;
        return options;
    }

    CompletionRequest::Options toCompletionOptions() const {
        return CompletionRequest::Options{toTokenGenerationOptions(), echo};
    }

    ConversationRequest::Options toConversationOptions() const {
        ConversationRequest::Options options;
        options.generation = toTokenGenerationOptions();
        options.toolCalling.choice = toolChoice;
        options.toolCalling.functionName = toolChoiceFunctionName;
        options.guidance.responseFormat = responseFormat;
        options.output = toOutputOptions();
        return options;
    }

    OutputOptions toOutputOptions() const {
        OutputOptions options;
        if (textOutputRequested) {
            options.text.emplace();
        }
        if (audioOutputRequested) {
            options.audio = AudioOutputOptions{audioVoice, audioFormat, audioChunkFrames};
        }
        return options;
    }
};
}  // namespace ovms
