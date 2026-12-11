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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <openvino/genai/chat_history.hpp>
#include <openvino/genai/generation_config.hpp>
#include <openvino/runtime/tensor.hpp>

namespace ovms {

enum class ToolChoiceMode {
    None,
    Auto,
    Required,
    NamedFunction
};

struct TextGenerationOptions {
    int64_t priority = 0;
    bool cacheRetentionSet = false;
    std::optional<std::chrono::milliseconds> cacheRetentionTtl;
    std::optional<int> maxTokens;
    bool returnLogprobs = false;
    bool skipSpecialTokens = true;
    bool echo = false;
    std::optional<bool> ignoreEOS;
    std::optional<std::set<std::string>> stop;
    std::optional<bool> includeStopStrInOutput;
    std::optional<int> numReturnSequences;
    std::optional<float> temperature;
    std::optional<float> topP;
    std::optional<float> minP;
    std::optional<int> topK;
    std::optional<uint32_t> seed;
    std::optional<float> frequencyPenalty;
    std::optional<float> presencePenalty;
    std::optional<float> repetitionPenalty;
    std::optional<int> bestOf;
    std::optional<float> lengthPenalty;
    std::optional<int> numAssistantTokens;
    std::optional<float> assistantConfidenceThreshold;
    std::optional<int> maxNgramSize;
    std::optional<size_t> branchingFactor;
    std::optional<size_t> treeDepth;
    std::optional<uint32_t> maxModelLength;
    std::optional<std::string> responseFormat;
    std::optional<bool> enableThinking;
    std::map<std::string, std::string> toolSchemas;
    ToolChoiceMode toolChoice = ToolChoiceMode::Auto;
    std::optional<std::string> toolChoiceFunctionName;
};

struct AudioInput {
    // Inline bytes are owned; borrowed bytes require the payload to outlive processing.
    std::variant<std::string, std::string_view> data;
    // An empty format requests content detection.
    std::string format;
};

struct SpeechToTextRequest {
    AudioInput audio;
    std::optional<std::string> prompt;
    std::optional<float> temperature;
};

using InputPayload = std::variant<ov::genai::ChatHistory, std::string>;

struct TextGenerationRequest {
    InputPayload input;  // set in parseRequest()
    TextGenerationOptions options;
};

struct PipelineInput {
    ov::genai::GenerationConfig generationConfig;
    std::optional<ov::genai::ChatHistory> chatHistory;

    std::string promptText;
    ov::Tensor inputIds;
    std::vector<ov::Tensor> inputImages;
    std::vector<ov::Tensor> inputVideos;
    std::vector<ov::Tensor> inputAudios;

    size_t totalDecodedPixels = 0;
    size_t totalDecodedVideoPixels = 0;
};

}  // namespace ovms
