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

enum class AudioOutputFormat {
    WAV,
    PCM16
};

struct AudioOutputOptions {
    static constexpr size_t DEFAULT_CHUNK_FRAMES = 4;
    std::string voice;
    AudioOutputFormat format = AudioOutputFormat::WAV;
    size_t chunkFrames = DEFAULT_CHUNK_FRAMES;
};

struct TextOutputOptions {};

struct OutputOptions {
    std::optional<TextOutputOptions> text;
    std::optional<AudioOutputOptions> audio;
};

struct SamplingOptions {
    std::optional<float> temperature;
    std::optional<float> topP;
    std::optional<float> minP;
    std::optional<int> topK;
    std::optional<uint32_t> seed;
    std::optional<float> frequencyPenalty;
    std::optional<float> presencePenalty;
    std::optional<float> repetitionPenalty;
};

struct DecodingOptions {
    std::optional<int> numReturnSequences;
    std::optional<int> bestOf;
    std::optional<float> lengthPenalty;
    std::optional<int> numAssistantTokens;
    std::optional<float> assistantConfidenceThreshold;
    std::optional<int> maxNgramSize;
    std::optional<size_t> branchingFactor;
    std::optional<size_t> treeDepth;
};

struct StoppingOptions {
    std::optional<uint32_t> maxTokens;
    std::optional<bool> ignoreEOS;
    std::optional<std::set<std::string>> stop;
    std::optional<bool> includeStopStrInOutput;
};

struct TokenGenerationOptions {
    bool cacheRetentionSet = false;
    std::optional<std::chrono::milliseconds> cacheRetentionTtl;
    std::string cacheRetentionScope;
    int64_t cacheRetentionPriority = 0;
    SamplingOptions sampling;
    DecodingOptions decoding;
    StoppingOptions stopping;
    bool returnLogprobs = false;
    bool skipSpecialTokens = true;
    std::optional<uint32_t> maxModelLength;
};

struct AudioInput {
    // Inline bytes are owned; borrowed bytes require the payload to outlive processing.
    std::variant<std::string, std::string_view> data;
    // An empty format requests content detection.
    std::string format;
};

struct SpeechToTextRequest {
    struct Options {
        std::optional<float> temperature;
    };

    AudioInput audio;
    std::optional<std::string> prompt;
    Options options;
};

struct CompletionRequest {
    struct Options {
        TokenGenerationOptions generation;
        bool echo = false;
    };

    std::string prompt;
    Options options;
};

struct ConversationRequest {
    struct Options {
        struct ToolCallingOptions {
            ToolChoiceMode choice = ToolChoiceMode::Auto;
            std::optional<std::string> functionName;
        };

        struct Guidance {
            std::optional<std::string> responseFormat;
        };

        TokenGenerationOptions generation;
        ToolCallingOptions toolCalling;
        Guidance guidance;
        OutputOptions output;
    };

    ov::genai::ChatHistory chatHistory;
    Options options;
};

// TODO: Remove this intermediate variant as handler extraction is split in future PRs.
using CompletionOrConversationRequest = std::variant<CompletionRequest, ConversationRequest>;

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
