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

#include "src/llm/io_processing/qwen3/reasoning_parser.hpp"

namespace ovms {

// Qwen4 reasoning reuses Qwen3's <think>/</think> parser with Qwen4's protocol rules:
// - `<think>` and `</think>` are special tokens in Qwen4 checkpoints, so token-ID start detection
//   and special-token decoding during reasoning are enabled by default.
// - When thinking is disabled (via `enable_thinking=false` or `reasoning_effort="off"`), the
//   Qwen4 chat template terminates the prompt with `<think></think>` (`completedInPrompt == true`),
//   so the generated output never opens a reasoning block and is treated purely as content/tool calls.
class Qwen4ReasoningParser : public Qwen3ReasoningParser {
public:
    Qwen4ReasoningParser() = delete;

    static OutputParsingConfig getDefaultReasoningParsingConfig() {
        OutputParsingConfig cfg = Qwen3ReasoningParser::getDefaultReasoningParsingConfig();
        cfg.tokenIdStartTags = {"<think>"};
        cfg.needsSpecialTokens = true;
        return cfg;
    }

    explicit Qwen4ReasoningParser(ov::genai::Tokenizer& tokenizer,
        std::optional<OutputParsingConfig> configOverride, const ModelGenerationContext& context) :
        Qwen3ReasoningParser(tokenizer,
            [&]() {
                if (configOverride.has_value()) {
                    return std::move(*configOverride);
                }
                if (context.reasoning.completedInPrompt) {
                    return OutputParsingConfig{};
                }
                return withDetectedSpecialTokens(getDefaultReasoningParsingConfig(), context.reasoning.tagsAreSpecialTokens);
            }(),
            context) {}

    std::optional<Delta> parseChunk(const std::string& chunk, const std::vector<int64_t>& tokens, ov::genai::GenerationFinishReason finishReason) override {
        if (parsingConfig.startTags.empty() || parsingConfig.endTags.empty()) {
            return std::nullopt;
        }
        return Qwen3ReasoningParser::parseChunk(chunk, tokens, finishReason);
    }
};

}  // namespace ovms
