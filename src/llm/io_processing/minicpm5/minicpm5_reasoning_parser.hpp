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
#include "src/llm/io_processing/qwen3/reasoning_parser.hpp"
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ovms {
// MiniCPM5 reasoning uses the same <think>/<\think> grammar as Qwen3. The tags are added tokens
// but not special in the MiniCPM5 tokenizer, so special-token handling is kept explicit here.
class Minicpm5ReasoningParser : public Qwen3ReasoningParser {
public:
    Minicpm5ReasoningParser() = delete;

    static OutputParsingConfig getDefaultReasoningParsingConfig() {
        OutputParsingConfig cfg;
        cfg.startTags = {"<think>"};
        cfg.tokenIdStartTags = {"<think>"};
        cfg.endTags = {"</think>"};
        cfg.needsSpecialTokens = true;
        cfg.defaultDecodingWithSpecialTokens = true;
        return cfg;
    }

    explicit Minicpm5ReasoningParser(ov::genai::Tokenizer& tokenizer,
        std::optional<OutputParsingConfig> configOverride, const ModelGenerationContext& context) :
        Qwen3ReasoningParser(tokenizer,
            configOverride.has_value() ? std::move(*configOverride) : withDetectedSpecialTokens(getDefaultReasoningParsingConfig(), tokenizer), context) {}
};
}  // namespace ovms
