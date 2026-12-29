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
#include <utility>

#include "src/llm/io_processing/qwen3coder/qwen3coder_tool_parser.hpp"

namespace ovms {

// Qwen4 reuses the Qwen3-Coder XML tool-call grammar (<tool_call><function=...><parameter=...>),
// with Qwen4's protocol rules:
// - `<tool_call>` and `</tool_call>` are registered as special tokens in Qwen4 checkpoints, so
//   phase entry uses token-ID detection and the tool phase decodes with skip_special_tokens=false.
// - A tool call opens only on `<tool_call>` (bare `<function=...>` in ordinary text stays content).
class Qwen4ToolParser : public Qwen3CoderToolParser {
public:
    Qwen4ToolParser() = delete;

    static OutputParsingConfig getDefaultToolParsingConfig() {
        OutputParsingConfig cfg = Qwen3CoderToolParser::getDefaultToolParsingConfig(/*allowBareFunctionStartTag=*/false);
        cfg.tokenIdStartTags = {TOOL_START_TAG};
        cfg.needsSpecialTokens = true;
        return cfg;
    }

    explicit Qwen4ToolParser(ov::genai::Tokenizer& tokenizer, const ToolsSchemas_t& toolSchemas,
        std::optional<OutputParsingConfig> configOverride, const ModelGenerationContext& context) :
        Qwen3CoderToolParser(tokenizer, toolSchemas,
            configOverride.has_value() ? std::move(*configOverride) : getDefaultToolParsingConfig(),
            context,
            /*allowBareFunctionStartTag=*/false) {}
};

}  // namespace ovms
