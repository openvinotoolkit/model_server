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
#pragma once

#include <openvino/genai/tokenizer.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/port/rapidjson_document.hpp"

#include "src/llm/io_processing/base_output_parser.hpp"
#include "src/llm/io_processing/partial_json_builder.hpp"

namespace ovms {
class MistralToolParser : public BaseOutputParser {
    const int64_t botTokenId = 5;  // [TOOL_CALLS]

    // [TOOL_CALLS] is not visible during streaming, because it is special token
    // Instead we base on the expected JSON structure start
    const std::string streamingParsingStartTag = "[{\"";

    /////////////////////////////////////////////////
    // Streaming required members
    enum InternalState {
        AWAITING_START_TAG,
        AWAITING_TOOL_CALLS_OPENING_BRACKET,
        AWAITING_TOOL_CALL_OPENING_BRACE,
        PROCESSING_TOOL_CALL
    };

    InternalState internalState = AWAITING_START_TAG;
    rapidjson::Document lastJson;
    PartialJsonBuilder jsonBuilder;
    // Index to track the current tool call being processed (-1 means no tool call has been started yet)
    int toolCallIndex = -1;
    // Flag to indicate if double quote has been added at the beginning of arguments
    bool argumentsQuotesOpened = false;
    std::string unprocessedBuffer;

    // Stack of opened braces to track nested structures while in arguments collection phase
    // Starting with 1, since we count the tool call opening brace and expect it to be closed as arguments end
    size_t openBracesCount = 1;

    void movePostColonContentToUnprocessedBuffer(std::string& chunk);
    void movePostToolCallEndContentToUnprocessedBuffer();
    void updateOpenBracesCount(const std::string& chunk);
    void handleGenerationFinish(std::string& chunk) const;
    void handleEndOfToolCall(std::string& chunk);
    void openArgumentsString(std::string& chunk) const;
    void clearState();
    ///////////////////////////////////////////////////////////

public:
    MistralToolParser() = delete;

    static OutputParsingConfig defaultParsingConfig() {
        OutputParsingConfig cfg;
        cfg.startTags = {"[TOOL_CALLS]", "[{\""};  // [TOOL_CALLS] for direct text, [{" as fallback
        return cfg;
    }

    explicit MistralToolParser(ov::genai::Tokenizer& tokenizer,
        std::optional<OutputParsingConfig> configOverride, const ModelGenerationContext& context, const OutputParserSettings& settings = {}) :
        BaseOutputParser(tokenizer,
            configOverride.has_value() ? std::move(*configOverride) : defaultParsingConfig(), context, settings.toolTagsAreSpecialTokens) {}

    void resetState() override {
        internalState = AWAITING_START_TAG;
        lastJson.SetNull();
        jsonBuilder.clear();
        toolCallIndex = -1;
        argumentsQuotesOpened = false;
    }

    std::optional<Delta> parseChunk(const std::string& chunk, const std::vector<int64_t>& tokens, ov::genai::GenerationFinishReason finishReason) override;
};
}  // namespace ovms
