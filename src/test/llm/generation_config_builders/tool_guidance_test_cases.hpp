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

#include <gtest/gtest.h>
#include <openvino/genai/generation_config.hpp>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "src/llm/apis/openai_request.hpp"
#include "src/port/rapidjson_document.hpp"

namespace ovms::test {

enum class ServerGuidance {
    Disabled,  // Deployment enable_tool_guided_generation=false.
    Enabled,   // Deployment enable_tool_guided_generation=true.
};

enum class PromptState {
    NotApplicable,  // Prompt state is not relevant to this case.
    Ordinary,       // The rendered prompt does not end inside a reasoning segment.
    OpenReasoning,  // The rendered prompt ends inside an unfinished reasoning segment.
};

inline constexpr std::string_view echoArgumentsSchema =
    R"({"type":"object","properties":{"value":{"type":"integer"}},"required":["value"],"additionalProperties":false})";
inline constexpr std::string_view otherArgumentsSchema =
    R"({"type":"object","properties":{"label":{"type":"string"}},"required":["label"],"additionalProperties":false})";
inline constexpr std::string_view weatherAndForecastArgumentsSchema =
    R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";

enum class ParsedSchemaPointer {
    Present,  // ToolSchemaWrapper carries a parsed RapidJSON schema pointer.
    Absent,   // ToolSchemaWrapper carries only the serialized schema string.
};

struct ToolDefinition {
    std::string_view name;
    std::string_view parametersSchema;
};

struct ToolGuidanceInput {
    ToolChoiceMode toolChoice;
    ServerGuidance serverGuidance;
    PromptState promptState;
    std::vector<ToolDefinition> tools;
    std::string_view selectedFunctionName;
};

struct SerializedToolGrammarCase {
    const char* name;
    ToolGuidanceInput input;
    std::string_view expectedGrammarJson;  // Structural-tag JSON; empty when no grammar should be configured.
};

// Compares parsed JSON so formatting and key order do not matter; prints the actual grammar on mismatch.
inline void expectGrammarJson(const ov::genai::GenerationConfig& config, std::string_view expectedGrammarJson) {
    ASSERT_EQ(config.structured_output_config.has_value(), !expectedGrammarJson.empty());
    if (expectedGrammarJson.empty()) {
        return;
    }
    using SOC = ov::genai::StructuredOutputConfig;
    ASSERT_TRUE(config.structured_output_config->structural_tags_config.has_value());
    const auto& structuralTag = std::get<SOC::StructuralTag>(*config.structured_output_config->structural_tags_config);
    const std::string actualGrammarJson = std::visit(
        [](const auto& tag) { return SOC::structural_tag_to_json(tag); }, structuralTag);
    rapidjson::Document actual;
    actual.Parse(actualGrammarJson.c_str());
    ASSERT_FALSE(actual.HasParseError()) << actualGrammarJson;
    rapidjson::Document expected;
    expected.Parse(std::string(expectedGrammarJson).c_str());
    ASSERT_FALSE(expected.HasParseError()) << "Expected grammar is not valid JSON";
    const rapidjson::Value& actualValue = actual;
    EXPECT_TRUE(actualValue == expected) << "Actual grammar JSON:\n"
                                         << actualGrammarJson;
}

inline OpenAIRequest makeToolGuidanceRequest(const ToolGuidanceInput& input) {
    OpenAIRequest request;
    request.toolChoice = input.toolChoice;
    if (!input.selectedFunctionName.empty()) {
        request.toolChoiceFunctionName = std::string(input.selectedFunctionName);
    }
    for (const auto& tool : input.tools) {
        request.toolNameSchemaMap.emplace(std::string(tool.name),
            ToolSchemaWrapper{nullptr, std::string(tool.parametersSchema)});
    }
    return request;
}

inline ConversationRequest makeToolGuidanceConversation(const ToolGuidanceInput& input) {
    ConversationRequest request;
    request.options.toolCalling.choice = input.toolChoice;
    if (!input.selectedFunctionName.empty()) {
        request.options.toolCalling.functionName = std::string(input.selectedFunctionName);
    }
    auto tools = ov::genai::JsonContainer::array();
    for (const auto& tool : input.tools) {
        auto function = ov::genai::JsonContainer::object();
        function["name"] = std::string(tool.name);
        function["parameters"] = ov::genai::JsonContainer::from_json_string(std::string(tool.parametersSchema));
        auto definition = ov::genai::JsonContainer::object();
        definition["type"] = "function";
        definition["function"] = function;
        tools.push_back(definition);
    }
    request.chatHistory.set_tools(tools);
    return request;
}

}  // namespace ovms::test
