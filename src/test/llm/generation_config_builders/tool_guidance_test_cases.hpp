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

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "src/llm/apis/openai_request.hpp"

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

enum class ToolSet {
    None,                // OpenAIRequest contains no function tools.
    EchoOnly,            // A single echo function is available (GPT-OSS cases).
    EchoAndOther,        // Two functions are available to test selection among tools.
    WeatherOnly,         // A single weather function is available (Mistral/Qwen3-Coder cases).
    WeatherAndForecast,  // Two related functions are available to test tool alternatives.
};

enum class GrammarRoot {
    Absent,                    // No structured-output grammar should be configured.
    ToolGrammar,               // Root is the format's triggered tool grammar.
    ReasoningThenToolGrammar,  // Root is an unfinished reasoning tag followed by tool grammar.
    AssistantTurnGrammar,      // Root constrains assistant-turn paths, including tool and non-tool messages.
};

enum class CallPolicy {
    NotApplied,      // No tool-guidance grammar is expected.
    OptionalCalls,   // Guidance is active, but the model may answer without calling a tool.
    AtLeastOneCall,  // tool_choice="required"; one or more calls are allowed.
    ExactlyOneCall,  // A named function choice; exactly one call to that function is required.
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

struct ExpectedToolGrammar {
    GrammarRoot root;
    CallPolicy callPolicy;
    std::size_t selectableTools;
};

struct ToolGuidanceCase {
    const char* name;
    ToolGuidanceInput input;
    ExpectedToolGrammar expected;
};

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

}  // namespace ovms::test
