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
#include <gtest/gtest.h>
#include <string>
#include <vector>

#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"

using namespace ovms;
using namespace ovms::test;

class MistralToolGuidanceConfigTest : public ::testing::TestWithParam<SerializedToolGrammarCase> {};

const std::vector<SerializedToolGrammarCase> mistralGrammarCases{
    {"AutoGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        ""},
    {"AutoGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "triggered_tags",
  "triggers": ["[TOOL_CALLS]"],
  "tags": [{
    "type": "tag",
    "begin": "[TOOL_CALLS][",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
          {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "const_string", "value": "\"forecast\""},
          {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
        ]}, "end": "}"},
        {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
          {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "const_string", "value": "\"weather\""},
          {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
        ]}, "end": "}"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]"
  }],
  "at_least_one": false,
  "stop_after_first": false
})json"},
    {"AutoGuidanceWithOpenReasoning",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "sequence",
  "elements": [
    {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": "</think>"},
    {
      "type": "triggered_tags",
      "triggers": ["[TOOL_CALLS]"],
      "tags": [{
        "type": "tag",
        "begin": "[TOOL_CALLS][",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
              {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "const_string", "value": "\"forecast\""},
              {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
            ]}, "end": "}"},
            {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
              {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "const_string", "value": "\"weather\""},
              {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
            ]}, "end": "}"}
          ],
          "at_least_one": true,
          "stop_after_first": false
        },
        "end": "]"
      }],
      "at_least_one": false,
      "stop_after_first": false
    }
  ]
})json"},
    {"AutoGuidanceEnabledWithoutTools",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary, {}, {}},
        ""},
    {"RequiredChoiceIgnoresDisabledFlag",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "triggered_tags",
  "triggers": ["[TOOL_CALLS]"],
  "tags": [{
    "type": "tag",
    "begin": "[TOOL_CALLS][",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
          {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "const_string", "value": "\"forecast\""},
          {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
        ]}, "end": "}"},
        {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
          {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "const_string", "value": "\"weather\""},
          {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
        ]}, "end": "}"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]"
  }],
  "at_least_one": true,
  "stop_after_first": false
})json"},
    {"RequiredChoiceClosesOpenReasoningFirst",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "sequence",
  "elements": [
    {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": "</think>"},
    {
      "type": "triggered_tags",
      "triggers": ["[TOOL_CALLS]"],
      "tags": [{
        "type": "tag",
        "begin": "[TOOL_CALLS][",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
              {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "const_string", "value": "\"forecast\""},
              {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
            ]}, "end": "}"},
            {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
              {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "const_string", "value": "\"weather\""},
              {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
            ]}, "end": "}"}
          ],
          "at_least_one": true,
          "stop_after_first": false
        },
        "end": "]"
      }],
      "at_least_one": true,
      "stop_after_first": false
    }
  ]
})json"},
    {"NamedChoiceIgnoresDisabledFlag",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
        R"json({
  "type": "triggered_tags",
  "triggers": ["[TOOL_CALLS]"],
  "tags": [{
    "type": "tag",
    "begin": "[TOOL_CALLS][",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
          {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "const_string", "value": "\"weather\""},
          {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
          {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
        ]}, "end": "}"}
      ],
      "at_least_one": true,
      "stop_after_first": true
    },
    "end": "]"
  }],
  "at_least_one": true,
  "stop_after_first": true
})json"},
    {"NamedChoiceClosesOpenReasoningFirst",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
        R"json({
  "type": "sequence",
  "elements": [
    {"type": "tag", "begin": "", "content": {"type": "any_text"}, "end": "</think>"},
    {
      "type": "triggered_tags",
      "triggers": ["[TOOL_CALLS]"],
      "tags": [{
        "type": "tag",
        "begin": "[TOOL_CALLS][",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "{", "content": {"type": "sequence", "elements": [
              {"type": "regex", "pattern": "[ \\t\\r\\n]*\"name\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "const_string", "value": "\"weather\""},
              {"type": "regex", "pattern": "[ \\t\\r\\n]*,[ \\t\\r\\n]*\"arguments\"[ \\t\\r\\n]*:[ \\t\\r\\n]*"},
              {"type": "json_schema", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}
            ]}, "end": "}"}
          ],
          "at_least_one": true,
          "stop_after_first": true
        },
        "end": "]"
      }],
      "at_least_one": true,
      "stop_after_first": true
    }
  ]
})json"},
};

TEST_P(MistralToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    const ConversationRequest request = makeToolGuidanceConversation(testCase.input);

    const std::string prompt = testCase.input.promptState == PromptState::OpenReasoning ? "<think>\n" : "";
    const auto context = testCase.input.promptState == PromptState::OpenReasoning
                             ? determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen3"), prompt)
                             : ModelGenerationContext{};
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder builder{{}, "mistral", guidanceEnabled, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request.options.guidance, getChatTemplateEnableThinking(request.chatHistory), PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling), context, "qwen3");
    expectGrammarJson(builder.getConfig(), testCase.expectedGrammarJson);
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, MistralToolGuidanceConfigTest,
    ::testing::ValuesIn(mistralGrammarCases),
    [](const ::testing::TestParamInfo<SerializedToolGrammarCase>& info) { return info.param.name; });
