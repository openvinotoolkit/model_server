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
#include "src/port/rapidjson_document.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"

using namespace ovms;
using namespace ovms::test;

namespace {

const std::string parameterlessFunctionSchema =
    R"({"additionalProperties":false,"properties":{},"type":"object"})";

const std::vector<SerializedToolGrammarCase> qwen3CoderGrammarCases{
    {"AutoGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        ""},
    {"AutoGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "triggered_tags",
  "triggers": ["<tool_call>"],
  "tags": [
    {"type": "tag", "begin": "<tool_call>\n<function=forecast>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
     "end": "\n</function>\n</tool_call>"},
    {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
     "end": "\n</function>\n</tool_call>"}
  ],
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
      "triggers": ["<tool_call>"],
      "tags": [
        {"type": "tag", "begin": "<tool_call>\n<function=forecast>\n",
         "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
         "end": "\n</function>\n</tool_call>"},
        {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
         "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
         "end": "\n</function>\n</tool_call>"}
      ],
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
  "triggers": ["<tool_call>"],
  "tags": [
    {"type": "tag", "begin": "<tool_call>\n<function=forecast>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
     "end": "\n</function>\n</tool_call>"},
    {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
     "end": "\n</function>\n</tool_call>"}
  ],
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
      "triggers": ["<tool_call>"],
      "tags": [
        {"type": "tag", "begin": "<tool_call>\n<function=forecast>\n",
         "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
         "end": "\n</function>\n</tool_call>"},
        {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
         "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
         "end": "\n</function>\n</tool_call>"}
      ],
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
  "triggers": ["<tool_call>"],
  "tags": [
    {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
     "end": "\n</function>\n</tool_call>"}
  ],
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
      "triggers": ["<tool_call>"],
      "tags": [
        {"type": "tag", "begin": "<tool_call>\n<function=weather>\n",
         "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
         "end": "\n</function>\n</tool_call>"}
      ],
      "at_least_one": true,
      "stop_after_first": true
    }
  ]
})json"},
};

}  // namespace

class Qwen3CoderToolGuidanceConfigTest : public ::testing::TestWithParam<SerializedToolGrammarCase> {};

TEST_P(Qwen3CoderToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    const OpenAIRequest request = makeToolGuidanceRequest(testCase.input);

    const std::string prompt = testCase.input.promptState == PromptState::OpenReasoning ? "<think>\n" : "";
    const auto context = testCase.input.promptState == PromptState::OpenReasoning
                             ? determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen3"), prompt)
                             : ModelGenerationContext{};
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder builder{{}, "qwen3coder", guidanceEnabled, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, context, "qwen3");
    expectGrammarJson(builder.getConfig(), testCase.expectedGrammarJson);
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, Qwen3CoderToolGuidanceConfigTest,
    ::testing::ValuesIn(qwen3CoderGrammarCases),
    [](const ::testing::TestParamInfo<SerializedToolGrammarCase>& info) { return info.param.name; });

struct ParameterlessSchemaCase {
    const char* name;
    ParsedSchemaPointer parsedSchemaPointer;
};

const std::vector<ParameterlessSchemaCase> parameterlessSchemaCases{
    {"ParsedDocumentPointerPresent", ParsedSchemaPointer::Present},
    {"ParsedDocumentPointerAbsent", ParsedSchemaPointer::Absent},
};

class Qwen3CoderParameterlessSchemaConfigTest : public ::testing::TestWithParam<ParameterlessSchemaCase> {};

TEST_P(Qwen3CoderParameterlessSchemaConfigTest, UsesEmptyParameterBlock) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    rapidjson::Document schemaDoc;
    schemaDoc.Parse(parameterlessFunctionSchema.c_str());
    ASSERT_FALSE(schemaDoc.HasParseError());
    OpenAIRequest request;
    request.toolChoice = ToolChoiceMode::Required;
    auto* parsedSchema = testCase.parsedSchemaPointer == ParsedSchemaPointer::Present ? &schemaDoc : nullptr;
    request.toolNameSchemaMap.emplace("clock", ToolSchemaWrapper{parsedSchema, parameterlessFunctionSchema});
    GenerationConfigBuilder builder{{}, "qwen3coder", false, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, {}, "");
    expectGrammarJson(builder.getConfig(), R"json({
  "type": "triggered_tags",
  "triggers": ["<tool_call>"],
  "tags": [
    {"type": "tag", "begin": "<tool_call>\n<function=clock>\n",
     "content": {"type": "regex", "pattern": "[ \\t\\r\\n]*"},
     "end": "\n</function>\n</tool_call>"}
  ],
  "at_least_one": true,
  "stop_after_first": false
})json");
    EXPECT_EQ(request.toolNameSchemaMap.at("clock").stringRepr, parameterlessFunctionSchema);
}

INSTANTIATE_TEST_SUITE_P(ParsedSchemaPointer, Qwen3CoderParameterlessSchemaConfigTest,
    ::testing::ValuesIn(parameterlessSchemaCases),
    [](const ::testing::TestParamInfo<ParameterlessSchemaCase>& info) { return info.param.name; });

TEST(Qwen3CoderToolGuidanceConfigTest, EmptyPropertiesWithExtraConstraintsKeepSchemaConversion) {
    const std::string schema = R"({"type":"object","properties":{},"additionalProperties":false,"minProperties":1})";
    OpenAIRequest request;
    request.toolChoice = ToolChoiceMode::Required;
    request.toolNameSchemaMap.emplace("clock", ToolSchemaWrapper{nullptr, schema});
    GenerationConfigBuilder builder{{}, "qwen3coder", false, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, {}, "");
    expectGrammarJson(builder.getConfig(), R"json({
  "type": "triggered_tags",
  "triggers": ["<tool_call>"],
  "tags": [
    {"type": "tag", "begin": "<tool_call>\n<function=clock>\n",
     "content": {"type": "qwen_xml_parameter", "json_schema": {"type":"object","properties":{},"additionalProperties":false,"minProperties":1}},
     "end": "\n</function>\n</tool_call>"}
  ],
  "at_least_one": true,
  "stop_after_first": false
})json");
}
