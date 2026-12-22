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
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"
#include "src/test/platform_utils.hpp"

using namespace ovms;
using namespace ovms::test;

namespace {

const std::vector<SerializedToolGrammarCase> lfm2GrammarCases{
    {"AutoGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        ""},
    {"AutoGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        R"json({
  "type": "triggered_tags",
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "forecast(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "city="},
          {"type": "json_schema", "json_schema": {"type":"string"}}
        ]}, "end": ")"},
        {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "city="},
          {"type": "json_schema", "json_schema": {"type":"string"}}
        ]}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]<|tool_call_end|>"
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
      "triggers": ["<|tool_call_start|>"],
      "tags": [{
        "type": "tag",
        "begin": "<|tool_call_start|>[",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "forecast(", "content": {"type": "sequence", "elements": [
              {"type": "const_string", "value": "city="},
              {"type": "json_schema", "json_schema": {"type":"string"}}
            ]}, "end": ")"},
            {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
              {"type": "const_string", "value": "city="},
              {"type": "json_schema", "json_schema": {"type":"string"}}
            ]}, "end": ")"}
          ],
          "at_least_one": true,
          "stop_after_first": false
        },
        "end": "]<|tool_call_end|>"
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
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "forecast(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "city="},
          {"type": "json_schema", "json_schema": {"type":"string"}}
        ]}, "end": ")"},
        {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "city="},
          {"type": "json_schema", "json_schema": {"type":"string"}}
        ]}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]<|tool_call_end|>"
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
      "triggers": ["<|tool_call_start|>"],
      "tags": [{
        "type": "tag",
        "begin": "<|tool_call_start|>[",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "forecast(", "content": {"type": "sequence", "elements": [
              {"type": "const_string", "value": "city="},
              {"type": "json_schema", "json_schema": {"type":"string"}}
            ]}, "end": ")"},
            {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
              {"type": "const_string", "value": "city="},
              {"type": "json_schema", "json_schema": {"type":"string"}}
            ]}, "end": ")"}
          ],
          "at_least_one": true,
          "stop_after_first": false
        },
        "end": "]<|tool_call_end|>"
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
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "city="},
          {"type": "json_schema", "json_schema": {"type":"string"}}
        ]}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": true
    },
    "end": "]<|tool_call_end|>"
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
      "triggers": ["<|tool_call_start|>"],
      "tags": [{
        "type": "tag",
        "begin": "<|tool_call_start|>[",
        "content": {
          "type": "tags_with_separator",
          "separator": ", ",
          "tags": [
            {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
              {"type": "const_string", "value": "city="},
              {"type": "json_schema", "json_schema": {"type":"string"}}
            ]}, "end": ")"}
          ],
          "at_least_one": true,
          "stop_after_first": true
        },
        "end": "]<|tool_call_end|>"
      }],
      "at_least_one": true,
      "stop_after_first": true
    }
  ]
})json"},
};

constexpr std::string_view optionalQueryRequiredCityOptionalDaysSchema =
    R"({"type":"object","properties":{"query":{"type":"string"},"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]})";
constexpr std::string_view parameterlessSchema = R"({"type":"object","properties":{},"additionalProperties":false})";
constexpr std::string_view sharedDefinitionsSchema =
    R"({"type":"object","properties":{"place":{"$ref":"#/$defs/city"}},"required":["place"],"$defs":{"city":{"type":"string"}}})";
constexpr std::string_view alternativeArgumentsSchema =
    R"({"type":"object","anyOf":[{"properties":{"city":{"type":"string"}}},{"properties":{"zip":{"type":"string"}}}]})";
constexpr std::string_view unencodableArgumentNameSchema =
    R"({"type":"object","properties":{"a=b":{"type":"string"}},"required":["a=b"]})";
// Inside the parameters schema the reference means the root string definition, not the property's own integer one.
constexpr std::string_view shadowedDefinitionsSchema =
    R"({"type":"object","properties":{"place":{"$ref":"#/$defs/T","$defs":{"T":{"type":"integer"}}}},"required":["place"],"$defs":{"T":{"type":"string"}}})";
// The reference means the root string "label", but after splitting it would resolve to the argument's own integer "label".
constexpr std::string_view crossPropertyReferenceSchema =
    R"({"type":"object","properties":{"label":{"type":"string"},"code":{"$ref":"#/properties/label","properties":{"label":{"type":"integer"}}}},"required":["code"]})";
constexpr std::string_view definitionReferencingPropertySchema =
    R"({"type":"object","properties":{"place":{"$ref":"#/$defs/A"}},"required":["place"],"$defs":{"A":{"$ref":"#/properties/other"}}})";
constexpr std::string_view referenceLikeLiteralSchema =
    R"({"type":"object","properties":{"marker":{"const":{"$ref":"#"}}},"required":["marker"]})";

std::string stringArgumentsSchema(size_t argumentCount, bool firstArgumentRequired) {
    std::string schema = R"({"type":"object","properties":{)";
    for (size_t index = 0; index < argumentCount; ++index) {
        schema += (index == 0 ? "" : ",") + std::string("\"a") + std::to_string(index) + R"(":{"type":"string"})";
    }
    return schema + "}" + (firstArgumentRequired ? R"(,"required":["a0"]})" : "}");
}

void configureStructuredGeneration(GenerationConfigBuilder& builder, const ConversationRequest& request) {
    builder.configureStructuredGeneration(request.options.guidance, getChatTemplateEnableThinking(request.chatHistory), PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling), {}, "");
}

ov::genai::GenerationConfig buildRequiredChoiceGrammar(std::string_view toolName, std::string_view schema) {
    const ConversationRequest request = makeToolGuidanceConversation({ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{toolName, schema}}, {}});
    GenerationConfigBuilder builder{{}, "lfm2", false, DecodingMethod::STANDARD};
    configureStructuredGeneration(builder, request);
    return builder.getConfig();
}

#ifdef _WIN32
const std::string lfm2TokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\LFM2-24B-A2B-int4-ov";
const std::string lfm25TokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\LFM2.5-8B-A1B-int4-ov";
#else
// Hardcoded for usage in docker container
const std::string lfm2TokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/LFM2-24B-A2B-int4-ov";
const std::string lfm25TokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/LFM2.5-8B-A1B-int4-ov";
#endif

}  // namespace

class Lfm2ToolGuidanceConfigTest : public ::testing::TestWithParam<SerializedToolGrammarCase> {};

TEST_P(Lfm2ToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    const ConversationRequest request = makeToolGuidanceConversation(testCase.input);

    const std::string prompt = testCase.input.promptState == PromptState::OpenReasoning ? "<think>\n" : "";
    const auto context = testCase.input.promptState == PromptState::OpenReasoning
                             ? determineModelGenerationContext(getDefaultReasoningParsingConfig("lfm2"), prompt)
                             : ModelGenerationContext{};
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder builder{{}, "lfm2", guidanceEnabled, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request.options.guidance, getChatTemplateEnableThinking(request.chatHistory), PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling), context, "lfm2");
    expectGrammarJson(builder.getConfig(), testCase.expectedGrammarJson);
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, Lfm2ToolGuidanceConfigTest,
    ::testing::ValuesIn(lfm2GrammarCases),
    [](const ::testing::TestParamInfo<SerializedToolGrammarCase>& info) { return info.param.name; });

TEST(Lfm2ArgumentGrammarTest, ArgumentsFollowDeclaredOrderAndOptionalOnesMayBeSkipped) {
    expectGrammarJson(buildRequiredChoiceGrammar("search", optionalQueryRequiredCityOptionalDaysSchema), R"json({
  "type": "triggered_tags",
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "search(", "content": {"type": "or", "elements": [
          {"type": "sequence", "elements": [
            {"type": "sequence", "elements": [{"type": "const_string", "value": "query="}, {"type": "json_schema", "json_schema": {"type":"string"}}]},
            {"type": "sequence", "elements": [{"type": "const_string", "value": ", city="}, {"type": "json_schema", "json_schema": {"type":"string"}}]},
            {"type": "or", "elements": [
              {"type": "sequence", "elements": [{"type": "const_string", "value": ", days="}, {"type": "json_schema", "json_schema": {"type":"integer"}}]},
              {"type": "grammar", "grammar": "root ::= \"\""}
            ]}
          ]},
          {"type": "sequence", "elements": [
            {"type": "sequence", "elements": [{"type": "const_string", "value": "city="}, {"type": "json_schema", "json_schema": {"type":"string"}}]},
            {"type": "or", "elements": [
              {"type": "sequence", "elements": [{"type": "const_string", "value": ", days="}, {"type": "json_schema", "json_schema": {"type":"integer"}}]},
              {"type": "grammar", "grammar": "root ::= \"\""}
            ]}
          ]}
        ]}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]<|tool_call_end|>"
  }],
  "at_least_one": true,
  "stop_after_first": false
})json");
}

TEST(Lfm2ArgumentGrammarTest, ParameterlessToolAcceptsOnlyEmptyCall) {
    expectGrammarJson(buildRequiredChoiceGrammar("clock", parameterlessSchema), R"json({
  "type": "triggered_tags",
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "clock(", "content": {"type": "grammar", "grammar": "root ::= \"\""}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]<|tool_call_end|>"
  }],
  "at_least_one": true,
  "stop_after_first": false
})json");
}

TEST(Lfm2ArgumentGrammarTest, LiteralValuesAreNotTreatedAsReferences) {
    EXPECT_TRUE(buildRequiredChoiceGrammar("mark", referenceLikeLiteralSchema).structured_output_config.has_value());
}

TEST(Lfm2ArgumentGrammarTest, SchemaDefinitionsTravelWithEachArgument) {
    expectGrammarJson(buildRequiredChoiceGrammar("weather", sharedDefinitionsSchema), R"json({
  "type": "triggered_tags",
  "triggers": ["<|tool_call_start|>"],
  "tags": [{
    "type": "tag",
    "begin": "<|tool_call_start|>[",
    "content": {
      "type": "tags_with_separator",
      "separator": ", ",
      "tags": [
        {"type": "tag", "begin": "weather(", "content": {"type": "sequence", "elements": [
          {"type": "const_string", "value": "place="},
          {"type": "json_schema", "json_schema": {"$ref":"#/$defs/city","$defs":{"city":{"type":"string"}}}}
        ]}, "end": ")"}
      ],
      "at_least_one": true,
      "stop_after_first": false
    },
    "end": "]<|tool_call_end|>"
  }],
  "at_least_one": true,
  "stop_after_first": false
})json");
}

TEST(Lfm2GrammarFailureTest, ExplicitChoicesRejectSchemasThatCannotBeEncoded) {
    for (const std::string_view schema : {alternativeArgumentsSchema, unencodableArgumentNameSchema, shadowedDefinitionsSchema,
             crossPropertyReferenceSchema, definitionReferencingPropertySchema}) {
        for (const auto choice : {ToolChoiceMode::Required, ToolChoiceMode::NamedFunction}) {
            const std::string_view selectedFunction = choice == ToolChoiceMode::NamedFunction ? "weather" : "";
            const ConversationRequest request = makeToolGuidanceConversation({choice, ServerGuidance::Disabled, PromptState::NotApplicable,
                {{"weather", schema}}, selectedFunction});
            GenerationConfigBuilder builder{{}, "lfm2", false, DecodingMethod::STANDARD};

            EXPECT_THROW(configureStructuredGeneration(builder, request), std::invalid_argument) << schema;
        }
    }
}

TEST(Lfm2GrammarFailureTest, AutomaticChoiceFallsBackWhenSchemaCannotBeEncoded) {
    // A real tokenizer keeps grammar validation passing, so only the schema rejection can clear the grammar.
    ov::genai::Tokenizer tokenizer(lfm2TokenizerPath);
    const ConversationRequest request = makeToolGuidanceConversation({ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", alternativeArgumentsSchema}}, {}});
    GenerationConfigBuilder builder{{}, "lfm2", true, DecodingMethod::STANDARD};

    EXPECT_NO_THROW(builder.build(request, {}, "", tokenizer));
    EXPECT_FALSE(builder.getConfig().structured_output_config.has_value());
}

TEST(Lfm2GrammarSizeTest, RejectsTooManyOptionalArgumentsBeforeFirstRequiredOne) {
    const std::string schema = stringArgumentsSchema(50, false);
    const ConversationRequest request = makeToolGuidanceConversation({ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{"search", schema}}, {}});
    GenerationConfigBuilder builder{{}, "lfm2", false, DecodingMethod::STANDARD};

    EXPECT_THROW(configureStructuredGeneration(builder, request), std::invalid_argument);
}

TEST(Lfm2GrammarSizeTest, AcceptsManyArgumentsWhenFirstOneIsRequired) {
    const std::string schema = stringArgumentsSchema(100, true);
    const ConversationRequest request = makeToolGuidanceConversation({ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{"search", schema}}, {}});
    GenerationConfigBuilder builder{{}, "lfm2", false, DecodingMethod::STANDARD};

    EXPECT_NO_THROW(configureStructuredGeneration(builder, request));
    EXPECT_TRUE(builder.getConfig().structured_output_config.has_value());
}

// LFM2 and LFM2.5 assign different token IDs to the tool-call markers.
class Lfm2GrammarValidationTest : public ::testing::TestWithParam<std::string> {};

TEST_P(Lfm2GrammarValidationTest, RequiredChoiceGrammarCompilesForModelTokenizer) {
    ov::genai::Tokenizer tokenizer(GetParam());
    const ConversationRequest request = makeToolGuidanceConversation({ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{"search", optionalQueryRequiredCityOptionalDaysSchema}, {"clock", parameterlessSchema}}, {}});
    GenerationConfigBuilder builder{{}, "lfm2", false, DecodingMethod::STANDARD};

    EXPECT_NO_THROW(builder.build(request, {}, "", tokenizer));
    EXPECT_TRUE(builder.getConfig().structured_output_config.has_value());
}

INSTANTIATE_TEST_SUITE_P(ModelTokenizers, Lfm2GrammarValidationTest,
    ::testing::Values(lfm2TokenizerPath, lfm25TokenizerPath),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.index == 0 ? "LFM2" : "LFM25"; });
