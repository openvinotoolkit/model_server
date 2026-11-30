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

const std::vector<ToolGuidanceCase> qwen3CoderGrammarCases{
    {"AutoGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        {GrammarRoot::Absent, CallPolicy::NotApplied, 0}},
    {"AutoGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        {GrammarRoot::ToolGrammar, CallPolicy::OptionalCalls, 2}},
    {"AutoGuidanceWithOpenReasoning",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        {GrammarRoot::ReasoningThenToolGrammar, CallPolicy::OptionalCalls, 2}},
    {"AutoGuidanceEnabledWithoutTools",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::Ordinary, {}, {}},
        {GrammarRoot::Absent, CallPolicy::NotApplied, 0}},
    {"RequiredChoiceIgnoresDisabledFlag",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        {GrammarRoot::ToolGrammar, CallPolicy::AtLeastOneCall, 2}},
    {"RequiredChoiceClosesOpenReasoningFirst",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}, {"forecast", weatherAndForecastArgumentsSchema}}, {}},
        {GrammarRoot::ReasoningThenToolGrammar, CallPolicy::AtLeastOneCall, 2}},
    {"NamedChoiceIgnoresDisabledFlag",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::Ordinary,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
        {GrammarRoot::ToolGrammar, CallPolicy::ExactlyOneCall, 1}},
    {"NamedChoiceClosesOpenReasoningFirst",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::OpenReasoning,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
        {GrammarRoot::ReasoningThenToolGrammar, CallPolicy::ExactlyOneCall, 1}},
};

}  // namespace

class Qwen3CoderToolGuidanceConfigTest : public ::testing::TestWithParam<ToolGuidanceCase> {};

TEST_P(Qwen3CoderToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    using SOC = ov::genai::StructuredOutputConfig;
    const OpenAIRequest request = makeToolGuidanceRequest(testCase.input);

    const std::string prompt = testCase.input.promptState == PromptState::OpenReasoning ? "<think>\n" : "";
    const auto context = testCase.input.promptState == PromptState::OpenReasoning
                             ? determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen3"), prompt)
                             : ModelGenerationContext{};
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder builder{{}, "qwen3coder", guidanceEnabled, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, context, "qwen3");
    const auto& config = builder.getConfig();
    const bool grammarExpected = testCase.expected.root != GrammarRoot::Absent;
    ASSERT_EQ(config.structured_output_config.has_value(), grammarExpected);
    if (!grammarExpected)
        return;

    const auto& root = std::get<SOC::StructuralTag>(*config.structured_output_config->structural_tags_config);
    std::shared_ptr<SOC::TriggeredTags> tags;
    if (testCase.expected.root == GrammarRoot::ReasoningThenToolGrammar) {
        const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(root);
        ASSERT_EQ(sequence->elements.size(), 2);
        const auto reasoning = std::get<std::shared_ptr<SOC::Tag>>(sequence->elements[0]);
        EXPECT_TRUE(reasoning->begin.empty());
        EXPECT_EQ(reasoning->end, "</think>");
        EXPECT_TRUE(std::holds_alternative<SOC::AnyText>(reasoning->content));
        tags = std::get<std::shared_ptr<SOC::TriggeredTags>>(sequence->elements[1]);
    } else {
        tags = std::get<std::shared_ptr<SOC::TriggeredTags>>(root);
    }

    EXPECT_EQ(testCase.expected.root == GrammarRoot::ReasoningThenToolGrammar,
        testCase.input.promptState == PromptState::OpenReasoning);
    ASSERT_EQ(tags->triggers, std::vector<std::string>{"<tool_call>"});
    ASSERT_EQ(tags->tags.size(), testCase.expected.selectableTools);
    EXPECT_EQ(tags->at_least_one, testCase.expected.callPolicy == CallPolicy::AtLeastOneCall ||
                                      testCase.expected.callPolicy == CallPolicy::ExactlyOneCall);
    EXPECT_EQ(tags->stop_after_first, testCase.expected.callPolicy == CallPolicy::ExactlyOneCall);
    for (const auto& tag : tags->tags) {
        EXPECT_EQ(tag.end, "\n</function>\n</tool_call>");
        EXPECT_EQ(std::get<SOC::QwenXMLParametersFormat>(tag.content).json_schema, weatherAndForecastArgumentsSchema);
    }
    if (testCase.expected.callPolicy == CallPolicy::ExactlyOneCall)
        EXPECT_EQ(tags->tags.front().begin, "<tool_call>\n<function=weather>\n");
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, Qwen3CoderToolGuidanceConfigTest,
    ::testing::ValuesIn(qwen3CoderGrammarCases),
    [](const ::testing::TestParamInfo<Qwen3CoderGrammarCase>& info) { return info.param.name; });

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
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    rapidjson::Document schemaDoc;
    schemaDoc.Parse(parameterlessFunctionSchema.c_str());
    ASSERT_FALSE(schemaDoc.HasParseError());
    OpenAIRequest request;
    request.toolChoice = ToolChoiceMode::Required;
    const auto* parsedSchema = testCase.parsedSchemaPointer == ParsedSchemaPointer::Present ? &schemaDoc : nullptr;
    request.toolNameSchemaMap.emplace("clock", ToolSchemaWrapper{parsedSchema, parameterlessFunctionSchema});
    GenerationConfigBuilder builder{{}, "qwen3coder", false, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, {}, "");
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
    const auto& structuralTag = std::get<SOC::StructuralTag>(*builder.getConfig().structured_output_config->structural_tags_config);
    const auto tags = std::get<std::shared_ptr<SOC::TriggeredTags>>(structuralTag);
    ASSERT_EQ(tags->tags.size(), 1);
    EXPECT_EQ(tags->tags.front().begin, "<tool_call>\n<function=clock>\n");
    EXPECT_EQ(std::get<SOC::Regex>(tags->tags.front().content).value, R"([ \t\r\n]*)");
    EXPECT_EQ(tags->tags.front().end, "\n</function>\n</tool_call>");
    EXPECT_TRUE(tags->at_least_one);
    EXPECT_FALSE(tags->stop_after_first);
    EXPECT_EQ(request.toolNameSchemaMap.at("clock").stringRepr, parameterlessFunctionSchema);
}

INSTANTIATE_TEST_SUITE_P(ParsedSchemaPointer, Qwen3CoderParameterlessSchemaConfigTest,
    ::testing::ValuesIn(parameterlessSchemaCases),
    [](const ::testing::TestParamInfo<ParameterlessSchemaCase>& info) { return info.param.name; });

TEST(Qwen3CoderToolGuidanceConfigTest, EmptyPropertiesWithExtraConstraintsKeepSchemaConversion) {
    using SOC = ov::genai::StructuredOutputConfig;
    const std::string schema = R"({"type":"object","properties":{},"additionalProperties":false,"minProperties":1})";
    OpenAIRequest request;
    request.toolChoice = ToolChoiceMode::Required;
    request.toolNameSchemaMap.emplace("clock", ToolSchemaWrapper{nullptr, schema});
    GenerationConfigBuilder builder{{}, "qwen3coder", false, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(request, {}, "");
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
    const auto& structuralTag = std::get<SOC::StructuralTag>(*builder.getConfig().structured_output_config->structural_tags_config);
    const auto tags = std::get<std::shared_ptr<SOC::TriggeredTags>>(structuralTag);
    ASSERT_EQ(tags->tags.size(), 1);
    EXPECT_EQ(std::get<SOC::QwenXMLParametersFormat>(tags->tags.front().content).json_schema, schema);
}