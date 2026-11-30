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

class MistralToolGuidanceConfigTest : public ::testing::TestWithParam<ToolGuidanceCase> {};

const std::vector<ToolGuidanceCase> mistralGrammarCases{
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

TEST_P(MistralToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    using SOC = ov::genai::StructuredOutputConfig;
    const OpenAIRequest request = makeToolGuidanceRequest(testCase.input);

    const std::string prompt = testCase.input.promptState == PromptState::OpenReasoning ? "<think>\n" : "";
    const auto context = testCase.input.promptState == PromptState::OpenReasoning
                             ? determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen3"), prompt)
                             : ModelGenerationContext{};
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder builder{{}, "mistral", guidanceEnabled, DecodingMethod::STANDARD};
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
    ASSERT_EQ(tags->triggers, std::vector<std::string>{"[TOOL_CALLS]"});
    ASSERT_EQ(tags->tags.size(), 1);
    EXPECT_EQ(tags->tags.front().begin, "[TOOL_CALLS][");
    EXPECT_EQ(tags->tags.front().end, "]");
    const auto calls = std::get<std::shared_ptr<SOC::TagsWithSeparator>>(tags->tags.front().content);
    EXPECT_EQ(calls->separator, ", ");
    EXPECT_TRUE(calls->at_least_one);
    EXPECT_EQ(calls->stop_after_first, testCase.expected.callPolicy == CallPolicy::ExactlyOneCall);
    ASSERT_EQ(calls->tags.size(), testCase.expected.selectableTools);
    EXPECT_EQ(tags->at_least_one, testCase.expected.callPolicy == CallPolicy::AtLeastOneCall ||
                                      testCase.expected.callPolicy == CallPolicy::ExactlyOneCall);
    EXPECT_EQ(tags->stop_after_first, testCase.expected.callPolicy == CallPolicy::ExactlyOneCall);
    for (const auto& call : calls->tags) {
        EXPECT_EQ(call.begin, "{");
        EXPECT_EQ(call.end, "}");
        const auto content = std::get<std::shared_ptr<SOC::Concat>>(call.content);
        ASSERT_EQ(content->elements.size(), 4);
        EXPECT_EQ(std::get<SOC::Regex>(content->elements[0]).value, R"([ \t\r\n]*"name"[ \t\r\n]*:[ \t\r\n]*)");
        EXPECT_EQ(std::get<SOC::Regex>(content->elements[2]).value, R"([ \t\r\n]*,[ \t\r\n]*"arguments"[ \t\r\n]*:[ \t\r\n]*)");
        EXPECT_EQ(std::get<SOC::JSONSchema>(content->elements[3]).value, weatherAndForecastArgumentsSchema);
    }
    if (testCase.expected.callPolicy == CallPolicy::ExactlyOneCall) {
        const auto content = std::get<std::shared_ptr<SOC::Concat>>(calls->tags.front().content);
        EXPECT_EQ(std::get<SOC::ConstString>(content->elements[1]).value, "\"weather\"");
    }
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, MistralToolGuidanceConfigTest,
    ::testing::ValuesIn(mistralGrammarCases),
    [](const ::testing::TestParamInfo<ToolGuidanceCase>& info) { return info.param.name; });
