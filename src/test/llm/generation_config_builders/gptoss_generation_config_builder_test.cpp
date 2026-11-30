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
#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/llm/io_processing/model_generation_context.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"
#include "src/test/platform_utils.hpp"

using namespace ovms;
using namespace ovms::test;

namespace {

class GptOssToolGuidanceConfigTest : public ::testing::TestWithParam<ToolGuidanceCase> {};

const std::vector<ToolGuidanceCase> gptOssGrammarCases{
    {"NoChoiceIgnoresServerFlag",
        {ToolChoiceMode::None, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {GrammarRoot::Absent, CallPolicy::NotApplied, 0}},
    {"AutoWithServerGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {GrammarRoot::Absent, CallPolicy::NotApplied, 0}},
    {"AutoWithServerGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {GrammarRoot::AssistantTurnGrammar, CallPolicy::OptionalCalls, 2}},
    {"AutoWithNoTools",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable, {}, {}},
        {GrammarRoot::Absent, CallPolicy::NotApplied, 0}},
    {"RequiredIgnoresServerFlag",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {GrammarRoot::AssistantTurnGrammar, CallPolicy::AtLeastOneCall, 2}},
    {"RequiredWithServerGuidanceEnabled",
        {ToolChoiceMode::Required, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {GrammarRoot::AssistantTurnGrammar, CallPolicy::AtLeastOneCall, 2}},
    {"NamedIgnoresServerFlag",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}}, "echo"},
        {GrammarRoot::AssistantTurnGrammar, CallPolicy::ExactlyOneCall, 1}},
    {"NamedWithServerGuidanceEnabled",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}}, "echo"},
        {GrammarRoot::AssistantTurnGrammar, CallPolicy::ExactlyOneCall, 1}},
};

#ifdef _WIN32
const std::string gptOssTokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\gpt-oss-20b-int4-ov";
#else
// Hardcoded for usage in docker container
const std::string gptOssTokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/gpt-oss-20b-int4-ov";
#endif

constexpr std::string_view unsupportedTypeArgumentsSchema =
    R"({"type":"object","properties":{"value":{"type":"invalid_type"}},"required":["value"]})";

// Schema errors surface during grammar validation, which needs a real tokenizer.
class GptOssGrammarValidationTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        tokenizer = std::make_unique<ov::genai::Tokenizer>(gptOssTokenizerPath);
    }

    static void TearDownTestSuite() {
        tokenizer.reset();
    }

    void SetUp() override {
        ASSERT_NE(tokenizer, nullptr);
    }

    static std::unique_ptr<ov::genai::Tokenizer> tokenizer;
};

std::unique_ptr<ov::genai::Tokenizer> GptOssGrammarValidationTest::tokenizer;

}  // namespace

TEST_P(GptOssToolGuidanceConfigTest, BuildsExpectedGrammarForInput) {
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    const OpenAIRequest request = makeToolGuidanceRequest(testCase.input);
    const bool namedChoice = testCase.expected.callPolicy == CallPolicy::ExactlyOneCall;
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder configBuilder{{}, "gptoss", guidanceEnabled, DecodingMethod::STANDARD};
    configBuilder.configureStructuredGeneration(request, {}, "gptoss");
    const auto& config = configBuilder.getConfig();
    ASSERT_EQ(config.structured_output_config.has_value(), testCase.expected.root == GrammarRoot::AssistantTurnGrammar);
    if (testCase.expected.root == GrammarRoot::Absent)
        return;

    const auto& tag = std::get<SOC::StructuralTag>(*config.structured_output_config->structural_tags_config);
    const auto initialMessages = std::get<std::shared_ptr<SOC::Union>>(tag);
    ASSERT_FALSE(initialMessages->elements.empty());
    bool foundTool = false;
    bool foundReasoning = false;
    bool foundFinal = false;
    for (const auto& branch : initialMessages->elements) {
        const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(branch);
        if (const auto* finalAnswer = std::get_if<std::shared_ptr<SOC::TagsWithSeparator>>(&sequence->elements.front())) {
            foundFinal = true;
            EXPECT_EQ(testCase.expected.callPolicy, CallPolicy::OptionalCalls);
            EXPECT_EQ(sequence->elements.size(), 1);
            EXPECT_TRUE((*finalAnswer)->at_least_one);
            EXPECT_TRUE((*finalAnswer)->stop_after_first);
            ASSERT_FALSE((*finalAnswer)->tags.empty());
            for (const auto& message : (*finalAnswer)->tags) {
                EXPECT_EQ(message.end, "<|return|>");
                EXPECT_TRUE(std::holds_alternative<SOC::AnyText>(message.content));
            }
            continue;
        }
        const auto firstMessages = std::get<std::shared_ptr<SOC::Union>>(sequence->elements.front());
        ASSERT_FALSE(firstMessages->elements.empty());
        for (const auto& firstMessage : firstMessages->elements) {
            const auto first = std::get<std::shared_ptr<SOC::Tag>>(firstMessage);
            EXPECT_EQ(first->begin.find("<|start|>assistant"), 0);
            if (first->end == "<|call|>") {
                foundTool = true;
                EXPECT_NE(first->begin.find("to=functions."), std::string::npos);
                if (namedChoice) {
                    EXPECT_NE(first->begin.find("functions.echo"), std::string::npos);
                }
                const auto body = std::get<std::shared_ptr<SOC::Concat>>(first->content);
                const auto argumentsSchema = std::get<SOC::JSONSchema>(body->elements.back()).value;
                const std::string recipientPrefix = "to=functions.";
                const auto recipientPos = first->begin.find(recipientPrefix);
                ASSERT_NE(recipientPos, std::string::npos);
                const auto toolName = first->begin.substr(recipientPos + recipientPrefix.size());
                const auto expectedTool = std::find_if(testCase.input.tools.begin(), testCase.input.tools.end(),
                    [&toolName](const ToolDefinition& tool) { return tool.name == toolName; });
                ASSERT_NE(expectedTool, testCase.input.tools.end());
                EXPECT_EQ(argumentsSchema, expectedTool->parametersSchema);
                const auto afterCall = std::get<std::shared_ptr<SOC::TagsWithSeparator>>(sequence->elements.back());
                bool allowsAnotherCall = false;
                for (const auto& message : afterCall->tags) {
                    allowsAnotherCall = allowsAnotherCall || message.end == "<|call|>";
                }
                EXPECT_EQ(allowsAnotherCall, !namedChoice);
            } else if (first->end == "<|end|>") {
                foundReasoning = true;
                EXPECT_TRUE(std::holds_alternative<SOC::AnyText>(first->content));
                ASSERT_GE(sequence->elements.size(), 3);
                const auto& preamble = std::get<SOC::EBNF>(sequence->elements[1]).value;
                if (first->begin.find("<|channel|>commentary") != std::string::npos) {
                    EXPECT_NE(preamble.find("root ::= commentary*"), std::string::npos);
                    EXPECT_EQ(preamble.find("root ::= analysis* commentary*"), std::string::npos);
                } else {
                    EXPECT_NE(preamble.find("root ::= analysis* commentary*"), std::string::npos);
                }
                if (sequence->elements.size() == 4) {
                    const auto toolCalls = std::get<std::shared_ptr<SOC::Union>>(sequence->elements[2]);
                    ASSERT_FALSE(toolCalls->elements.empty());
                    for (const auto& call : toolCalls->elements) {
                        EXPECT_EQ(std::get<std::shared_ptr<SOC::Tag>>(call)->end, "<|call|>");
                    }
                    const auto afterCall = std::get<std::shared_ptr<SOC::TagsWithSeparator>>(sequence->elements[3]);
                    for (const auto& message : afterCall->tags) {
                        if (message.end == "<|end|>") {
                            EXPECT_EQ(message.begin.find("<|channel|>analysis"), std::string::npos);
                        }
                    }
                } else {
                    EXPECT_EQ(testCase.expected.callPolicy, CallPolicy::OptionalCalls);
                    foundFinal = true;
                    const auto finalAnswer = std::get<std::shared_ptr<SOC::TagsWithSeparator>>(sequence->elements[2]);
                    EXPECT_TRUE(finalAnswer->at_least_one);
                    EXPECT_TRUE(finalAnswer->stop_after_first);
                    EXPECT_TRUE(finalAnswer->separator.empty());
                    ASSERT_FALSE(finalAnswer->tags.empty());
                    for (const auto& finalMessage : finalAnswer->tags) {
                        EXPECT_EQ(finalMessage.end, "<|return|>");
                    }
                }
            } else {
                foundFinal = true;
                EXPECT_EQ(first->end, "<|return|>");
                EXPECT_EQ(testCase.expected.callPolicy, CallPolicy::OptionalCalls);
            }
        }
    }
    EXPECT_TRUE(foundTool);
    EXPECT_TRUE(foundReasoning);
    EXPECT_EQ(foundFinal, testCase.expected.callPolicy == CallPolicy::OptionalCalls);
}

TEST(GptOssGrammarFailureTest, ExplicitChoiceDoesNotFallBackWhenGrammarSetupFails) {
    const ToolGuidanceInput input{ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{"echo", echoArgumentsSchema}}, {}};
    const OpenAIRequest request = makeToolGuidanceRequest(input);
    const std::string unsupportedPrompt = "<|start|>assistant<|channel|>unsupported";
    const ModelGenerationContext generationContext{unsupportedPrompt, {}};
    GenerationConfigBuilder configBuilder{{}, "gptoss", false, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_THROW(configBuilder.build(request, generationContext, "gptoss", tokenizer), std::invalid_argument);
}

TEST(GptOssGrammarFailureTest, AutomaticChoiceFallsBackWhenGrammarSetupFails) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"echo", echoArgumentsSchema}}, {}};
    const OpenAIRequest request = makeToolGuidanceRequest(input);
    const std::string unsupportedPrompt = "<|start|>assistant<|channel|>unsupported";
    const ModelGenerationContext generationContext{unsupportedPrompt, {}};
    GenerationConfigBuilder configBuilder{{}, "gptoss", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_NO_THROW(configBuilder.build(request, generationContext, "gptoss", tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST_F(GptOssGrammarValidationTest, AutomaticChoiceFallsBackWhenToolSchemaIsUnsupported) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"echo", unsupportedTypeArgumentsSchema}}, {}};
    const OpenAIRequest request = makeToolGuidanceRequest(input);
    GenerationConfigBuilder configBuilder{{}, "gptoss", true, DecodingMethod::STANDARD};

    EXPECT_NO_THROW(configBuilder.build(request, {}, "gptoss", *tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST_F(GptOssGrammarValidationTest, ExplicitChoicesRejectUnsupportedToolSchema) {
    const std::vector<ToolGuidanceInput> inputs{
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", unsupportedTypeArgumentsSchema}}, {}},
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", unsupportedTypeArgumentsSchema}}, "echo"},
    };
    for (const auto& input : inputs) {
        const OpenAIRequest request = makeToolGuidanceRequest(input);
        GenerationConfigBuilder configBuilder{{}, "gptoss", false, DecodingMethod::STANDARD};

        EXPECT_THROW(configBuilder.build(request, {}, "gptoss", *tokenizer), std::invalid_argument);
    }
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, GptOssToolGuidanceConfigTest,
    ::testing::ValuesIn(gptOssGrammarCases),
    [](const ::testing::TestParamInfo<ToolGuidanceCase>& info) { return info.param.name; });
