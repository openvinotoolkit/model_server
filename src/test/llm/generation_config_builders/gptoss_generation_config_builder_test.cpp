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

// One step of an assistant turn; fragment() below defines the grammar each step stands for.
enum class Step {
    ToolCall,                    // Exactly one call to any selectable tool.
    AnalysisMessage,             // One analysis message.
    CommentaryMessage,           // One commentary message.
    MoreAnalysisThenCommentary,  // Any number of analysis messages, then any number of commentary messages.
    MoreCommentary,              // Any number of commentary messages.
    FinalAnswer,                 // Exactly one final message; ends the turn.
    FollowUpsWithToolCalls,      // After a call: any commentary, further tool-call, or final messages.
    FollowUpsWithoutToolCalls,   // After a call: any commentary or final messages, but no further calls.
};

using Path = std::vector<Step>;

struct GptOssGrammarCase {
    const char* name;
    ToolGuidanceInput input;
    std::vector<Path> expectedPaths;  // Alternative ways the assistant turn may unfold; empty when no grammar is expected.
};

class GptOssToolGuidanceConfigTest : public ::testing::TestWithParam<GptOssGrammarCase> {};

const std::vector<GptOssGrammarCase> gptOssGrammarCases{
    {"NoChoiceIgnoresServerFlag",
        {ToolChoiceMode::None, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {}},
    {"AutoWithServerGuidanceDisabled",
        {ToolChoiceMode::Auto, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {}},
    {"AutoWithServerGuidanceEnabled",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {{Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::FinalAnswer},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::FinalAnswer},
            {Step::FinalAnswer}}},
    {"AutoWithNoTools",
        {ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable, {}, {}},
        {}},
    {"RequiredIgnoresServerFlag",
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {{Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls}}},
    {"RequiredWithServerGuidanceEnabled",
        {ToolChoiceMode::Required, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}, {"other", otherArgumentsSchema}}, {}},
        {{Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::ToolCall, Step::FollowUpsWithToolCalls}}},
    {"NamedIgnoresServerFlag",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}}, "echo"},
        {{Step::ToolCall, Step::FollowUpsWithoutToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::ToolCall, Step::FollowUpsWithoutToolCalls},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::ToolCall, Step::FollowUpsWithoutToolCalls}}},
    {"NamedWithServerGuidanceEnabled",
        {ToolChoiceMode::NamedFunction, ServerGuidance::Enabled, PromptState::NotApplicable,
            {{"echo", echoArgumentsSchema}}, "echo"},
        {{Step::ToolCall, Step::FollowUpsWithoutToolCalls},
            {Step::AnalysisMessage, Step::MoreAnalysisThenCommentary, Step::ToolCall, Step::FollowUpsWithoutToolCalls},
            {Step::CommentaryMessage, Step::MoreCommentary, Step::ToolCall, Step::FollowUpsWithoutToolCalls}}},
};

std::string jsonString(std::string_view text) {
    std::string json = "\"";
    for (const char character : text) {
        if (character == '"' || character == '\\') {
            json += '\\';
            json += character;
        } else if (character == '\n') {
            json += "\\n";
        } else {
            json += character;
        }
    }
    return json + "\"";
}

std::string listOf(const std::vector<std::string>& items) {
    std::string list = "[";
    for (const auto& item : items) {
        if (list.size() > 1) {
            list += ",";
        }
        list += item;
    }
    return list + "]";
}

std::string tag(std::string_view begin, const std::string& content, std::string_view end) {
    return R"({"type":"tag","begin":)" + jsonString(begin) + R"(,"content":)" + content + R"(,"end":)" + jsonString(end) + "}";
}

std::string regex(std::string_view pattern) {
    return R"({"type":"regex","pattern":)" + jsonString(pattern) + "}";
}

std::string ebnf(std::string_view rules) {
    return R"({"type":"grammar","grammar":)" + jsonString(rules) + "}";
}

std::string oneOf(const std::vector<std::string>& alternatives) {
    return R"({"type":"or","elements":)" + listOf(alternatives) + "}";
}

std::string inOrder(const std::vector<std::string>& elements) {
    return R"({"type":"sequence","elements":)" + listOf(elements) + "}";
}

std::string messages(const std::vector<std::string>& allowed, bool atLeastOne, bool stopAfterFirst) {
    return R"({"type":"tags_with_separator","separator":"","tags":)" + listOf(allowed) +
           R"(,"at_least_one":)" + (atLeastOne ? "true" : "false") +
           R"(,"stop_after_first":)" + (stopAfterFirst ? "true" : "false") + "}";
}

const std::string anyText = R"({"type":"any_text"})";
const std::string analysisMessage = tag("<|start|>assistant<|channel|>analysis<|message|>", anyText, "<|end|>");
const std::string commentaryMessage = tag("<|start|>assistant<|channel|>commentary<|message|>", anyText, "<|end|>");
const std::vector<std::string> finalMessages{
    tag("<|start|>assistant<|channel|>final<|message|>", anyText, "<|return|>"),
    tag("<|start|>assistant<|message|>", anyText, "<|return|>")};

const std::string analysisThenCommentaryRules = R"(root ::= analysis* commentary*
analysis ::= "<|start|>assistant<|channel|>analysis<|message|>" body "<|end|>"
commentary ::= "<|start|>assistant<|channel|>commentary<|message|>" body "<|end|>"
body ::= "" | [^<] body | "<" after-open
after-open ::= "" | "<" after-open | "|" after-pipe | [^<|] body
after-pipe ::= "" | "<" after-open | "e" after-e | [^<e] body
after-e ::= "" | "<" after-open | "n" after-n | [^<n] body
after-n ::= "" | "<" after-open | "d" after-d | [^<d] body
after-d ::= "" | "<" after-open | "|" after-end-pipe | [^<|] body
after-end-pipe ::= "" | "<" after-open | [^<>] body
)";

const std::string commentaryOnlyRules = R"(root ::= commentary*
commentary ::= "<|start|>assistant<|channel|>commentary<|message|>" body "<|end|>"
body ::= "" | [^<] body | "<" after-open
after-open ::= "" | "<" after-open | "|" after-pipe | [^<|] body
after-pipe ::= "" | "<" after-open | "e" after-e | [^<e] body
after-e ::= "" | "<" after-open | "n" after-n | [^<n] body
after-n ::= "" | "<" after-open | "d" after-d | [^<d] body
after-d ::= "" | "<" after-open | "|" after-end-pipe | [^<|] body
after-end-pipe ::= "" | "<" after-open | [^<>] body
)";

// Each tool can be called with its recipient right after the role, or after a commentary or analysis channel.
std::vector<std::string> toolCallMessages(const ToolGuidanceInput& input) {
    std::vector<std::string> calls;
    for (const auto& tool : input.tools) {
        const std::string name(tool.name);
        const std::string arguments = R"({"type":"json_schema","json_schema":)" + std::string(tool.parametersSchema) + "}";
        calls.push_back(tag("<|start|>assistant to=functions." + name,
            inOrder({regex(R"(([ \t]+<\|channel\|>(commentary|analysis)([ \t]+json)?[ \t]*|[ \t]*)(<\|constrain\|>json)?<\|message\|>)"), arguments}),
            "<|call|>"));
        for (const std::string channel : {"commentary", "analysis"}) {
            calls.push_back(tag("<|start|>assistant<|channel|>" + channel + " to=functions." + name,
                inOrder({regex(R"([ \t]*(<\|constrain\|>json)?<\|message\|>)"), arguments}),
                "<|call|>"));
        }
    }
    return calls;
}

std::string fragment(Step step, const ToolGuidanceInput& input) {
    const std::vector<std::string> toolCalls = toolCallMessages(input);
    switch (step) {
    case Step::ToolCall:
        return oneOf(toolCalls);
    case Step::AnalysisMessage:
        return oneOf({analysisMessage});
    case Step::CommentaryMessage:
        return oneOf({commentaryMessage});
    case Step::MoreAnalysisThenCommentary:
        return ebnf(analysisThenCommentaryRules);
    case Step::MoreCommentary:
        return ebnf(commentaryOnlyRules);
    case Step::FinalAnswer:
        return messages(finalMessages, true, true);
    case Step::FollowUpsWithToolCalls: {
        std::vector<std::string> allowed{commentaryMessage};
        allowed.insert(allowed.end(), toolCalls.begin(), toolCalls.end());
        allowed.insert(allowed.end(), finalMessages.begin(), finalMessages.end());
        return messages(allowed, false, false);
    }
    case Step::FollowUpsWithoutToolCalls: {
        std::vector<std::string> allowed{commentaryMessage};
        allowed.insert(allowed.end(), finalMessages.begin(), finalMessages.end());
        return messages(allowed, false, false);
    }
    }
    return {};
}

std::string expectedGrammarJson(const std::vector<Path>& paths, const ToolGuidanceInput& input) {
    if (paths.empty()) {
        return {};
    }
    std::vector<std::string> alternatives;
    for (const auto& path : paths) {
        std::vector<std::string> steps;
        for (const Step step : path) {
            steps.push_back(fragment(step, input));
        }
        alternatives.push_back(inOrder(steps));
    }
    return oneOf(alternatives);
}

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
    const auto& testCase = GetParam();
    SCOPED_TRACE(testCase.name);
    const ConversationRequest request = makeToolGuidanceConversation(testCase.input);
    const bool guidanceEnabled = testCase.input.serverGuidance == ServerGuidance::Enabled;
    GenerationConfigBuilder configBuilder{{}, "gptoss", guidanceEnabled, DecodingMethod::STANDARD};
    configBuilder.configureStructuredGeneration(request.options.guidance, getChatTemplateEnableThinking(request.chatHistory), PreparedToolInputs::fromChatHistory(request.chatHistory, request.options.toolCalling), {}, "gptoss");
    expectGrammarJson(configBuilder.getConfig(), expectedGrammarJson(testCase.expectedPaths, testCase.input));
}

TEST(GptOssGrammarFailureTest, ExplicitChoiceDoesNotFallBackWhenGrammarSetupFails) {
    const ToolGuidanceInput input{ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
        {{"echo", echoArgumentsSchema}}, {}};
    const ConversationRequest request = makeToolGuidanceConversation(input);
    const std::string unsupportedPrompt = "<|start|>assistant<|channel|>unsupported";
    const ModelGenerationContext generationContext{unsupportedPrompt, {}};
    GenerationConfigBuilder configBuilder{{}, "gptoss", false, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_THROW(configBuilder.build(request, generationContext, "gptoss", tokenizer), std::invalid_argument);
}

TEST(GptOssGrammarFailureTest, AutomaticChoiceFallsBackWhenGrammarSetupFails) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"echo", echoArgumentsSchema}}, {}};
    const ConversationRequest request = makeToolGuidanceConversation(input);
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
    const ConversationRequest request = makeToolGuidanceConversation(input);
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
        const ConversationRequest request = makeToolGuidanceConversation(input);
        GenerationConfigBuilder configBuilder{{}, "gptoss", false, DecodingMethod::STANDARD};

        EXPECT_THROW(configBuilder.build(request, {}, "gptoss", *tokenizer), std::invalid_argument);
    }
}

INSTANTIATE_TEST_SUITE_P(ExplicitScenarios, GptOssToolGuidanceConfigTest,
    ::testing::ValuesIn(gptOssGrammarCases),
    [](const ::testing::TestParamInfo<GptOssGrammarCase>& info) { return info.param.name; });
