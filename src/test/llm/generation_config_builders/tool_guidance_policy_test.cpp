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
#include <set>
#include <string>

#include <gtest/gtest.h>

#include "src/llm/apis/openai_request.hpp"
#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"

using namespace ovms;
using namespace ovms::test;

TEST(ToolGuidancePolicyTest, ThinkingSettingComesFromChatHistory) {
    ov::genai::ChatHistory history;
    EXPECT_FALSE(getChatTemplateEnableThinking(history).has_value());
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"enable_thinking":false})"));
    EXPECT_EQ(getChatTemplateEnableThinking(history), std::optional<bool>(false));
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"enable_thinking":true})"));
    EXPECT_EQ(getChatTemplateEnableThinking(history), std::optional<bool>(true));
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"enable_thinking":"true"})"));
    EXPECT_FALSE(getChatTemplateEnableThinking(history).has_value());
}

TEST(ToolGuidancePolicyTest, SharedOptionsMapToBothTaskContracts) {
    OpenAIRequest request;
    request.temperature = 0.5f;
    request.topP = 0.8f;
    request.bestOf = 3;
    request.maxTokens = 17;
    request.stop = std::set<std::string>{"end"};
    request.maxModelLength = 128;

    const auto completion = request.toCompletionOptions();
    const auto conversation = request.toConversationOptions();
    for (const TokenGenerationOptions* options : {&completion.generation, &conversation.generation}) {
        ASSERT_TRUE(options->sampling.temperature.has_value());
        EXPECT_FLOAT_EQ(*options->sampling.temperature, 0.5f);
        ASSERT_TRUE(options->sampling.topP.has_value());
        EXPECT_FLOAT_EQ(*options->sampling.topP, 0.8f);
        EXPECT_EQ(options->decoding.bestOf, 3);
        EXPECT_EQ(options->stopping.maxTokens, 17);
        ASSERT_TRUE(options->stopping.stop.has_value());
        EXPECT_EQ(options->stopping.stop->count("end"), 1u);
        EXPECT_EQ(options->maxModelLength, 128u);

        BaseGenerationConfigBuilder builder{{}, false, DecodingMethod::STANDARD};
        builder.applyGenerationOptions(*options);
        EXPECT_FLOAT_EQ(builder.getConfig().temperature, 0.5f);
        EXPECT_FLOAT_EQ(builder.getConfig().top_p, 0.8f);
        EXPECT_EQ(builder.getConfig().num_beams, 3u);
        EXPECT_EQ(builder.getConfig().max_new_tokens, 17u);
        EXPECT_EQ(builder.getConfig().max_length, 128u);
        EXPECT_EQ(builder.getConfig().stop_strings.count("end"), 1u);
    }
}

TEST(ToolGuidancePolicyTest, ConversationOptionsPreserveSamplingAndToolGuidance) {
    OpenAIRequest request;
    request.maxTokens = 17;
    request.temperature = 0.5f;
    request.logprobschat = 2;
    request.skipSpecialTokens = false;
    request.enableThinking = false;
    request.toolChoice = ToolChoiceMode::Required;
    request.toolNameSchemaMap.emplace("weather", ToolSchemaWrapper{nullptr, R"({"type":"object"})"});

    const ConversationRequest::Options options = request.toConversationOptions();
    ov::genai::ChatHistory history;
    history.set_tools(ov::genai::JsonContainer::from_json_string(
        R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}])"));
    history.set_extra_context(ov::genai::JsonContainer::from_json_string(R"({"enable_thinking":false})"));
    const PreparedToolInputs toolInputs = PreparedToolInputs::fromChatHistory(history, options.toolCalling);
    request.toolNameSchemaMap.clear();
    ASSERT_EQ(toolInputs.schemas.size(), 1u);
    EXPECT_EQ(toolInputs.schemas.at("weather"), R"({"type":"object"})");
    EXPECT_TRUE(options.generation.returnLogprobs);
    EXPECT_FALSE(options.generation.skipSpecialTokens);
    EXPECT_EQ(options.toolCalling.choice, ToolChoiceMode::Required);
    const auto enableThinking = getChatTemplateEnableThinking(history);
    ASSERT_TRUE(enableThinking.has_value());
    EXPECT_FALSE(*enableThinking);

    GenerationConfigBuilder builder{{}, "mistral", false, DecodingMethod::STANDARD};
    builder.applyGenerationOptions(options.generation);
    builder.configureStructuredGeneration(options.guidance, enableThinking, toolInputs, {}, "");
    EXPECT_EQ(builder.getConfig().max_new_tokens, 17u);
    EXPECT_FLOAT_EQ(builder.getConfig().temperature, 0.5f);
    EXPECT_EQ(builder.getConfig().logprobs, 1);
    EXPECT_TRUE(builder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, HistoryToolSchemasAreIndependentOfLaterTemplateChanges) {
    ov::genai::ChatHistory history;
    history.set_tools(ov::genai::JsonContainer::from_json_string(
        R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])"));
    ConversationRequest::Options::ToolCallingOptions toolCalling;
    toolCalling.choice = ToolChoiceMode::Auto;
    const PreparedToolInputs toolInputs = PreparedToolInputs::fromChatHistory(history, toolCalling);
    auto definitions = history.get_tools();
    definitions[0]["function"]["parameters"].erase("properties");
    history.set_tools(definitions);

    ASSERT_EQ(toolInputs.schemas.size(), 1u);
    EXPECT_NE(toolInputs.schemas.at("weather").find("city"), std::string::npos);
    const ConversationRequest::Options options;
    GenerationConfigBuilder builder{{}, "hermes3", false, DecodingMethod::STANDARD};
    builder.configureStructuredGeneration(options.guidance, std::nullopt, toolInputs, {}, "");
    EXPECT_FALSE(builder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, HistoryToolSchemasRejectMalformedDefinitions) {
    ov::genai::ChatHistory history;
    history.set_tools(ov::genai::JsonContainer::from_json_string(R"([{"type":"function","function":{"name":"weather"}}])"));
    const ConversationRequest::Options::ToolCallingOptions toolCalling;
    EXPECT_THROW(PreparedToolInputs::fromChatHistory(history, toolCalling), std::invalid_argument);
}

TEST(ToolGuidancePolicyTest, NamedChoiceFiltersHistoryToolSchemas) {
    ov::genai::ChatHistory history;
    history.set_tools(ov::genai::JsonContainer::from_json_string(
        R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}},{"type":"function","function":{"name":"forecast","parameters":{"type":"object"}}}])"));
    ConversationRequest::Options::ToolCallingOptions toolCalling;
    toolCalling.choice = ToolChoiceMode::NamedFunction;
    toolCalling.functionName = "weather";
    const PreparedToolInputs toolInputs = PreparedToolInputs::fromChatHistory(history, toolCalling);
    EXPECT_EQ(toolInputs.choice, ToolChoiceMode::NamedFunction);
    ASSERT_EQ(toolInputs.schemas.size(), 1u);
    EXPECT_EQ(toolInputs.schemas.count("weather"), 1u);
    toolCalling.functionName = "unknown";
    EXPECT_THROW(PreparedToolInputs::fromChatHistory(history, toolCalling), std::invalid_argument);
    toolCalling.choice = ToolChoiceMode::None;
    EXPECT_TRUE(PreparedToolInputs::fromChatHistory(history, toolCalling).schemas.empty());
}

TEST(ToolGuidancePolicyTest, CompletionOptionsPreserveEcho) {
    OpenAIRequest request;
    request.echo = true;
    request.maxTokens = 17;
    const CompletionRequest::Options options = request.toCompletionOptions();
    EXPECT_TRUE(options.echo);
    EXPECT_EQ(options.generation.stopping.maxTokens, 17);
    BaseGenerationConfigBuilder builder{{}, false, DecodingMethod::STANDARD};
    builder.applyGenerationOptions(options.generation, options.echo);
    EXPECT_TRUE(builder.getConfig().echo);
}

TEST(ToolGuidancePolicyTest, BuilderAcceptsCompletionRequest) {
    CompletionRequest request;
    request.prompt = "hello";
    request.options.echo = true;
    request.options.generation.stopping.maxTokens = 17;
    request.options.generation.sampling.temperature = 0.5f;
    ov::genai::Tokenizer tokenizer;
    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD, 32u, 128u};
    builder.build(request, {}, "", tokenizer);
    EXPECT_TRUE(builder.getConfig().echo);
    EXPECT_EQ(builder.getConfig().max_new_tokens, 17u);
    EXPECT_FLOAT_EQ(builder.getConfig().temperature, 0.5f);
    EXPECT_EQ(builder.getRequestedMaxTokens(), 17);
}

TEST(ToolGuidancePolicyTest, BuilderAcceptsConversationRequest) {
    ConversationRequest request;
    request.options.generation.stopping.maxTokens = 12;
    request.options.generation.sampling.temperature = 0.25f;
    ov::genai::Tokenizer tokenizer;
    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD};
    builder.build(request, {}, "", tokenizer);
    EXPECT_EQ(builder.getConfig().max_new_tokens, 12u);
    EXPECT_FLOAT_EQ(builder.getConfig().temperature, 0.25f);
    EXPECT_EQ(builder.getRequestedMaxTokens(), 12);
}

TEST(ToolGuidancePolicyTest, BuilderPreservesHighUint32MaxTokensWithoutWrapping) {
    ov::genai::Tokenizer tokenizer;
    for (const uint32_t expected : {2147483648u, 4294967294u, 4294967295u}) {
        SCOPED_TRACE(expected);
        CompletionRequest completion;
        completion.prompt = "hello";
        completion.options.generation.stopping.maxTokens = expected;
        GenerationConfigBuilder completionBuilder{{}, "", false, DecodingMethod::STANDARD};
        completionBuilder.build(completion, {}, "", tokenizer);
        ASSERT_TRUE(completionBuilder.getRequestedMaxTokens().has_value());
        EXPECT_EQ(static_cast<uint64_t>(completionBuilder.getRequestedMaxTokens().value()), static_cast<uint64_t>(expected));
        EXPECT_EQ(completionBuilder.getConfig().max_new_tokens, static_cast<size_t>(expected));

        ConversationRequest conversation;
        conversation.options.generation.stopping.maxTokens = expected;
        GenerationConfigBuilder conversationBuilder{{}, "", false, DecodingMethod::STANDARD};
        conversationBuilder.build(conversation, {}, "", tokenizer);
        ASSERT_TRUE(conversationBuilder.getRequestedMaxTokens().has_value());
        EXPECT_EQ(static_cast<uint64_t>(conversationBuilder.getRequestedMaxTokens().value()), static_cast<uint64_t>(expected));
        EXPECT_EQ(conversationBuilder.getConfig().max_new_tokens, static_cast<size_t>(expected));
    }
}

TEST(ToolGuidancePolicyTest, ConversationBuilderReadsToolCallingPolicy) {
    ConversationRequest request;
    request.chatHistory.set_tools(ov::genai::JsonContainer::from_json_string(
        R"([{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}])"));
    request.options.toolCalling.choice = ToolChoiceMode::Required;
    ov::genai::Tokenizer tokenizer;
    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD};
    EXPECT_THROW(builder.build(request, {}, "", tokenizer), ToolGuidanceRequestError);
}

TEST(ToolGuidancePolicyTest, BuilderAcceptsSpeechRequestAndModelLimits) {
    SpeechToTextRequest request;
    request.options.temperature = 0.75f;
    ov::genai::Tokenizer tokenizer;
    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD, 32u, 128u};
    builder.build(request, {}, "", tokenizer);
    EXPECT_EQ(builder.getConfig().max_new_tokens, 32u);
    EXPECT_EQ(builder.getConfig().max_length, 128u);
    EXPECT_FLOAT_EQ(builder.getConfig().temperature, 0.75f);
    EXPECT_EQ(builder.getRequestedMaxTokens(), 32);
}

TEST(ToolGuidancePolicyTest, SpeechBuilderPreservesUnsetTokenLimit) {
    SpeechToTextRequest request;
    ov::genai::Tokenizer tokenizer;
    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD};
    builder.build(request, {}, "", tokenizer);
    EXPECT_FALSE(builder.getRequestedMaxTokens().has_value());
}

TEST(ToolGuidancePolicyTest, ConversationOptionsPreserveResponseFormat) {
    OpenAIRequest request;
    request.responseFormat = R"({"type":"structural_tag","format":{"type":"const_string","value":"answer"}})";
    const ConversationRequest::Options options = request.toConversationOptions();
    ASSERT_TRUE(options.guidance.responseFormat.has_value());
    EXPECT_EQ(*options.guidance.responseFormat, *request.responseFormat);

    GenerationConfigBuilder builder{{}, "", false, DecodingMethod::STANDARD};
    const PreparedToolInputs toolInputs;
    builder.configureStructuredGeneration(options.guidance, std::nullopt, toolInputs, {}, "");
    EXPECT_TRUE(builder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, ExplicitChoicesRequireGuidanceBuilder) {
    const std::vector<ToolGuidanceInput> inputs{
        {ToolChoiceMode::Required, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"weather", weatherAndForecastArgumentsSchema}}, {}},
        {ToolChoiceMode::NamedFunction, ServerGuidance::Disabled, PromptState::NotApplicable,
            {{"weather", weatherAndForecastArgumentsSchema}}, "weather"},
    };
    for (const auto& input : inputs) {
        const ConversationRequest request = makeToolGuidanceConversation(input);
        GenerationConfigBuilder configBuilder{{}, "gemma4", false, DecodingMethod::STANDARD};
        ov::genai::Tokenizer tokenizer;

        EXPECT_THROW(configBuilder.build(request, {}, "", tokenizer), ToolGuidanceRequestError);
    }
}

TEST(ToolGuidancePolicyTest, AutomaticChoiceWithoutGuidanceBuilderContinuesUnconstrained) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    const ConversationRequest request = makeToolGuidanceConversation(input);
    GenerationConfigBuilder configBuilder{{}, "gemma4", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_NO_THROW(configBuilder.build(request, {}, "", tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, NoneDisablesGuidanceDespiteServerFlag) {
    const ToolGuidanceInput input{ToolChoiceMode::None, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    const ConversationRequest request = makeToolGuidanceConversation(input);
    GenerationConfigBuilder configBuilder{{}, "mistral", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_NO_THROW(configBuilder.build(request, {}, "", tokenizer));
    EXPECT_FALSE(configBuilder.getConfig().structured_output_config.has_value());
}

TEST(ToolGuidancePolicyTest, RejectsActiveGuidanceWithResponseFormat) {
    const ToolGuidanceInput input{ToolChoiceMode::Auto, ServerGuidance::Enabled, PromptState::NotApplicable,
        {{"weather", weatherAndForecastArgumentsSchema}}, {}};
    ConversationRequest request = makeToolGuidanceConversation(input);
    request.options.guidance.responseFormat = "{}";
    GenerationConfigBuilder configBuilder{{}, "mistral", true, DecodingMethod::STANDARD};
    ov::genai::Tokenizer tokenizer;

    EXPECT_THROW(configBuilder.build(request, {}, "", tokenizer), ToolGuidanceRequestError);
}
