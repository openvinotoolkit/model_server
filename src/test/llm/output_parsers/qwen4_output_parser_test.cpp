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
#include <openvino/genai/tokenizer.hpp>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/llm/io_processing/generation_config_builder.hpp"
#include "src/llm/io_processing/output_parser.hpp"
#include "src/llm/io_processing/qwen4/qwen4_reasoning_parser.hpp"
#include "src/llm/io_processing/qwen4/qwen4_tool_parser.hpp"
#include "output_parser_test_utils.hpp"
#include "src/test/llm/generation_config_builders/tool_guidance_test_cases.hpp"
#include "src/test/platform_utils.hpp"

using namespace ovms;

#ifdef _WIN32
static const std::string qwen4TestTokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\Qwen3-8B-int4-ov";
#else
static const std::string qwen4TestTokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/Qwen3-8B-int4-ov";
#endif

static std::unique_ptr<ov::genai::Tokenizer> qwen4TestTokenizer;
static std::vector<std::unique_ptr<rapidjson::Document>> qwen4SchemaDocsStorage;

static ToolsSchemas_t makeQwen4ToolSchemas() {
    static const std::map<std::string, std::string> input = {
        {"get_current_weather", R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"type":"string"}},"required":["location"]})"},
        {"string_tool", R"({"type":"object","properties":{"arg1":{"type":"string"}},"required":["arg1"]})"},
    };
    ToolsSchemas_t result;
    qwen4SchemaDocsStorage.clear();
    for (const auto& [name, schemaStr] : input) {
        auto doc = std::make_unique<rapidjson::Document>();
        doc->Parse(schemaStr.c_str());
        result[name] = {doc.get(), schemaStr};
        qwen4SchemaDocsStorage.push_back(std::move(doc));
    }
    return result;
}

class Qwen4OutputParserTest : public ::testing::Test {
protected:
    ToolsSchemas_t schemas;

    static void SetUpTestSuite() {
        try {
            qwen4TestTokenizer = std::make_unique<ov::genai::Tokenizer>(qwen4TestTokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize tokenizer: " << e.what();
        }
    }

    static void TearDownTestSuite() {
        qwen4TestTokenizer.reset();
    }

    void SetUp() override {
        schemas = makeQwen4ToolSchemas();
    }

    std::vector<int64_t> encode(const std::string& text) {
        auto tensor = qwen4TestTokenizer->encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    }
};

TEST_F(Qwen4OutputParserTest, DefaultConfigEnablesSpecialTokensAndDisablesBareFunctionFallback) {
    Qwen4ToolParser toolParser(*qwen4TestTokenizer, schemas, std::nullopt, ModelGenerationContext{});
    EXPECT_EQ(toolParser.getParsingConfig().startTags, std::vector<std::string>{"<tool_call>"});
    EXPECT_EQ(toolParser.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<tool_call>"});
    EXPECT_TRUE(toolParser.getParsingConfig().needsSpecialTokens);
    EXPECT_FALSE(toolParser.getParsingConfig().defaultDecodingWithSpecialTokens);

    Qwen4ReasoningParser reasoningParser(*qwen4TestTokenizer, std::nullopt, ModelGenerationContext{});
    EXPECT_EQ(reasoningParser.getParsingConfig().startTags, std::vector<std::string>{"<think>"});
    EXPECT_EQ(reasoningParser.getParsingConfig().endTags, std::vector<std::string>{"</think>"});
    EXPECT_EQ(reasoningParser.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<think>"});
    EXPECT_TRUE(reasoningParser.getParsingConfig().needsSpecialTokens);
}

TEST_F(Qwen4OutputParserTest, BareFunctionTagInContentStaysContent) {
    OutputParser parser(*qwen4TestTokenizer, "qwen4", "qwen4", schemas, ModelGenerationContext{});
    const std::string input = "Example syntax: <function=string_tool><parameter=arg1>value1</parameter></function>";
    const auto parsed = ovms::test::parseWithStreamer(*qwen4TestTokenizer, parser, encode(input), true, true);
    EXPECT_TRUE(parsed.toolCalls.empty());
    EXPECT_EQ(parsed.content, input);
}

TEST_F(Qwen4OutputParserTest, ParallelToolCallsParsed) {
    const std::string prompt = "<|im_start|>assistant\n<think></think>";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen4"), prompt);
    ASSERT_TRUE(context.reasoning.completedInPrompt);

    OutputParser parser(*qwen4TestTokenizer, "qwen4", "qwen4", schemas, context);
    const std::string output =
        "Checking both cities.\n"
        "<tool_call>\n<function=get_current_weather>\n<parameter=location>\nGuangzhou, China\n</parameter>\n<parameter=unit>\nmetric\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_current_weather>\n<parameter=location>\nBeijing, China\n</parameter>\n<parameter=unit>\nmetric\n</parameter>\n</function>\n</tool_call>";
    const auto parsed = ovms::test::parseWithStreamer(*qwen4TestTokenizer, parser, encode(output), true, true);

    EXPECT_TRUE(parsed.reasoning.empty());
    EXPECT_EQ(parsed.content, "Checking both cities.\n");
    ASSERT_EQ(parsed.toolCalls.size(), 2u);
    EXPECT_EQ(parsed.toolCalls[0].name, "get_current_weather");
    EXPECT_EQ(parsed.toolCalls[0].arguments, R"({"location":"Guangzhou, China","unit":"metric"})");
    EXPECT_EQ(parsed.toolCalls[1].name, "get_current_weather");
    EXPECT_EQ(parsed.toolCalls[1].arguments, R"({"location":"Beijing, China","unit":"metric"})");
}

TEST_F(Qwen4OutputParserTest, ReasoningWithImplicitStartAndParallelToolCalls) {
    const std::string prompt = "<|im_start|>assistant\n<think>";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen4"), prompt);
    ASSERT_TRUE(context.reasoning.implicitStart);
    ASSERT_FALSE(context.reasoning.completedInPrompt);

    OutputParser parser(*qwen4TestTokenizer, "qwen4", "qwen4", schemas, context);
    const std::string output =
        "Need weather for two cities.</think>"
        "<tool_call>\n<function=get_current_weather>\n<parameter=location>\nGuangzhou, China\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=get_current_weather>\n<parameter=location>\nBeijing, China\n</parameter>\n</function>\n</tool_call>";
    const auto parsed = ovms::test::parseWithStreamer(*qwen4TestTokenizer, parser, encode(output), true, true);

    EXPECT_EQ(parsed.reasoning, "Need weather for two cities.");
    EXPECT_TRUE(parsed.content.empty());
    ASSERT_EQ(parsed.toolCalls.size(), 2u);
    EXPECT_EQ(parsed.toolCalls[0].arguments, R"({"location":"Guangzhou, China"})");
    EXPECT_EQ(parsed.toolCalls[1].arguments, R"({"location":"Beijing, China"})");
}

TEST_F(Qwen4OutputParserTest, ThinkingDisabledWhenCompletedInPrompt) {
    const std::string prompt = "<|im_start|>assistant\n<think></think>";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen4"), prompt);
    ASSERT_TRUE(context.reasoning.completedInPrompt);

    OutputParser parser(*qwen4TestTokenizer, "qwen4", "qwen4", schemas, context);
    const std::string output = "<think>literal text</think> answer";
    const auto parsed = ovms::test::parseWithStreamer(*qwen4TestTokenizer, parser, encode(output), true, true);

    EXPECT_TRUE(parsed.reasoning.empty());
    EXPECT_EQ(parsed.content, output);

    // Direct parseChunk call on a disabled Qwen4ReasoningParser must safely return nullopt.
    Qwen4ReasoningParser directParser(*qwen4TestTokenizer, std::nullopt, context);
    EXPECT_FALSE(directParser.parseChunk(output, {}, ov::genai::GenerationFinishReason::NONE).has_value());
}

TEST_F(Qwen4OutputParserTest, ToolGuidanceUsesQwen3CoderGrammar) {
    const auto request = ovms::test::makeToolGuidanceConversation({ToolChoiceMode::Required, ovms::test::ServerGuidance::Disabled, ovms::test::PromptState::NotApplicable,
        {{"string_tool", schemas.at("string_tool").stringRepr}}, ""});
    GenerationConfigBuilder builder{{}, "qwen4", false, DecodingMethod::STANDARD};
    builder.build(request, {}, "qwen4", *qwen4TestTokenizer);
    ASSERT_TRUE(builder.getConfig().structured_output_config.has_value());
}

TEST_F(Qwen4OutputParserTest, Qwen3CoderUsesToolSpecialTagsFlagFromContext) {
    ModelGenerationContext context;
    context.tool.tagsAreSpecialTokens = true;
    Qwen3CoderToolParser parser(*qwen4TestTokenizer, schemas, std::nullopt, context);
    EXPECT_TRUE(parser.getParsingConfig().needsSpecialTokens);
    EXPECT_EQ(parser.getParsingConfig().tokenIdStartTags, (std::vector<std::string>{"<tool_call>", "<function="}));
    EXPECT_EQ(parser.getResolvedStartTokenToTag().size(), 1u);  // only <tool_call> is a single token
}
