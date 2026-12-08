//*****************************************************************************
// Copyright 2025 Intel Corporation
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
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../../../llm/io_processing/base_output_parser.hpp"
#include "../../../llm/io_processing/qwen3/reasoning_parser.hpp"
#include "../../../llm/io_processing/gemma4/gemma4_reasoning_parser.hpp"
#include "../../../llm/io_processing/output_parser.hpp"
#include "../../../llm/io_processing/parser_config_validation.hpp"
#include "output_parser_test_utils.hpp"
#include "../../platform_utils.hpp"

using namespace ovms;

#ifdef _WIN32
const std::string tokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\Qwen3-8B-int4-ov";
#else
// Hardcoded for usage in docker container
const std::string tokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/Qwen3-8B-int4-ov";
#endif

// TODO @przepeck: change the model when it will be accessible
#ifdef _WIN32
const std::string specialThinkTokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\Qwen4-35B-A3B-int4-ov";
#else
const std::string specialThinkTokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/Qwen4-35B-A3B-int4-ov";
#endif

static ovms::ToolsSchemas_t EMPTY_TOOLS_SCHEMA = {};  // not used for Qwen3
static std::unique_ptr<ov::genai::Tokenizer> qwen3Tokenizer;

class Qwen3OutputParserTest : public ::testing::Test {
protected:
    std::unique_ptr<OutputParser> outputParser;

    static void SetUpTestSuite() {
        try {
            qwen3Tokenizer = std::make_unique<ov::genai::Tokenizer>(tokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize qwen3 tokenizer: " << e.what();
        } catch (...) {
            FAIL() << "Failed to initialize qwen3 tokenizer due to unknown error.";
        }
    }

    static void TearDownTestSuite() {
        qwen3Tokenizer.reset();
    }

    void SetUp() override {
        // For Qwen3 model we use hermes3 tool parser (due to the same format of generated tool calls) and qwen3 reasoning parser
        outputParser = std::make_unique<OutputParser>(*qwen3Tokenizer, "hermes3", "qwen3", EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
    }
};

TEST(ReasoningContextTest, DefaultMetadataDetectsReasoningWithoutParserInstances) {
    for (const auto& parserName : getSupportedReasoningParserNames()) {
        const auto config = getDefaultReasoningParsingConfig(parserName);
        ASSERT_FALSE(config.startTags.empty()) << parserName;
        const std::string prompt = "assistant\n" + config.startTags.front() + "\n";
        const auto context = determineModelGenerationContext(config, prompt);
        EXPECT_TRUE(context.reasoning.implicitStart) << parserName;
        EXPECT_EQ(context.reasoning.begin, config.startTags.front()) << parserName;
    }
    const std::string prompt = "assistant\n<think>\n";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig(""), prompt);
    EXPECT_FALSE(context.reasoning.implicitStart);
    EXPECT_TRUE(context.reasoning.begin.empty());
}

TEST(ReasoningContextTest, DevstralMetadataUsesThinkTags) {
    const auto config = getDefaultReasoningParsingConfig("devstral");
    EXPECT_EQ(config.startTags, std::vector<std::string>{"[THINK]"});
    EXPECT_EQ(config.endTags, std::vector<std::string>{"[/THINK]"});
}

TEST(ReasoningContextTest, EmptyMetadataReturnsEmptyContext) {
    const std::string prompt(10000, 'x');
    const auto context = determineModelGenerationContext({}, prompt);
    EXPECT_TRUE(context.reasoning.begin.empty());
    EXPECT_TRUE(context.reasoning.end.empty());
    EXPECT_FALSE(context.reasoning.implicitStart);
    EXPECT_FALSE(context.reasoning.completedInPrompt);
}

TEST(ReasoningContextTest, EndOnlyMetadataStillDetectsCompletedReasoning) {
    OutputParsingConfig config;
    config.endTags = {"</think>"};
    const std::string prompt = "reasoning</think>\n";
    const auto context = determineModelGenerationContext(config, prompt);
    EXPECT_TRUE(context.reasoning.begin.empty());
    EXPECT_EQ(context.reasoning.end, "</think>");
    EXPECT_FALSE(context.reasoning.implicitStart);
    EXPECT_TRUE(context.reasoning.completedInPrompt);
}

TEST_F(Qwen3OutputParserTest, ConstructorsAcceptContextAndPreserveConfigOverrides) {
    const std::string prompt = "<think>\n";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig("qwen3"), prompt);
    const auto config = getDefaultReasoningParsingConfig("qwen3");
    Qwen3ReasoningParser qwen(*qwen3Tokenizer, config, context);
    Gemma4ReasoningParser gemma(*qwen3Tokenizer, config, context);
    EXPECT_EQ(qwen.getParsingConfig().startTags, config.startTags);
    EXPECT_EQ(qwen.getParsingConfig().endTags, config.endTags);
    EXPECT_EQ(gemma.getParsingConfig().startTags, config.startTags);
    EXPECT_EQ(gemma.getParsingConfig().endTags, config.endTags);

    OutputParser parser(*qwen3Tokenizer, "hermes3", "qwen3", EMPTY_TOOLS_SCHEMA, context);
    for (const bool reset : {false, true}) {
        if (reset) {
            parser.resetStreamingState();
        }
        const auto delta = parser.parseChunk("thinking", {}, false, ov::genai::GenerationFinishReason::NONE);
        ASSERT_TRUE(delta.has_value());
        const auto* reasoning = std::get_if<ReasoningDelta>(&*delta);
        ASSERT_NE(reasoning, nullptr);
        EXPECT_EQ(reasoning->text, "thinking");
    }
}

TEST_F(Qwen3OutputParserTest, SingleSpecialTokenDetection) {
    EXPECT_FALSE(isSingleSpecialToken(*qwen3Tokenizer, "<think>"));  // added token, but not special
    EXPECT_FALSE(isSingleSpecialToken(*qwen3Tokenizer, "</think>"));
    EXPECT_TRUE(isSingleSpecialToken(*qwen3Tokenizer, "<|im_start|>"));
    EXPECT_FALSE(isSingleSpecialToken(*qwen3Tokenizer, "<|im_start|>assistant"));  // multi-token
    EXPECT_FALSE(isSingleSpecialToken(*qwen3Tokenizer, "hello"));
    EXPECT_FALSE(isSingleSpecialToken(*qwen3Tokenizer, ""));
}

TEST_F(Qwen3OutputParserTest, PlainTextThinkTagsKeepTextConfig) {
    ovms::ModelGenerationContext context;
    context.reasoning.tagsAreSpecialTokens = hasSingleSpecialTokenTags(*qwen3Tokenizer, Qwen3ReasoningParser::getDefaultReasoningParsingConfig());
    EXPECT_FALSE(*context.reasoning.tagsAreSpecialTokens);
    Qwen3ReasoningParser parser(*qwen3Tokenizer, std::nullopt, context);
    EXPECT_TRUE(parser.getParsingConfig().tokenIdStartTags.empty());
    EXPECT_FALSE(parser.getParsingConfig().needsSpecialTokens);
    EXPECT_TRUE(parser.getResolvedStartTokenToTag().empty());
}

namespace {
class ConfigOnlyParser : public BaseOutputParser {
public:
    using BaseOutputParser::BaseOutputParser;
    std::optional<Delta> parseChunk(const std::string&, const std::vector<int64_t>&, ov::genai::GenerationFinishReason) override { return std::nullopt; }
};

ovms::ModelGenerationContext contextWithSpecialTags(std::optional<bool> tagsAreSpecialTokens) {
    ovms::ModelGenerationContext context;
    context.reasoning.tagsAreSpecialTokens = tagsAreSpecialTokens;
    return context;
}
}  // namespace

TEST_F(Qwen3OutputParserTest, DetectionOnlyAddsSpecialTokenSettings) {
    OutputParsingConfig config;
    config.startTags = {"<think>"};
    config.endTags = {"</think>"};
    EXPECT_FALSE(hasSingleSpecialTokenTags(*qwen3Tokenizer, config));
    config.endTags = {"<|im_end|>"};
    EXPECT_TRUE(hasSingleSpecialTokenTags(*qwen3Tokenizer, config));
    config.startTags = {"<|im_start|>assistant"};  // multi-token
    config.endTags = {"</think>"};
    EXPECT_FALSE(hasSingleSpecialTokenTags(*qwen3Tokenizer, config));

    config.startTags = {"<think>"};
    for (const std::optional<bool> flag : {std::optional<bool>{}, std::optional<bool>{false}}) {
        ConfigOnlyParser unchanged(*qwen3Tokenizer, config, ovms::ModelGenerationContext{}, flag);
        EXPECT_TRUE(unchanged.getParsingConfig().tokenIdStartTags.empty());
        EXPECT_FALSE(unchanged.getParsingConfig().needsSpecialTokens);
    }
    ConfigOnlyParser detected(*qwen3Tokenizer, config, ovms::ModelGenerationContext{}, true);
    EXPECT_EQ(detected.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<think>"});
    EXPECT_TRUE(detected.getParsingConfig().needsSpecialTokens);

    config.tokenIdStartTags = {"<think>"};
    config.needsSpecialTokens = true;
    ConfigOnlyParser kept(*qwen3Tokenizer, config, ovms::ModelGenerationContext{}, false);
    EXPECT_EQ(kept.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<think>"});
    EXPECT_TRUE(kept.getParsingConfig().needsSpecialTokens);
    ConfigOnlyParser noDuplicate(*qwen3Tokenizer, config, ovms::ModelGenerationContext{}, true);
    EXPECT_EQ(noDuplicate.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<think>"});

    config.tokenIdStartTags.clear();
    config.defaultDecodingWithSpecialTokens = true;
    ConfigOnlyParser alreadyDecodedWithSpecialTokens(*qwen3Tokenizer, config, ovms::ModelGenerationContext{}, true);
    EXPECT_TRUE(alreadyDecodedWithSpecialTokens.getParsingConfig().tokenIdStartTags.empty());
}

TEST_F(Qwen3OutputParserTest, ParserUsesSpecialTagsFlagFromContextWithoutProbing) {
    ovms::ModelGenerationContext context;
    context.reasoning.tagsAreSpecialTokens = true;
    Qwen3ReasoningParser parser(*qwen3Tokenizer, std::nullopt, context);
    EXPECT_EQ(parser.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<think>"});
    EXPECT_TRUE(parser.getParsingConfig().needsSpecialTokens);

    Qwen3ReasoningParser noContextParser(*qwen3Tokenizer, std::nullopt, ovms::ModelGenerationContext{});
    EXPECT_TRUE(noContextParser.getParsingConfig().tokenIdStartTags.empty());
    EXPECT_FALSE(noContextParser.getParsingConfig().needsSpecialTokens);
}

TEST_F(Qwen3OutputParserTest, ConfigOverrideIsUpgradedBySpecialTagsFlag) {
    OutputParsingConfig config;
    config.startTags = {"<|im_start|>"};
    config.endTags = {"<|im_end|>"};
    Qwen3ReasoningParser parser(*qwen3Tokenizer, config, contextWithSpecialTags(true));
    EXPECT_EQ(parser.getParsingConfig().tokenIdStartTags, std::vector<std::string>{"<|im_start|>"});
    EXPECT_TRUE(parser.getParsingConfig().needsSpecialTokens);
}

class Qwen3SpecialThinkTokensTest : public ::testing::Test {
protected:
    static inline std::unique_ptr<ov::genai::Tokenizer> tokenizer;

    static void SetUpTestSuite() {
        try {
            tokenizer = std::make_unique<ov::genai::Tokenizer>(specialThinkTokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize tokenizer: " << e.what();
        }
    }

    static void TearDownTestSuite() {
        tokenizer.reset();
    }

    std::vector<int64_t> encode(const std::string& text) {
        auto tensor = tokenizer->encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    }

    ovms::ModelGenerationContext context;

    void SetUp() override {
        context.reasoning.tagsAreSpecialTokens = hasSingleSpecialTokenTags(*tokenizer, Qwen3ReasoningParser::getDefaultReasoningParsingConfig());
    }
};

TEST_F(Qwen3SpecialThinkTokensTest, ProbeDetectsSpecialThinkTags) {
    EXPECT_TRUE(isSingleSpecialToken(*tokenizer, "<think>"));
    EXPECT_TRUE(isSingleSpecialToken(*tokenizer, "</think>"));
    Qwen3ReasoningParser parser(*tokenizer, std::nullopt, context);
    EXPECT_TRUE(parser.getParsingConfig().needsSpecialTokens);
    EXPECT_EQ(parser.getResolvedStartTokenToTag().size(), 1);
}

TEST_F(Qwen3SpecialThinkTokensTest, ReasoningExtractedWhenSpecialTokensSkipped) {
    OutputParser outputParser(*tokenizer, "", "qwen3", EMPTY_TOOLS_SCHEMA, context);
    std::vector<int64_t> tokens = encode("<think>");
    for (const auto& part : {encode("Thinking about it"), encode("</think>"), encode("The answer")}) {
        tokens.insert(tokens.end(), part.begin(), part.end());
    }
    for (const bool userWantsSpecialTokens : {false, true}) {
        ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*tokenizer, outputParser, tokens, false, userWantsSpecialTokens);
        EXPECT_EQ(parsedOutput.reasoning, "Thinking about it") << userWantsSpecialTokens;
        EXPECT_EQ(parsedOutput.content, "The answer") << userWantsSpecialTokens;
    }
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithSingleToolCallNoThinking) {
    std::string input = "<tool_call>{\"name\": \"example_tool\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": 42}}</tool_call>";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);  // ID should be generated
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithSingleToolCallAndThinking) {
    std::string input = "<think>Thinking about the tool call</think>"
                        "<tool_call>{\"name\": \"example_tool\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": 42}}</tool_call>";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "Thinking about the tool call");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);  // ID should be generated
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithThreeToolCallsNoThinking) {
    std::string input = "<tool_call>{\"name\": \"example_tool\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": 42}}</tool_call>"
                        "<tool_call>{\"name\": \"another_tool\", \"arguments\": {\"param1\": \"data\", \"param2\": true}}</tool_call>"
                        "<tool_call>{\"name\": \"third_tool\", \"arguments\": {\"key\": \"value\"}}</tool_call>";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");

    ASSERT_EQ(parsedOutput.toolCalls.size(), 3);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);  // ID should be generated
    auto firstToolCallId = parsedOutput.toolCalls[0].id;

    EXPECT_EQ(parsedOutput.toolCalls[1].name, "another_tool");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"param1\":\"data\",\"param2\":true}");
    EXPECT_EQ(parsedOutput.toolCalls[1].id.empty(), false);  // ID should be generated
    auto secondToolCallId = parsedOutput.toolCalls[1].id;
    EXPECT_NE(firstToolCallId, secondToolCallId);  // IDs should be different

    EXPECT_EQ(parsedOutput.toolCalls[2].name, "third_tool");
    EXPECT_EQ(parsedOutput.toolCalls[2].arguments, "{\"key\":\"value\"}");
    EXPECT_EQ(parsedOutput.toolCalls[2].id.empty(), false);  // ID should be generated
    auto thirdToolCallId = parsedOutput.toolCalls[2].id;
    EXPECT_NE(firstToolCallId, thirdToolCallId);   // IDs should be different
    EXPECT_NE(secondToolCallId, thirdToolCallId);  // IDs should be different
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithThreeToolCallsAndThinking) {
    std::string input = "<think>Thinking about the tool calls</think>"
                        "<tool_call>{\"name\": \"example_tool\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": 42}}</tool_call>"
                        "<tool_call>{\"name\": \"another_tool\", \"arguments\": {\"param1\": \"data\", \"param2\": true}}</tool_call>"
                        "<tool_call>{\"name\": \"third_tool\", \"arguments\": {\"key\": \"value\"}}</tool_call>";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "Thinking about the tool calls");

    ASSERT_EQ(parsedOutput.toolCalls.size(), 3);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);  // ID should be generated
    auto firstToolCallId = parsedOutput.toolCalls[0].id;

    EXPECT_EQ(parsedOutput.toolCalls[1].name, "another_tool");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"param1\":\"data\",\"param2\":true}");
    EXPECT_EQ(parsedOutput.toolCalls[1].id.empty(), false);  // ID should be generated
    auto secondToolCallId = parsedOutput.toolCalls[1].id;
    EXPECT_NE(firstToolCallId, secondToolCallId);  // IDs should be different

    EXPECT_EQ(parsedOutput.toolCalls[2].name, "third_tool");
    EXPECT_EQ(parsedOutput.toolCalls[2].arguments, "{\"key\":\"value\"}");
    EXPECT_EQ(parsedOutput.toolCalls[2].id.empty(), false);  // ID should be generated
    auto thirdToolCallId = parsedOutput.toolCalls[2].id;
    EXPECT_NE(firstToolCallId, thirdToolCallId);   // IDs should be different
    EXPECT_NE(secondToolCallId, thirdToolCallId);  // IDs should be different
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithContentAndNoToolCalls) {
    std::string input = "This is a regular model response without tool calls.";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "This is a regular model response without tool calls.");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Qwen3OutputParserTest, ParseToolCallOutputWithContentAndSingleToolCall) {
    std::string input = "This is a content part and next will be a tool call.\n\n<tool_call>{\"name\": \"example_tool\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": 42}}</tool_call>";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    // generatedTokens should now contain content followed by bot token ID and then tool call
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "This is a content part and next will be a tool call.\n\n");
    EXPECT_EQ(parsedOutput.reasoning, "");

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);  // ID should be generated
}

// Major positive test for streaming tool calls with reasoning and multiple chunks and phase switching
TEST_F(Qwen3OutputParserTest, HolisticStreaming) {
    std::vector<std::pair<std::string, std::optional<std::string>>> chunkToDeltaVec{
        // Thinking phase
        {"<think>", std::nullopt},
        {"Now ", "{\"delta\":{\"reasoning_content\":\"Now \"}}"},
        {"we are ", "{\"delta\":{\"reasoning_content\":\"we are \"}}"},
        {"thinking ", "{\"delta\":{\"reasoning_content\":\"thinking \"}}"},
        {"</think>", std::nullopt},
        // Tool call phase
        // Starting first tool. Collecting chunk until full name is received. Don't return until then.
        {"<tool_call>\n", std::nullopt},
        {"{\"", std::nullopt},
        {"name", std::nullopt},
        {"\":", std::nullopt},
        {" \"", std::nullopt},
        {"super", std::nullopt},
        {"_", std::nullopt},
        {"tool", std::nullopt},
        {"\",", std::nullopt},
        {" \"", std::nullopt},
        {"arguments", std::nullopt},
        // As we have 'arguments' key present, we can return first delta
        {"\":", "{\"delta\":{\"tool_calls\":[{\"id\":\"XXXXXXXXX\",\"type\":\"function\",\"index\":0,\"function\":{\"name\":\"super_tool\"}}]}}"},
        // Consecutive deltas without 'id' and 'type'. In order to find the end of arguments parser has one chunk delay to handle end of tool.
        {" {", std::nullopt},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\"}}]}}"},
        {"arg1", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"arg1\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"value1", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\", ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"value1\"}}]}}"},
        {"arg2", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\", \"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"arg2\"}}]}}"},
        {"{\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"nested_arg1", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"\"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_arg1\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"nested_value1", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\", ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_value1\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\", \"}}]}}"},
        {"nested_arg2", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_arg2\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"nested_value2", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\"}}}", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_value2\"}}]}}"},
        {"</tool_call>\n", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"}}\"}}]}}"},
        // Starting second tool. Collecting chunk until full name is received. Don't return until then.
        {"<tool_call>\n", std::nullopt},
        {"{\"", std::nullopt},
        {"name", std::nullopt},
        {"\":", std::nullopt},
        {" \"", std::nullopt},
        {"super", std::nullopt},
        {"_tool", std::nullopt},
        {"_number", std::nullopt},
        {"_two", std::nullopt},
        {"\",", std::nullopt},
        {" \"", std::nullopt},
        {"arguments", std::nullopt},
        // As we have 'arguments' key present, we can return first delta
        {"\":", "{\"delta\":{\"tool_calls\":[{\"id\":\"XXXXXXXXX\",\"type\":\"function\",\"index\":1,\"function\":{\"name\":\"super_tool_number_two\"}}]}}"},
        // Consecutive deltas without 'id' and 'type'. In order to find the end of arguments parser has one chunk delay to handle end of tool.
        {" {", std::nullopt},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"{\"}}]}}"},
        {"arg1", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"arg1\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"val{{{ue1", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"val{{{ue1\"}}]}}"},
        {"}", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"}", "{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"}\"}}]}}"},  // returning last arguments part
        {"</tool_call>\n", std::nullopt},                                                          // closed main JSON, with the last chunk, now only return nullopt
    };

    for (const auto& [chunk, expectedDelta] : chunkToDeltaVec) {
        std::optional<ovms::Delta> doc = outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE);
        if (!expectedDelta.has_value() && !doc.has_value()) {
            continue;  // Both are nullopt, OK
        }
        if (expectedDelta.has_value() && doc.has_value()) {
            std::string docStr = ovms::test::deltaToJson(*doc);
            // If both strings contain "id":"...", compare id values by length and alphanumeric, else compare whole strings
            std::string expected = expectedDelta.value();
            std::string idKey = "\"id\":\"";
            auto docIdPos = docStr.find(idKey);
            auto expectedIdPos = expected.find(idKey);
            if (docIdPos != std::string::npos && expectedIdPos != std::string::npos) {
                auto docIdStart = docIdPos + idKey.size();
                auto docIdEnd = docStr.find("\"", docIdStart);
                auto expectedIdStart = expectedIdPos + idKey.size();
                auto expectedIdEnd = expected.find("\"", expectedIdStart);
                ASSERT_NE(docIdEnd, std::string::npos);
                ASSERT_NE(expectedIdEnd, std::string::npos);
                std::string docId = docStr.substr(docIdStart, docIdEnd - docIdStart);
                std::string expectedId = expected.substr(expectedIdStart, expectedIdEnd - expectedIdStart);
                EXPECT_EQ(docId.size(), expectedId.size()) << "ID length mismatch for chunk: " << chunk;
                EXPECT_TRUE(std::all_of(docId.begin(), docId.end(), ::isalnum)) << "ID not alphanumeric for chunk: " << chunk;
                // Compare everything except the id value
                std::string docStrNoId = docStr;
                std::string expectedNoId = expected;
                docStrNoId.replace(docIdStart, docId.size(), std::string(docId.size(), '*'));
                expectedNoId.replace(expectedIdStart, expectedId.size(), std::string(expectedId.size(), '*'));
                EXPECT_EQ(docStrNoId, expectedNoId) << "Mismatch for chunk (ignoring id value): " << chunk;
            } else {
                EXPECT_EQ(docStr, expected) << "Mismatch for chunk: " << chunk << " Received: " << docStr << ", expected: " << expected;
            }
        } else {
            std::string expectedStr = expectedDelta.has_value() ? expectedDelta.value() : "std::nullopt";
            std::string docStr = doc.has_value() ? [&]() {
                return ovms::test::deltaToJson(*doc);
            }()
                                                 : "std::nullopt";
            FAIL() << "Mismatch between expectedDelta and doc for chunk: " << chunk
                   << "\nexpectedDelta: " << expectedStr
                   << "\ndoc: " << docStr;
        }
    }
}

// Positive test for streaming tool calls with complex arguments containing special characters
TEST_F(Qwen3OutputParserTest, StreamingToolWithComplexArguments) {
    std::vector<std::tuple<std::string, std::optional<std::string>>> chunkToDeltaVec{
        // Starting first tool. Collecting chunk until full name is received. Don't return until then.
        {"<tool_call>\n", std::nullopt},
        {"{\"", std::nullopt},
        {"name", std::nullopt},
        {"\":", std::nullopt},
        {" \"", std::nullopt},
        {"python_code", std::nullopt},
        {"_", std::nullopt},
        {"execution_tool", std::nullopt},
        {"\",", std::nullopt},
        {" \"", std::nullopt},
        {"arguments", std::nullopt},
        // As we have 'arguments' key present, we can return first delta
        {"\":", "{\"delta\":{\"tool_calls\":[{\"id\":\"XXXXXXXXX\",\"type\":\"function\",\"index\":0,\"function\":{\"name\":\"python_code_execution_tool\"}}]}}"},
        // Consecutive deltas without 'id' and 'type'. In order to find the end of arguments parser has one chunk delay to handle end of tool.
        {" {", std::nullopt},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\"}}]}}"},
        {"function", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\": ", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"function\"}}]}}"},
        {"\"", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        /*
        Next chunks will simulate sending piece of Python code as argument value.
        ```python
        def example_function(arg1, arg2):
            nested_dict = {"nested_arg1": "nested_value1", "nested_arg2": "nested_value2"}
            if arg1 == "value1" and arg2 == "arg2":
                return nested_dict
            else:
                return {}
        ```
        */
        {"def example_function(arg1, arg2):\n", "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},

        {"\tnested_dict = {\"nested_arg1\": \"nested_value1\", \"nested_arg2\": \"nested_value2\"}\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"def example_function(arg1, arg2):\\n\"}}]}}"},
        {"\tif arg1 == \"value1\" and arg2 == \"arg2\":\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\tnested_dict = {\\\"nested_arg1\\\": \\\"nested_value1\\\", \\\"nested_arg2\\\": \\\"nested_value2\\\"}\\n\"}}]}}"},
        {"\t\treturn nested_dict\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\tif arg1 == \\\"value1\\\" and arg2 == \\\"arg2\\\":\\n\"}}]}}"},
        {"\telse:\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\t\\treturn nested_dict\\n\"}}]}}"},
        {"\t\treturn {}\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\telse:\\n\"}}]}}"},
        {"nested_arg1",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\t\\treturn {}\\n\"}}]}}"},
        {"\": ",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_arg1\"}}]}}"},
        {"\"",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"nested_value1",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\", ",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_value1\"}}]}}"},
        {"\"",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\", \"}}]}}"},
        {"nested_arg2",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\": ",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_arg2\"}}]}}"},
        {"\"",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\": \"}}]}}"},
        {"nested_value2",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"\"}}]}}"},
        {"\"}}}",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"nested_value2\"}}]}}"},
        {"</tool_call>\n",
            "{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"}}\"}}]}}"},
    };

    for (const auto& [chunk, expectedDelta] : chunkToDeltaVec) {
        std::optional<ovms::Delta> doc = outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE);
        if (!expectedDelta.has_value() && !doc.has_value()) {
            continue;  // Both are nullopt, OK
        }
        if (expectedDelta.has_value() && doc.has_value()) {
            std::string docStr = ovms::test::deltaToJson(*doc);
            // If both strings contain "id":"...", compare id values by length and alphanumeric, else compare whole strings
            std::string expected = expectedDelta.value();
            std::string idKey = "\"id\":\"";
            auto docIdPos = docStr.find(idKey);
            auto expectedIdPos = expected.find(idKey);
            if (docIdPos != std::string::npos && expectedIdPos != std::string::npos) {
                auto docIdStart = docIdPos + idKey.size();
                auto docIdEnd = docStr.find("\"", docIdStart);
                auto expectedIdStart = expectedIdPos + idKey.size();
                auto expectedIdEnd = expected.find("\"", expectedIdStart);
                ASSERT_NE(docIdEnd, std::string::npos);
                ASSERT_NE(expectedIdEnd, std::string::npos);
                std::string docId = docStr.substr(docIdStart, docIdEnd - docIdStart);
                std::string expectedId = expected.substr(expectedIdStart, expectedIdEnd - expectedIdStart);
                EXPECT_EQ(docId.size(), expectedId.size()) << "ID length mismatch for chunk: " << chunk;
                EXPECT_TRUE(std::all_of(docId.begin(), docId.end(), ::isalnum)) << "ID not alphanumeric for chunk: " << chunk;
                // Compare everything except the id value
                std::string docStrNoId = docStr;
                std::string expectedNoId = expected;
                docStrNoId.replace(docIdStart, docId.size(), std::string(docId.size(), '*'));
                expectedNoId.replace(expectedIdStart, expectedId.size(), std::string(expectedId.size(), '*'));
                EXPECT_EQ(docStrNoId, expectedNoId) << "Mismatch for chunk (ignoring id value): " << chunk;
            } else {
                EXPECT_EQ(docStr, expected) << "Mismatch for chunk: " << chunk << " Received: " << docStr << ", expected: " << expected;
            }
        } else {
            std::string expectedStr = expectedDelta.has_value() ? expectedDelta.value() : "std::nullopt";
            std::string docStr = doc.has_value() ? [&]() {
                return ovms::test::deltaToJson(*doc);
            }()
                                                 : "std::nullopt";
            FAIL() << "Mismatch between expectedDelta and doc for chunk: " << chunk
                   << "\nexpectedDelta: " << expectedStr
                   << "\ndoc: " << docStr;
        }
    }
}

TEST_F(Qwen3OutputParserTest, ToolCallsInsideReasoningStreaming) {
    std::vector<std::pair<std::string, std::optional<std::string>>> chunkToDeltaVec{
        // Thinking phase
        {"<think>", std::nullopt},
        {"Now ", "{\"delta\":{\"reasoning_content\":\"Now \"}}"},
        {"we are ", "{\"delta\":{\"reasoning_content\":\"we are \"}}"},
        {"thinking ", "{\"delta\":{\"reasoning_content\":\"thinking \"}}"},
        // When tool call starts in a thinking phase we treat it as regular content
        {"<tool_call>\n", "{\"delta\":{\"reasoning_content\":\"<tool_call>\\n\"}}"},
        {"{\"", "{\"delta\":{\"reasoning_content\":\"{\\\"\"}}"},
        {"name", "{\"delta\":{\"reasoning_content\":\"name\"}}"},
        {"\":", "{\"delta\":{\"reasoning_content\":\"\\\":\"}}"},
        {" \"", "{\"delta\":{\"reasoning_content\":\" \\\"\"}}"},
        {"super", "{\"delta\":{\"reasoning_content\":\"super\"}}"},
        {"_tool", "{\"delta\":{\"reasoning_content\":\"_tool\"}}"},
        {"_number", "{\"delta\":{\"reasoning_content\":\"_number\"}}"},
        {"_two", "{\"delta\":{\"reasoning_content\":\"_two\"}}"},
        {"\",", "{\"delta\":{\"reasoning_content\":\"\\\",\"}}"},
        {" \"", "{\"delta\":{\"reasoning_content\":\" \\\"\"}}"},
        {"arguments", "{\"delta\":{\"reasoning_content\":\"arguments\"}}"},
        {"\":", "{\"delta\":{\"reasoning_content\":\"\\\":\"}}"},
        {" {", "{\"delta\":{\"reasoning_content\":\" {\"}}"},
        {"\"", "{\"delta\":{\"reasoning_content\":\"\\\"\"}}"},
        {"arg1", "{\"delta\":{\"reasoning_content\":\"arg1\"}}"},
        {"\": ", "{\"delta\":{\"reasoning_content\":\"\\\": \"}}"},
        {"\"", "{\"delta\":{\"reasoning_content\":\"\\\"\"}}"},
        {"val{{{ue1", "{\"delta\":{\"reasoning_content\":\"val{{{ue1\"}}"},
        {"\"", "{\"delta\":{\"reasoning_content\":\"\\\"\"}}"},
        {"}", "{\"delta\":{\"reasoning_content\":\"}\"}}"},
        {"}", "{\"delta\":{\"reasoning_content\":\"}\"}}"},
        {"</tool_call>\n", "{\"delta\":{\"reasoning_content\":\"</tool_call>\\n\"}}"},
        {"</think>", std::nullopt},
    };

    for (const auto& [chunk, expectedDelta] : chunkToDeltaVec) {
        std::optional<ovms::Delta> doc = outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE);
        if (!expectedDelta.has_value() && !doc.has_value()) {
            continue;  // Both are nullopt, OK
        }
        if (expectedDelta.has_value() && doc.has_value()) {
            std::string docStr = ovms::test::deltaToJson(*doc);
            std::string expected = expectedDelta.value();
            EXPECT_EQ(docStr, expected) << "Mismatch for chunk: " << chunk;
        } else {
            FAIL() << "Mismatch between expectedDelta and doc for chunk: " << chunk;
        }
    }
}

// Negative test cases

TEST_F(Qwen3OutputParserTest, ToolCallsBrokenJson) {
    std::vector<std::pair<std::string, bool>> chunkToErrorVec{
        {"<tool_call>\n", false},
        {"{\"", false},
        {"name", false},
        {"\"}", true},                    // With this chunk, JSON becomes invalid, we expect error.
        {", {", true},                    // The previous chunk already made JSON invalid, so we expect error.
        {"\"arg1\": \"value1\"}", true},  // Still invalid JSON, we expect error.
        {"</tool_call>\n", true},         // Closing invalid tool, throws due to the delay
        {"<tool_call>\n", false},         // Starting a new tool clears the state, so no error from this point
        {"{\"name\": ", false},
        {"\"another_tool\", ", false},
        {"\"arguments\": {\"param1\":", false},
        {"\"data\", \"param2\": true}}", false},
        {"</tool_call>\n", false},
    };
    for (const auto& [chunk, shouldThrow] : chunkToErrorVec) {
        if (shouldThrow) {
            EXPECT_THROW(outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE), std::runtime_error) << "Expected error for chunk: " << chunk;
        } else {
            EXPECT_NO_THROW({
                auto doc = outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE);
                // No further checks, just ensure no exception
            }) << "Unexpected error for chunk: "
               << chunk;
        }
    }
}

TEST_F(Qwen3OutputParserTest, ToolCallsDataAfterToolCall) {
    std::vector<std::pair<std::string, bool>> chunkToErrorVec{
        {"<tool_call>\n", false},
        {"{\"", false},
        {"name\": \"", false},
        {"some_tool\"", false},
        {", \"arguments\"", false},
        {": {\"arg1\": \"value1\"}", false},
        {"</tool_call>\n", false},
        {"<tool_call>\n", false},
        {"{\"name\": ", false},
        {"\"another_tool\", ", false},
        {"\"arguments\": {\"param1\":", false},
        {"\"data\", \"param2\": true}}", false},
        {"</tool_call>\n", false},
        {"This chunk added to JSON buffer breaks it, so we expect an error", true},
        {"Buffer is not cleared, JSON is still broken", true}};
    for (const auto& [chunk, shouldThrow] : chunkToErrorVec) {
        if (shouldThrow) {
            EXPECT_THROW(outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE), std::runtime_error) << "Expected error for chunk: " << chunk;
        } else {
            EXPECT_NO_THROW({
                auto doc = outputParser->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE);
                // No further checks, just ensure no exception
            }) << "Unexpected error for chunk: "
               << chunk;
        }
    }
}

// =====================================================================================
// Implicit reasoning start tests
//
// These cover reasoning-context detection and explicitly applying implicit start when
// the chat template appends the reasoning start tag (e.g. "<think>\n") as the prompt
// suffix, so the model output begins already inside the reasoning segment without
// emitting the start tag itself (Qwen3.6, Qwen3-VL).
// =====================================================================================

// Helper that runs parseChunk over a sequence and collects emitted documents as strings.
namespace {
std::string docToString(const ovms::Delta& delta) {
    return ovms::test::deltaToJson(delta);
}

ovms::ModelGenerationContext determineQwen3Context(const std::string& prompt) {
    auto context = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), prompt);
    context.renderedPrompt = {};
    return context;
}
}  // namespace

// --- Detection ---------------------------------------------------------------

TEST_F(Qwen3OutputParserTest, ImplicitStart_DetectsPromptEndingWithThinkTag) {
    // Prompt ends with the bare start tag - typical Qwen3 enable_thinking=true rendering.
    const auto context = determineQwen3Context("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "reasoning body</think>visible answer";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "reasoning body");
    EXPECT_EQ(parsedOutput.content, "visible answer");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_DetectsPromptEndingWithThinkTagAndTrailingWhitespace) {
    // Real-world templates often append "<think>\n" - trailing newlines must be tolerated.
    // Also exercises the end-tag bundling path: if the BPE tokenizer merges a reasoning-text
    // suffix with the start of "</think>", the streamer's FOUND_INCOMPLETE hold-back may
    // deliver e.g. "...ing</think>" in one chunk. The parser must emit the pre-tag text.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "reasoning</think>answer";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "reasoning");
    EXPECT_EQ(parsedOutput.content, "answer");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_DoesNotTriggerOnUnrelatedPromptSuffix) {
    // Prompt does not end with <think> (e.g. enable_thinking=false renders "<think>\n\n</think>\n\n"
    // then ends with assistant header). Implicit start must NOT activate.
    const auto context = determineQwen3Context("<|im_start|>assistant\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "plain answer without any tags";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "");
    EXPECT_EQ(parsedOutput.content, "plain answer without any tags");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_EmptyPromptDoesNotActivate) {
    const auto context = determineQwen3Context("");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "no reasoning, just content";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "");
    EXPECT_EQ(parsedOutput.content, "no reasoning, just content");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_NoReasoningParserIsNoOp) {
    // When no reasoning parser is configured the call must not affect parsing behavior.
    auto parserWithoutReasoning = std::make_unique<OutputParser>(*qwen3Tokenizer, "hermes3", "", EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
    const std::string prompt = "<|im_start|>assistant\n<think>";
    const auto context = determineModelGenerationContext(getDefaultReasoningParsingConfig(""), prompt);
    EXPECT_FALSE(context.reasoning.implicitStart);
    EXPECT_TRUE(context.reasoning.begin.empty());
    EXPECT_TRUE(context.reasoning.end.empty());
    parserWithoutReasoning->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "regular content";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *parserWithoutReasoning, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "");
    EXPECT_EQ(parsedOutput.content, "regular content");
}

TEST_F(Qwen3OutputParserTest, ResponseFormatContextMatchesImplicitAndCompletedPrompt) {
    const auto implicit = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    EXPECT_EQ(implicit.reasoning.begin, "<think>");
    EXPECT_EQ(implicit.reasoning.end, "</think>");
    EXPECT_TRUE(implicit.reasoning.implicitStart);
    EXPECT_FALSE(implicit.reasoning.completedInPrompt);
    const auto completed = determineQwen3Context("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    EXPECT_FALSE(completed.reasoning.implicitStart);
    EXPECT_TRUE(completed.reasoning.completedInPrompt);
}

TEST_F(Qwen3OutputParserTest, DeterminingReasoningContextDoesNotChangeParserState) {
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    EXPECT_TRUE(context.reasoning.implicitStart);
    const auto delta = outputParser->parseChunk("answer", {}, false, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(delta.has_value());
    EXPECT_EQ(docToString(*delta), R"({"delta":{"content":"answer"}})");
}

TEST_F(Qwen3OutputParserTest, ImplicitThinkingWithJsonAnswerSeparatesReasoningAndContent) {
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    const std::string output = R"(7 has no divisors except 1 and 7.</think>{"answer":"Yes"})";
    const auto encoded = qwen3Tokenizer->encode(output, ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> tokens(encoded.data<int64_t>(), encoded.data<int64_t>() + encoded.get_size());
    const auto parsed = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, tokens, false);
    EXPECT_EQ(parsed.reasoning, "7 has no divisors except 1 and 7.");
    EXPECT_EQ(parsed.content, R"({"answer":"Yes"})");
    EXPECT_TRUE(parsed.toolCalls.empty());
}

// --- Unary parsing ----------------------------------------------------------

TEST_F(Qwen3OutputParserTest, ImplicitStart_UnaryReasoningOnlyOutputBecomesReasoning) {
    // Model finishes before emitting </think> - entire output is reasoning, content empty.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "still thinking when generation stopped";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "still thinking when generation stopped");
    EXPECT_EQ(parsedOutput.content, "");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_UnarySplitsOnEndTag) {
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "let me think</think>final answer";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "let me think");
    EXPECT_EQ(parsedOutput.content, "final answer");
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_UnaryExplicitThinkInOutputStillHonored) {
    // When implicit start is active (prompt ended with <think>) and the model also emits
    // <think> in its output, the tag is literal reasoning content — we are already in
    // REASONING phase so there is no phase transition to trigger.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "prefix<think>inner</think>suffix";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "prefix<think>inner");
    EXPECT_EQ(parsedOutput.content, "suffix");
}

TEST_F(Qwen3OutputParserTest, NoImplicitStart_UnaryMissingStartTagDoesNotExtractReasoning) {
    // Baseline regression: when detect did NOT activate implicit start, output that lacks
    // a start tag must NOT have any reasoning extracted - everything stays in content.
    const auto context = determineQwen3Context("<|im_start|>assistant\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::string input = "leaked reasoning</think>and answer";
    auto generatedTensor = qwen3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*qwen3Tokenizer, *outputParser, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.reasoning, "");
    EXPECT_EQ(parsedOutput.content, "leaked reasoning</think>and answer");
}

// --- Streaming --------------------------------------------------------------

TEST_F(Qwen3OutputParserTest, ImplicitStart_StreamingStartsInReasoningPhase) {
    // With implicit start the very first chunks must be emitted as reasoning_content deltas
    // without waiting for a <think> start tag.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::vector<std::pair<std::string, std::optional<std::string>>> chunks{
        {"Let ", "{\"delta\":{\"reasoning_content\":\"Let \"}}"},
        {"me ", "{\"delta\":{\"reasoning_content\":\"me \"}}"},
        {"think", "{\"delta\":{\"reasoning_content\":\"think\"}}"},
        {"</think>", std::nullopt},
        {"the ", "{\"delta\":{\"content\":\"the \"}}"},
        {"answer", "{\"delta\":{\"content\":\"answer\"}}"},
    };
    for (const auto& [chunk, expected] : chunks) {
        auto doc = outputParser->parseChunk(chunk, {}, false, ov::genai::GenerationFinishReason::NONE);
        if (!expected.has_value()) {
            EXPECT_FALSE(doc.has_value()) << "Unexpected output for chunk: " << chunk;
        } else {
            ASSERT_TRUE(doc.has_value()) << "Missing output for chunk: " << chunk;
            EXPECT_EQ(docToString(*doc), expected.value()) << "Mismatch for chunk: " << chunk;
        }
    }
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_StreamingNoEndTagAllReasoning) {
    // Model finishes while still inside reasoning - every chunk stays reasoning_content.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    std::vector<std::pair<std::string, std::string>> chunks{
        {"deep ", "{\"delta\":{\"reasoning_content\":\"deep \"}}"},
        {"reasoning ", "{\"delta\":{\"reasoning_content\":\"reasoning \"}}"},
        {"text", "{\"delta\":{\"reasoning_content\":\"text\"}}"},
    };
    for (size_t i = 0; i < chunks.size(); ++i) {
        auto finishReason = (i + 1 == chunks.size()) ? ov::genai::GenerationFinishReason::LENGTH : ov::genai::GenerationFinishReason::NONE;
        auto doc = outputParser->parseChunk(chunks[i].first, {}, false, finishReason);
        ASSERT_TRUE(doc.has_value()) << "Missing output for chunk: " << chunks[i].first;
        EXPECT_EQ(docToString(*doc), chunks[i].second) << "Mismatch for chunk: " << chunks[i].first;
    }
}

TEST_F(Qwen3OutputParserTest, ImplicitStart_StreamingHandlesEndTagSplitAcrossChunks) {
    // Incomplete </think> at the end of the chunk must be buffered until the rest arrives.
    const auto context = determineQwen3Context("<|im_start|>assistant\n<think>\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    auto doc = outputParser->parseChunk("thinking", {}, false, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(doc.has_value());
    EXPECT_EQ(docToString(*doc), "{\"delta\":{\"reasoning_content\":\"thinking\"}}");

    // Partial closing tag - must be held in the cache, no emission.
    auto partial = outputParser->parseChunk("</th", {}, false, ov::genai::GenerationFinishReason::NONE);
    EXPECT_FALSE(partial.has_value());

    // Completion of closing tag - tag itself is dropped, no emission.
    auto closed = outputParser->parseChunk("ink>", {}, false, ov::genai::GenerationFinishReason::NONE);
    EXPECT_FALSE(closed.has_value());

    auto after = outputParser->parseChunk("answer", {}, false, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(docToString(*after), "{\"delta\":{\"content\":\"answer\"}}");
}

TEST_F(Qwen3OutputParserTest, NoImplicitStart_StreamingFirstChunkIsContent) {
    // Baseline: without implicit start, output that does not begin with <think> is treated
    // as plain content from the first chunk (preserves pre-existing behavior).
    const auto context = determineQwen3Context("<|im_start|>assistant\n");
    outputParser->setImplicitReasoningStart(context.reasoning.implicitStart);
    auto doc = outputParser->parseChunk("hello", {}, false, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(doc.has_value());
    EXPECT_EQ(docToString(*doc), "{\"delta\":{\"content\":\"hello\"}}");
}
