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
#include <string>
#include <vector>

#include "src/llm/io_processing/base_output_parser.hpp"
#include "src/llm/io_processing/devstral/devstral_reasoning_parser.hpp"
#include "src/llm/io_processing/devstral/tool_parser.hpp"
#include "src/llm/io_processing/output_parser.hpp"
#include "output_parser_test_utils.hpp"
#include "test/platform_utils.hpp"

using namespace ovms;

#ifdef _WIN32
const std::string tokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\unsloth\\Devstral-Small-2507";
#else
// Hardcoded for usage in docker container
const std::string tokenizerPath = "/ovms/src/test/llm_testing/unsloth/Devstral-Small-2507/";
#endif

static ovms::ToolsSchemas_t EMPTY_TOOLS_SCHEMA = {};  // not used for mistral
static std::unique_ptr<ov::genai::Tokenizer> devstralTokenizer;

class DevstralOutputParserTest : public ::testing::Test {
protected:
    std::unique_ptr<OutputParser> outputParserWithRegularToolParsing;

    static void SetUpTestSuite() {
        try {
            devstralTokenizer = std::make_unique<ov::genai::Tokenizer>(tokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize devstral tokenizer: " << e.what();
        } catch (...) {
            FAIL() << "Failed to initialize devstral tokenizer due to unknown error.";
        }
    }

    static void TearDownTestSuite() {
        devstralTokenizer.reset();
    }

    void SetUp() override {
        // declare tools_schema
        static std::map<std::string, std::string> toolSchemasInput = {
            {"example_tool", R"({"properties": {"arg1": {"type": "string", "description": "A string argument."}}, "required": ["arg1"]})"},
        };

        static std::vector<std::unique_ptr<rapidjson::Document>> schemaDocsStorage;

        auto convertStringToolSchemasStringToToolsSchemas = [](
                                                                const std::map<std::string, std::string>& input) -> ToolsSchemas_t {
            ToolsSchemas_t result;
            schemaDocsStorage.clear();
            for (const auto& [name, schemaStr] : input) {
                auto schemaDoc = std::make_unique<rapidjson::Document>();
                if (schemaDoc->Parse(schemaStr.c_str()).HasParseError()) {
                    throw std::runtime_error("Failed to parse schema for tool: " + name);
                }
                result[name] = {schemaDoc.get(), schemaStr};
                schemaDocsStorage.push_back(std::move(schemaDoc));
            }
            return result;
        };

        static ovms::ToolsSchemas_t toolsSchemas = convertStringToolSchemasStringToToolsSchemas(toolSchemasInput);
        outputParserWithRegularToolParsing = std::make_unique<OutputParser>(
            *devstralTokenizer, ovms::test::detectedOutputParserSettings(*devstralTokenizer, "devstral", "devstral"), toolsSchemas, ovms::ModelGenerationContext{});
    }
};

TEST_F(DevstralOutputParserTest, ReasoningParserDetectedConfig) {
    OutputParserSettings settings;
    settings.reasoningTagsAreSpecialTokens = hasSingleSpecialTokenTags(*devstralTokenizer, DevstralReasoningParser::getDefaultReasoningParsingConfig());
    DevstralReasoningParser parser(*devstralTokenizer, std::nullopt, ovms::ModelGenerationContext{}, settings);
    EXPECT_EQ(parser.getResolvedStartTokenToTag().empty(), !*settings.reasoningTagsAreSpecialTokens);
    EXPECT_EQ(parser.getParsingConfig().needsSpecialTokens, *settings.reasoningTagsAreSpecialTokens);
    EXPECT_TRUE(parser.getParsingConfig().defaultDecodingWithSpecialTokens);
}

TEST_F(DevstralOutputParserTest, ReasoningExtractedFromTokenStream) {
    OutputParser parser(*devstralTokenizer, OutputParserSettings{"", "devstral"}, EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
    const std::string input = "[THINK]Let me think about this carefully before answering.[/THINK]The answer is 4.";
    const auto tensor = devstralTokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> tokens(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    for (const bool userWantsSpecialTokens : {false, true}) {
        const ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, parser, tokens, false, userWantsSpecialTokens);
        EXPECT_EQ(parsedOutput.reasoning, "Let me think about this carefully before answering.") << userWantsSpecialTokens;
        EXPECT_EQ(parsedOutput.content, "The answer is 4.") << userWantsSpecialTokens;
    }
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithSingleToolCall) {
    std::string input = "[TOOL_CALLS]example_tool[ARGS]{\"arg1\":\"value1 with new line \\n and \"quote\" and slash \\ \",\"arg2\":42}</s>";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1 with new line \\n and \"quote\" and slash \\ \",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithSingleToolCall_MissingEndTag) {
    std::string testInput = "Reasoning before tool call [TOOL_CALLS] example_tool [ARGS]{\"arg1\":\"value1\",\"arg2\":42}";
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "Reasoning before tool call ");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithSingleToolCall_EmptyArguments) {
    std::string testInput = "Reasoning before tool call [TOOL_CALLS]example_tool[ARGS]</s>";
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "Reasoning before tool call ");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithContentAndNoToolCalls) {
    std::string input = "This is a regular model response without tool calls.";
    auto generatedTensor = devstralTokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "This is a regular model response without tool calls.");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithContentAndSingleToolCall) {
    std::string testInput = "Reasoning before tool call [TOOL_CALLS]example_tool[ARGS]{\"arg1\":\"value1\",\"arg2\":42}</s>";
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "Reasoning before tool call ");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithInvalidOrder) {
    std::string testInput = "Reasoning before tool call [ARGS]example_tool[TOOL_CALLS]{\"arg1\":\"value1\",\"arg2\":42}</s>";
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    // [ARGS] appears before [TOOL_CALLS] (invalid order): [TOOL_CALLS] is consumed by OutputParser;
    // [ARGS] is not a recognised start tag so it stays in content; chars after [TOOL_CALLS] are
    // flushed as content when the devstral parser gives up waiting for [ARGS].
    EXPECT_EQ(parsedOutput.content, "Reasoning before tool call [ARGS]example_tool{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithMissingArgsTag) {
    std::string input = "Some content [TOOL_CALLS]example_tool{\"arg1\":\"value1\",\"arg2\":42}</s>";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    // Same expected content as tokenizer does not add special tokens
    EXPECT_EQ(parsedOutput.content, "Some content example_tool{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithArrayArguments) {
    std::string input = "[TOOL_CALLS]example_tool[ARGS]{\"filepath\":\"/var/log/db.log\",\"status\":[\"completed\",\"failed\"],\"encoding\":\"utf-8\",\"processFunction\":\"processFunction\"}</s>";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"filepath\":\"/var/log/db.log\",\"status\":[\"completed\",\"failed\"],\"encoding\":\"utf-8\",\"processFunction\":\"processFunction\"}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParseToolCallOutputWithInvalidArguments) {
    std::string input = "[TOOL_CALLS]example_tool[ARGS]{ \"filepath\": \"/var/log/db.log\", \"status\": </s>";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{ \"filepath\": \"/var/log/db.log\", \"status\": ");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, HolisticStreaming) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        // Tool call phase
        // Starting first tool. Collecting chunk until full name is received. Don't return until then.
        {"Reasoning", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"Reasoning"}})"},
        {"example", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"example"}})"},
        {"[TOOL_CALLS]", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" get", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"_", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"weather", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" [ARGS]", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"get_weather"}}]}})"},
        {"{\"", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\""}}]}})"},
        {"city\":", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"city\":"}}]}})"},
        {" \"Paris", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \"Paris"}}]}})"},
        {" \"capital of ", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \"capital of "}}]}})"},
        {"art\\vine \\n", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"art\\vine \\n"}}]}})"},
        // Last chunk is added in the for loop below
    };
    ToolsSchemas_t tools_schemas = {
        {"get_weather", ToolSchemaWrapper{}}};
    for (auto lastFinishReason : {ov::genai::GenerationFinishReason::STOP, ov::genai::GenerationFinishReason::LENGTH}) {
        // Need to have new output parser per case to simulate separate request processing
        outputParserWithRegularToolParsing = std::make_unique<OutputParser>(*devstralTokenizer, ovms::test::detectedOutputParserSettings(*devstralTokenizer, "devstral", ""), tools_schemas, ovms::ModelGenerationContext{});
        auto chunkToDeltaVecCopy = chunkToDeltaVec;
        if (lastFinishReason == ov::genai::GenerationFinishReason::STOP) {
            chunkToDeltaVecCopy.push_back({"\"}", ov::genai::GenerationFinishReason::STOP, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]}})"});
        } else {
            chunkToDeltaVecCopy.push_back({"\"}", ov::genai::GenerationFinishReason::LENGTH, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]}})"});
        }
        int64_t chunkIteration = -1;
        for (const auto& [chunk, finishReason, expectedDelta] : chunkToDeltaVecCopy) {
            chunkIteration++;
            std::optional<ovms::Delta> doc = outputParserWithRegularToolParsing->parseChunk(chunk, {}, true, finishReason);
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
                    EXPECT_EQ(docStr, expected) << "Mismatch for chunk: [" << chunk << "] got [" << docStr << "] but expected [" << expected << "]" << chunkIteration;
                }
            } else if (expectedDelta.has_value()) {
                FAIL() << "Mismatch for chunk: [" << chunk << "] got nothing but expected [" << expectedDelta.value() << "]" << chunkIteration;
            } else if (doc.has_value()) {
                std::string docStr = ovms::test::deltaToJson(*doc);
                FAIL() << "Mismatch for chunk: [" << chunk << "] expected nothing but got [" << docStr << "]" << chunkIteration;
            } else {
                FAIL() << "Mismatch for chunk: [" << chunk << "] " << chunkIteration;
            }
        }
    }
}

TEST_F(DevstralOutputParserTest, EmptyArgumentsStreaming) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        // Tool call phase
        // Starting first tool. Collecting chunk until full name is received. Don't return until then.
        {"[TOOL_CALLS]", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"list", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"_", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"tools", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"[ARGS]", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"list_tools"}}]}})"},
        {"</s>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}})"},
    };
    ToolsSchemas_t tools_schemas = {
        {"list_tools", ToolSchemaWrapper{}}};

    int64_t chunkIteration = 0;
    for (const auto& [chunk, finishReason, expectedDelta] : chunkToDeltaVec) {
        chunkIteration++;
        std::optional<ovms::Delta> doc = outputParserWithRegularToolParsing->parseChunk(chunk, {}, true, finishReason);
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
                EXPECT_EQ(docStr, expected) << "Mismatch for chunk: [" << chunk << "] got [" << docStr << "] but expected [" << expected << "]" << chunkIteration;
            }
        } else if (expectedDelta.has_value()) {
            FAIL() << "Mismatch for chunk: [" << chunk << "] got nothing but expected [" << expectedDelta.value() << "]" << chunkIteration;
        } else if (doc.has_value()) {
            std::string docStr = ovms::test::deltaToJson(*doc);
            FAIL() << "Mismatch for chunk: [" << chunk << "] expected nothing but got [" << docStr << "]" << chunkIteration;
        } else {
            FAIL() << "Mismatch for chunk: [" << chunk << "] " << chunkIteration;
        }
    }
}

TEST_F(DevstralOutputParserTest, ToolCallsWithoutToolsInTheRequestStreaming) {
    std::vector<std::pair<std::string, std::optional<std::string>>> chunkToDeltaVec{
        // Tool parser is available, but tools are not in the request so every chunk is just a regular content
        {"[TOOL_CALLS]", "{\"delta\":{\"content\":\"[TOOL_CALLS]\"}}"},
        {"get_", "{\"delta\":{\"content\":\"get_\"}}"},
        {"weather", "{\"delta\":{\"content\":\"weather\"}}"},
        {"[ARGS]", "{\"delta\":{\"content\":\"[ARGS]\"}}"},
        {"{\"", "{\"delta\":{\"content\":\"{\\\"\"}}"},
        {"city\":", "{\"delta\":{\"content\":\"city\\\":\"}}"},
        {"\"Paris\"", "{\"delta\":{\"content\":\"\\\"Paris\\\"\"}}"},
        {"}", "{\"delta\":{\"content\":\"}\"}}"},
    };

    for (const auto& [chunk, expectedDelta] : chunkToDeltaVec) {
        // Second argument is false as we simulate the case where tools have not been provided in the request
        std::optional<ovms::Delta> doc = outputParserWithRegularToolParsing->parseChunk(chunk, {}, false, ov::genai::GenerationFinishReason::NONE);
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

TEST_F(DevstralOutputParserTest, ParallelToolCallsStreamingWithSplitTagsAndEmptyArguments) {
    for (auto finishReason : {ov::genai::GenerationFinishReason::STOP, ov::genai::GenerationFinishReason::LENGTH}) {
        for (const std::string& lastArguments : {std::string{}, std::string{"{\"city\":\"London\"}"}}) {
            outputParserWithRegularToolParsing->resetStreamingState();
            std::vector<ToolCall> toolCalls;
            std::string content;
            auto collectDelta = [&](const std::optional<Delta>& delta) {
                if (!delta.has_value())
                    return;
                if (const auto* contentDelta = std::get_if<ContentDelta>(&*delta)) {
                    content += contentDelta->text;
                } else if (const auto* toolDelta = std::get_if<ToolCallDelta>(&*delta)) {
                    ASSERT_GE(toolDelta->index, 0);
                    const auto index = static_cast<size_t>(toolDelta->index);
                    if (index >= toolCalls.size())
                        toolCalls.resize(index + 1);
                    if (toolDelta->name)
                        toolCalls[index].name = *toolDelta->name;
                    if (toolDelta->id)
                        toolCalls[index].id = *toolDelta->id;
                    toolCalls[index].arguments += toolDelta->arguments;
                }
            };
            const std::vector<std::string> chunks{
                "[TOOL_CALLS]first[ARGS]",
                "{\"city\":\"Paris\"}[TO",
                "OL_",
                "CALLS]",
                "empty[ARGS]",
                "[TOOL",
                "_CALLS]",
                "last[ARGS]",
                lastArguments};
            for (const auto& chunk : chunks) {
                collectDelta(outputParserWithRegularToolParsing->parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE));
            }
            collectDelta(outputParserWithRegularToolParsing->parseChunk("", {}, true, finishReason));
            EXPECT_TRUE(content.empty());
            ASSERT_EQ(toolCalls.size(), 3);
            EXPECT_EQ(toolCalls[0].name, "first");
            EXPECT_EQ(toolCalls[0].arguments, "{\"city\":\"Paris\"}");
            EXPECT_EQ(toolCalls[1].name, "empty");
            EXPECT_EQ(toolCalls[1].arguments, "{}");
            EXPECT_EQ(toolCalls[2].name, "last");
            EXPECT_EQ(toolCalls[2].arguments, lastArguments.empty() ? "{}" : lastArguments);
            for (const auto& toolCall : toolCalls)
                EXPECT_FALSE(toolCall.id.empty());
            EXPECT_NE(toolCalls[0].id, toolCalls[1].id);
            EXPECT_NE(toolCalls[1].id, toolCalls[2].id);
            EXPECT_NE(toolCalls[0].id, toolCalls[2].id);
        }
    }
}

TEST_F(DevstralOutputParserTest, ParallelToolCallsWithBoundaryAfterArgsTag) {
    for (auto finishReason : {ov::genai::GenerationFinishReason::NONE, ov::genai::GenerationFinishReason::STOP, ov::genai::GenerationFinishReason::LENGTH}) {
        DevstralToolParser parser(*devstralTokenizer, EMPTY_TOOLS_SCHEMA, std::nullopt, ModelGenerationContext{});
        auto delta = parser.parseChunk("[TOOL_CALLS]first[ARGS]", {}, ov::genai::GenerationFinishReason::NONE);
        ASSERT_TRUE(delta.has_value());
        const auto* toolDelta = std::get_if<ToolCallDelta>(&*delta);
        ASSERT_NE(toolDelta, nullptr);
        EXPECT_EQ(toolDelta->index, 0);
        EXPECT_EQ(toolDelta->name, "first");
        EXPECT_TRUE(toolDelta->id.has_value());
        EXPECT_TRUE(toolDelta->arguments.empty());

        delta = parser.parseChunk("{}[TOOL_CALLS]", {}, ov::genai::GenerationFinishReason::NONE);
        ASSERT_TRUE(delta.has_value());
        toolDelta = std::get_if<ToolCallDelta>(&*delta);
        ASSERT_NE(toolDelta, nullptr);
        EXPECT_EQ(toolDelta->index, 0);
        EXPECT_EQ(toolDelta->arguments, "{}");

        delta = parser.parseChunk("second[ARGS]{}[TOOL_CALLS]third[ARGS]{}</s>", {}, finishReason);
        ASSERT_TRUE(delta.has_value());
        toolDelta = std::get_if<ToolCallDelta>(&*delta);
        ASSERT_NE(toolDelta, nullptr);
        EXPECT_EQ(toolDelta->index, 1);
        EXPECT_EQ(toolDelta->name, "second");
        ASSERT_TRUE(toolDelta->id.has_value());
        EXPECT_FALSE(toolDelta->id->empty());
        EXPECT_EQ(toolDelta->arguments, "{}");
        const std::string secondId = *toolDelta->id;

        delta = parser.parseChunk("", {}, finishReason);
        ASSERT_TRUE(delta.has_value());
        toolDelta = std::get_if<ToolCallDelta>(&*delta);
        ASSERT_NE(toolDelta, nullptr);
        EXPECT_EQ(toolDelta->index, 2);
        EXPECT_EQ(toolDelta->name, "third");
        ASSERT_TRUE(toolDelta->id.has_value());
        EXPECT_FALSE(toolDelta->id->empty());
        EXPECT_NE(*toolDelta->id, secondId);
        EXPECT_EQ(toolDelta->arguments, "{}");
        EXPECT_FALSE(parser.parseChunk("", {}, finishReason).has_value());
    }
}

TEST_F(DevstralOutputParserTest, FinalStopFlushesArgumentsAfterParallelCallBoundary) {
    DevstralToolParser parser(*devstralTokenizer, EMPTY_TOOLS_SCHEMA, std::nullopt, ModelGenerationContext{});
    auto delta = parser.parseChunk("[TOOL_CALLS]first[ARGS]", {}, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(delta.has_value());
    const auto* toolDelta = std::get_if<ToolCallDelta>(&*delta);
    ASSERT_NE(toolDelta, nullptr);
    EXPECT_EQ(toolDelta->name, "first");
    EXPECT_TRUE(toolDelta->arguments.empty());

    delta = parser.parseChunk("{}[TOOL_CALLS]last[ARGS]{}", {}, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(delta.has_value());
    toolDelta = std::get_if<ToolCallDelta>(&*delta);
    ASSERT_NE(toolDelta, nullptr);
    EXPECT_EQ(toolDelta->index, 0);
    EXPECT_EQ(toolDelta->arguments, "{}");

    delta = parser.parseChunk("", {}, ov::genai::GenerationFinishReason::STOP);
    ASSERT_TRUE(delta.has_value());
    toolDelta = std::get_if<ToolCallDelta>(&*delta);
    ASSERT_NE(toolDelta, nullptr);
    EXPECT_EQ(toolDelta->index, 1);
    EXPECT_EQ(toolDelta->name, "last");
    ASSERT_TRUE(toolDelta->id.has_value());
    EXPECT_FALSE(toolDelta->id->empty());
    EXPECT_EQ(toolDelta->arguments, "{}");
}

static ParsedOutput streamChunks(OutputParser& parser, const std::vector<std::string>& chunks, ov::genai::GenerationFinishReason finishReason) {
    parser.resetStreamingState();
    ParsedOutput result;
    std::vector<ToolCall> toolCalls;
    auto collectDelta = [&](const std::optional<Delta>& delta) {
        if (!delta.has_value())
            return;
        if (const auto* contentDelta = std::get_if<ContentDelta>(&*delta)) {
            result.content += contentDelta->text;
        } else if (const auto* reasoningDelta = std::get_if<ReasoningDelta>(&*delta)) {
            result.reasoning += reasoningDelta->text;
        } else if (const auto* toolDelta = std::get_if<ToolCallDelta>(&*delta)) {
            ASSERT_GE(toolDelta->index, 0);
            const auto index = static_cast<size_t>(toolDelta->index);
            if (index >= toolCalls.size())
                toolCalls.resize(index + 1);
            if (toolDelta->name)
                toolCalls[index].name = *toolDelta->name;
            if (toolDelta->id)
                toolCalls[index].id = *toolDelta->id;
            toolCalls[index].arguments += toolDelta->arguments;
        }
    };
    for (const auto& chunk : chunks) {
        collectDelta(parser.parseChunk(chunk, {}, true, ov::genai::GenerationFinishReason::NONE));
    }
    collectDelta(parser.parseChunk("", {}, true, finishReason));
    result.toolCalls = std::move(toolCalls);
    return result;
}

TEST_F(DevstralOutputParserTest, StreamingReasoningWithToolCallAndContent) {
    const std::vector<std::string> chunks{
        "[THINK]Let me",
        " check the",
        " weather [/TH",
        "INK]",
        "Checking ",
        "now. ",
        "[TOOL_CALLS]",
        "get_",
        "weather",
        "[ARGS]",
        "{\"city\":",
        " \"Paris\"}",
        "</s>"};

    ParsedOutput parsedOutput = streamChunks(*outputParserWithRegularToolParsing, chunks, ov::genai::GenerationFinishReason::STOP);
    EXPECT_EQ(parsedOutput.reasoning, "Let me check the weather ");
    EXPECT_EQ(parsedOutput.content, "Checking now. ");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"city\": \"Paris\"}");
    EXPECT_FALSE(parsedOutput.toolCalls[0].id.empty());
}

TEST_F(DevstralOutputParserTest, StreamingReasoningWithOnlyToolCall) {
    const std::vector<std::string> chunks{
        "[THINK]",
        "I need",
        " a tool",
        "[/THINK]",
        "[TOOL_CALLS]",
        "get_weather",
        "[ARGS]",
        "{\"city\":\"Paris\"}",
        "</s>"};
    ParsedOutput parsedOutput = streamChunks(*outputParserWithRegularToolParsing, chunks, ov::genai::GenerationFinishReason::STOP);
    EXPECT_EQ(parsedOutput.reasoning, "I need a tool");
    EXPECT_EQ(parsedOutput.content, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"city\":\"Paris\"}");
    EXPECT_FALSE(parsedOutput.toolCalls[0].id.empty());
}

TEST_F(DevstralOutputParserTest, StreamingReasoningWithParallelToolCalls) {
    const std::vector<std::string> chunks{
        "[THINK]",
        "Two tools",
        " needed",
        "[/THINK]",
        "[TOOL_CALLS]",
        "get_weather",
        "[ARGS]",
        "{\"city\":",
        "\"Paris\"}",
        "[TOOL_CALLS]",
        "check_news",
        "[ARGS]",
        "{\"topic\":",
        "\"Paris\"}",
        "</s>"};
    ParsedOutput parsedOutput = streamChunks(*outputParserWithRegularToolParsing, chunks, ov::genai::GenerationFinishReason::STOP);
    EXPECT_EQ(parsedOutput.reasoning, "Two tools needed");
    EXPECT_EQ(parsedOutput.content, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 2);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"city\":\"Paris\"}");
    EXPECT_EQ(parsedOutput.toolCalls[1].name, "check_news");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"topic\":\"Paris\"}");
    EXPECT_FALSE(parsedOutput.toolCalls[0].id.empty());
    EXPECT_FALSE(parsedOutput.toolCalls[1].id.empty());
    EXPECT_NE(parsedOutput.toolCalls[0].id, parsedOutput.toolCalls[1].id);
}

TEST_F(DevstralOutputParserTest, StreamingReasoningWithOnlyContent) {
    const std::vector<std::string> chunks{
        "[THINK]",
        "Simple",
        " question",
        "[/THINK]",
        "The answer",
        " is 4."};
    ParsedOutput parsedOutput = streamChunks(*outputParserWithRegularToolParsing, chunks, ov::genai::GenerationFinishReason::STOP);
    EXPECT_EQ(parsedOutput.reasoning, "Simple question");
    EXPECT_EQ(parsedOutput.content, "The answer is 4.");
    EXPECT_EQ(parsedOutput.toolCalls.size(), 0);
}

TEST_F(DevstralOutputParserTest, ParallelToolCalls) {
    std::string input = "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]search_flights[ARGS]{\"from\":\"Gdańsk\",\"to\":\"Paris\", \"date\":\"2026-11-03\"}[TOOL_CALLS]check_news[ARGS]{\"topic\":\"Paris\"}";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 3);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"city\":\"Paris\"}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
    EXPECT_EQ(parsedOutput.toolCalls[1].name, "search_flights");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"from\":\"Gdańsk\",\"to\":\"Paris\",\"date\":\"2026-11-03\"}");
    EXPECT_EQ(parsedOutput.toolCalls[1].id.empty(), false);
    EXPECT_EQ(parsedOutput.toolCalls[2].name, "check_news");
    EXPECT_EQ(parsedOutput.toolCalls[2].arguments, "{\"topic\":\"Paris\"}");
    EXPECT_EQ(parsedOutput.toolCalls[2].id.empty(), false);
}

TEST_F(DevstralOutputParserTest, ParallelToolCallsWithContent) {
    std::string input = "Content before tool calls [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]search_flights[ARGS]{\"from\":\"Gdańsk\",\"to\":\"Paris\", \"date\":\"2026-11-03\"}[TOOL_CALLS]check_news[ARGS]{\"topic\":\"Paris\"}";
    std::string testInput = input;
    auto generatedTensor = devstralTokenizer->encode(testInput, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*devstralTokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "Content before tool calls ");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 3);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"city\":\"Paris\"}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
    EXPECT_EQ(parsedOutput.toolCalls[1].name, "search_flights");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"from\":\"Gdańsk\",\"to\":\"Paris\",\"date\":\"2026-11-03\"}");
    EXPECT_EQ(parsedOutput.toolCalls[1].id.empty(), false);
    EXPECT_EQ(parsedOutput.toolCalls[2].name, "check_news");
    EXPECT_EQ(parsedOutput.toolCalls[2].arguments, "{\"topic\":\"Paris\"}");
    EXPECT_EQ(parsedOutput.toolCalls[2].id.empty(), false);
}
