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

#include "../../../llm/io_processing/base_output_parser.hpp"
#include "../../../llm/io_processing/output_parser.hpp"
#include "output_parser_test_utils.hpp"
#include "../../platform_utils.hpp"

using namespace ovms;

#ifdef _WIN32
const std::string tokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\Llama-3.1-8B-Instruct-FastDraft-150M-int8-ov";
#else
// Hardcoded for usage in docker container
const std::string tokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/Llama-3.1-8B-Instruct-FastDraft-150M-int8-ov";
#endif

static const ovms::ToolsSchemas_t EMPTY_TOOLS_SCHEMA = {};  // not used for llama3
static std::unique_ptr<ov::genai::Tokenizer> llama3Tokenizer;

// Id of the <|python_tag|> which is a special token used to indicate the start of a tool calls
constexpr int64_t botTokenId = 128010;

class Llama3OutputParserTest : public ::testing::Test {
protected:
    std::unique_ptr<OutputParser> outputParserWithRegularToolParsing;

    static void SetUpTestSuite() {
        try {
            llama3Tokenizer = std::make_unique<ov::genai::Tokenizer>(tokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize llama3 tokenizer: " << e.what();
        } catch (...) {
            FAIL() << "Failed to initialize llama3 tokenizer due to unknown error.";
        }
    }

    static void TearDownTestSuite() {
        llama3Tokenizer.reset();
    }

    void SetUp() override {
        outputParserWithRegularToolParsing = std::make_unique<OutputParser>(*llama3Tokenizer, "llama3", "", EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
    }
};

TEST_F(Llama3OutputParserTest, ParseToolCallOutputWithSingleToolCall) {
    std::string input = "{\"name\": \"example_tool\", \"parameters\": {\"arg1\": \"value1\", \"arg2\": 42}}";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    generatedTokens.insert(generatedTokens.begin(), botTokenId);
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(Llama3OutputParserTest, ParseToolCallOutputNoToolsInTheRequest) {
    std::string input = "{\"name\": \"example_tool\", \"parameters\": {\"arg1\": \"value1\", \"arg2\": 42}}";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.content, input);
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
}
TEST_F(Llama3OutputParserTest, ParseRegularJsonOutputToolsInTheRequest) {
    std::string input = "{\"name\": \"Jane Doe\", \"location\": \"unknown\"}";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
}

// Tool parser is available, but there are no tools in the request, so all output should be treated as content
TEST_F(Llama3OutputParserTest, ParseRegularJsonOutputNoToolsInTheRequest) {
    std::string input = "{\"name\": \"Jane Doe\", \"location\": \"unknown\"}";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, false, true);
    EXPECT_EQ(parsedOutput.content, input);
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Llama3OutputParserTest, ParseToolCallOutputWithThreeToolCalls) {
    std::string input = "{\"name\": \"example_tool\", \"parameters\": {\"arg1\": \"value1\", \"arg2\": 42}};"
                        "{\"name\": \"another_tool\", \"parameters\": {\"param1\": \"data\", \"param2\": true}};"
                        "{\"name\": \"third_tool\", \"parameters\": {\"key\": \"value\"}}";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 3);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
    auto firstToolCallId = parsedOutput.toolCalls[0].id;
    EXPECT_EQ(parsedOutput.toolCalls[1].name, "another_tool");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, "{\"param1\":\"data\",\"param2\":true}");
    EXPECT_EQ(parsedOutput.toolCalls[1].id.empty(), false);
    auto secondToolCallId = parsedOutput.toolCalls[1].id;
    EXPECT_NE(firstToolCallId, secondToolCallId);
    EXPECT_EQ(parsedOutput.toolCalls[2].name, "third_tool");
    EXPECT_EQ(parsedOutput.toolCalls[2].arguments, "{\"key\":\"value\"}");
    EXPECT_EQ(parsedOutput.toolCalls[2].id.empty(), false);
    auto thirdToolCallId = parsedOutput.toolCalls[2].id;
    EXPECT_NE(firstToolCallId, thirdToolCallId);
    EXPECT_NE(secondToolCallId, thirdToolCallId);
}

TEST_F(Llama3OutputParserTest, ParseToolCallOutputWithSemicolonInArguments) {
    const std::vector<std::string> argumentsVec{
        R"({"query":"SELECT 1; SELECT 2;"})",
        R"({"code":"for (;;) { run(); }"})",
        R"({"code":"}};{"})",
        R"({"code":"print(\"a;b\"); // C:\\"})",
        R"({"style":{"css":"a { color: red; }"},"lines":["x;","y;"]})",
    };
    for (const auto& arguments : argumentsVec) {
        SCOPED_TRACE(arguments);
        std::string toolCall = "{\"name\": \"example_tool\", \"parameters\": " + arguments + "}";
        std::string input = toolCall + ";" + toolCall;
        auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
        std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
        generatedTokens.insert(generatedTokens.begin(), botTokenId);
        ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
        EXPECT_EQ(parsedOutput.content, "");
        ASSERT_EQ(parsedOutput.toolCalls.size(), 2);
        for (const auto& parsedToolCall : parsedOutput.toolCalls) {
            EXPECT_EQ(parsedToolCall.name, "example_tool");
            EXPECT_EQ(parsedToolCall.arguments, arguments);
        }
    }
}

TEST_F(Llama3OutputParserTest, ParseToolCallOutputWithContentAndNoToolCalls) {
    std::string input = "This is a regular model response without tool calls.";
    auto generatedTensor = llama3Tokenizer->encode(input, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedTokens(generatedTensor.data<int64_t>(), generatedTensor.data<int64_t>() + generatedTensor.get_size());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, true);
    EXPECT_EQ(parsedOutput.content, "This is a regular model response without tool calls.");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 0);
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Llama3OutputParserTest, ParseToolCallOutputWithContentAndSingleToolCall) {
    std::string content = "This is a content part and next will be a tool call.";
    std::string toolCall = "{\"name\": \"example_tool\", \"parameters\": {\"arg1\": \"value1\", \"arg2\": 42}}";
    auto generatedContentTensor = llama3Tokenizer->encode(content, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedContentTokens(generatedContentTensor.data<int64_t>(), generatedContentTensor.data<int64_t>() + generatedContentTensor.get_size());
    auto generatedToolCallTensor = llama3Tokenizer->encode(toolCall, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> generatedToolCallTokens(generatedToolCallTensor.data<int64_t>(), generatedToolCallTensor.data<int64_t>() + generatedToolCallTensor.get_size());
    std::vector<int64_t> generatedTokens;
    generatedTokens.insert(generatedTokens.end(), generatedContentTokens.begin(), generatedContentTokens.end());
    generatedTokens.insert(generatedTokens.end(), botTokenId);
    generatedTokens.insert(generatedTokens.end(), generatedToolCallTokens.begin(), generatedToolCallTokens.end());
    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*llama3Tokenizer, *outputParserWithRegularToolParsing, generatedTokens, true, false);
    EXPECT_EQ(parsedOutput.content, "This is a content part and next will be a tool call.");
    EXPECT_EQ(parsedOutput.reasoning, "");
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "example_tool");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{\"arg1\":\"value1\",\"arg2\":42}");
    EXPECT_EQ(parsedOutput.toolCalls[0].id.empty(), false);
}

TEST_F(Llama3OutputParserTest, HolisticStreaming) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        // Tool call phase
        // Starting first tool. Collecting chunk until full name is received. Don't return until then.
        {"<|python_tag|>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\":", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" \"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"get", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"_h", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"umidity", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\",", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" \"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"parameters", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\":", ov::genai::GenerationFinishReason::NONE, "{\"delta\":{\"tool_calls\":[{\"id\":\"XXXXXXXXX\",\"type\":\"function\",\"index\":0,\"function\":{\"name\":\"get_humidity\"}}]}}"},
        {" {\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"location", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\""}}]}})"},
        {"\":", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"location"}}]}})"},
        {" \"", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\":"}}]}})"},
        {"Paris", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \""}}]}})"},
        {"\"}}", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"Paris"}}]}})"},
        {";", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]}})"},
        {" {\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\":", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" \"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"get", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"_temperature", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\",", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" \"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"parameters", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"\":", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":1,"function":{"name":"get_temperature"}}]}})"},
        {" {\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"location", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\""}}]}})"},
        {"\":", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":"location"}}]}})"},
        {" \"", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\":"}}]}})"},
        // Last chunk is added in the for loop below
    };

    for (auto lastFinishReason : {ov::genai::GenerationFinishReason::NONE, ov::genai::GenerationFinishReason::STOP, ov::genai::GenerationFinishReason::LENGTH}) {
        // Need to have new output parser per case to simulate separate request processing
        outputParserWithRegularToolParsing = std::make_unique<OutputParser>(*llama3Tokenizer, "llama3", "", EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
        auto chunkToDeltaVecCopy = chunkToDeltaVec;
        if (lastFinishReason == ov::genai::GenerationFinishReason::NONE) {
            chunkToDeltaVecCopy.push_back({"Paris\"}}", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":" \""}}]}})"});
        } else if (lastFinishReason == ov::genai::GenerationFinishReason::STOP) {
            chunkToDeltaVecCopy.push_back({"Paris\"}}", ov::genai::GenerationFinishReason::STOP, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":" \"Paris\"}"}}]}})"});
        } else {
            chunkToDeltaVecCopy.push_back({"Par", ov::genai::GenerationFinishReason::LENGTH, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":" \"Par"}}]}})"});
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

// Positive test for streaming tool calls with complex arguments containing special characters
TEST_F(Llama3OutputParserTest, StreamingToolWithComplexArguments) {
    std::vector<std::tuple<std::string, std::optional<std::string>>> chunkToDeltaVec{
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
    };

    auto outputParser = std::make_unique<OutputParser>(*llama3Tokenizer, "llama3", "", EMPTY_TOOLS_SCHEMA, ovms::ModelGenerationContext{});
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

// The separator may share a chunk with the end of one tool call, the start of the next one, or both
TEST_F(Llama3OutputParserTest, StreamingSemicolonInArgumentsAndBetweenToolCalls) {
    const std::vector<std::vector<std::string>> separatorChunksVec{
        {"\"}}", ";", "{\""},
        {"\"}", "}", ";", "{\""},
        {"\"}", "};", "{\""},
        {"\"}};", " {\""},
        {"\"}}", " ; {\""},
        {"\"}};{\""},
    };
    const std::string expectedArguments = R"({"query": "SELECT 1; SELECT \"};\";"})";
    for (const auto& separatorChunks : separatorChunksVec) {
        SCOPED_TRACE(::testing::PrintToString(separatorChunks));
        const std::vector<std::string> bodyChunks{"name", "\":", " \"", "run_sql", "\",", " \"", "parameters", "\":",
            " {\"", "query", "\":", " \"", "SELECT 1", ";", " SELECT ", "\\", "\"};", "\\\"", ";"};
        std::vector<std::string> chunks{"{\""};
        chunks.insert(chunks.end(), bodyChunks.begin(), bodyChunks.end());
        chunks.insert(chunks.end(), separatorChunks.begin(), separatorChunks.end());
        chunks.insert(chunks.end(), bodyChunks.begin(), bodyChunks.end());
        chunks.push_back("\"}}");

        outputParserWithRegularToolParsing->resetStreamingState();
        std::vector<std::string> names(2);
        std::vector<std::string> arguments(2);
        auto parse = [&](const std::string& chunk, ov::genai::GenerationFinishReason finishReason) {
            auto delta = outputParserWithRegularToolParsing->parseChunk(chunk, {}, true, finishReason);
            if (!delta.has_value()) {
                return;
            }
            const auto* toolCallDelta = std::get_if<ToolCallDelta>(&*delta);
            ASSERT_NE(toolCallDelta, nullptr);
            ASSERT_GE(toolCallDelta->index, 0);
            ASSERT_LT(toolCallDelta->index, 2);
            names[toolCallDelta->index] += toolCallDelta->name.value_or("");
            arguments[toolCallDelta->index] += toolCallDelta->arguments;
        };
        for (const auto& chunk : chunks) {
            ASSERT_NO_THROW(parse(chunk, ov::genai::GenerationFinishReason::NONE)) << "chunk: " << chunk;
        }
        ASSERT_NO_THROW(parse("", ov::genai::GenerationFinishReason::STOP));
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(names[i], "run_sql");
            EXPECT_EQ(arguments[i], expectedArguments);
        }
    }
}

TEST_F(Llama3OutputParserTest, ToolCallsWithoutToolsInTheRequestStreaming) {
    std::vector<std::pair<std::string, std::optional<std::string>>> chunkToDeltaVec{
        // Tool parser is available, but tools are not in the request so every chunk is just a regular content
        {"<|python_tag|>", "{\"delta\":{\"content\":\"<|python_tag|>\"}}"},
        {"{\"", "{\"delta\":{\"content\":\"{\\\"\"}}"},
        {"name", "{\"delta\":{\"content\":\"name\"}}"},
        {"\":", "{\"delta\":{\"content\":\"\\\":\"}}"},
        {" \"", "{\"delta\":{\"content\":\" \\\"\"}}"},
        {"super", "{\"delta\":{\"content\":\"super\"}}"},
        {"_tool", "{\"delta\":{\"content\":\"_tool\"}}"},
        {"_number", "{\"delta\":{\"content\":\"_number\"}}"},
        {"_two", "{\"delta\":{\"content\":\"_two\"}}"},
        {"\",", "{\"delta\":{\"content\":\"\\\",\"}}"},
        {" \"", "{\"delta\":{\"content\":\" \\\"\"}}"},
        {"arguments", "{\"delta\":{\"content\":\"arguments\"}}"},
        {"\":", "{\"delta\":{\"content\":\"\\\":\"}}"},
        {" {", "{\"delta\":{\"content\":\" {\"}}"},
        {"\"", "{\"delta\":{\"content\":\"\\\"\"}}"},
        {"arg1", "{\"delta\":{\"content\":\"arg1\"}}"},
        {"\": ", "{\"delta\":{\"content\":\"\\\": \"}}"},
        {"\"", "{\"delta\":{\"content\":\"\\\"\"}}"},
        {"val{{{ue1", "{\"delta\":{\"content\":\"val{{{ue1\"}}"},
        {"\"", "{\"delta\":{\"content\":\"\\\"\"}}"},
        {"}", "{\"delta\":{\"content\":\"}\"}}"},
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
