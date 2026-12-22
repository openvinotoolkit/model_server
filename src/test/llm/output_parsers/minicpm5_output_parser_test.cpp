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
#include <string>
#include <vector>

#include "src/llm/io_processing/base_output_parser.hpp"
#include "src/llm/io_processing/output_parser.hpp"
#include "src/llm/io_processing/minicpm5/minicpm5_tool_parser.hpp"
#include "src/llm/io_processing/minicpm5/minicpm5_reasoning_parser.hpp"
#include "src/test/platform_utils.hpp"
#include "src/test/llm/output_parsers/output_parser_test_utils.hpp"

using namespace ovms;

#ifdef _WIN32
const std::string minicpm5TokenizerPath = getWindowsRepoRootPath() + "\\src\\test\\llm_testing\\OpenVINO\\MiniCPM5-1B-int4-ov";
#else
const std::string minicpm5TokenizerPath = "/ovms/src/test/llm_testing/OpenVINO/MiniCPM5-1B-int4-ov";
#endif

using ovms::ParameterType;
using ovms::ToolsParameterTypeMap_t;

static std::unique_ptr<ov::genai::Tokenizer> minicpm5Tokenizer;

// Schemas used to drive type-aware parameter insertion
static std::map<std::string, std::string> minicpm5ToolSchemasInput = {
    {"get_weather", R"({"properties":{"city":{"type":"string"},"unit":{"type":"string"}},"required":["city"]})"},
    {"calculate", R"({"properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"]})"},
    {"search", R"({"properties":{"query":{"type":"string"}},"required":["query"]})"},
    {"get_stock", R"({"properties":{"ticker":{"type":"string"},"count":{"type":"integer"}},"required":["ticker"]})"},
    {"dummy", R"({"properties":{"config":{"type":"object"}},"required":["config"]})"},
    {"pwd", R"({"properties":{},"required":[]})"},
};

static std::vector<std::unique_ptr<rapidjson::Document>> minicpm5SchemaDocsStorage;

static ToolsSchemas_t convertToToolsSchemas(const std::map<std::string, std::string>& input) {
    ToolsSchemas_t result;
    minicpm5SchemaDocsStorage.clear();
    for (const auto& [name, schemaStr] : input) {
        auto schemaDoc = std::make_unique<rapidjson::Document>();
        if (schemaDoc->Parse(schemaStr.c_str()).HasParseError()) {
            throw std::runtime_error("Failed to parse schema for tool: " + name);
        }
        result[name] = {schemaDoc.get(), schemaStr};
        minicpm5SchemaDocsStorage.push_back(std::move(schemaDoc));
    }
    return result;
}

static ovms::ToolsSchemas_t minicpm5ToolsSchemas = convertToToolsSchemas(minicpm5ToolSchemasInput);

// Type map used when testing Minicpm5ToolParserImpl directly (without going through OutputParser)
static ToolsParameterTypeMap_t minicpm5TypeMap = {
    {"get_weather", {{"city", ParameterType::STRING}, {"unit", ParameterType::STRING}}},
    {"calculate", {{"a", ParameterType::NUMBER}, {"b", ParameterType::NUMBER}}},
    {"search", {{"query", ParameterType::STRING}}},
    {"get_stock", {{"ticker", ParameterType::STRING}, {"count", ParameterType::NUMBER}}},
    {"dummy", {{"config", ParameterType::OBJECT}}},
};

static std::string jsonValueToString(const rapidjson::Value& val) {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    val.Accept(writer);
    return buffer.GetString();
}

// ---- Test fixture ----

class Minicpm5OutputParserTest : public ::testing::Test {
protected:
    std::unique_ptr<OutputParser> outputParser;

    static void SetUpTestSuite() {
        try {
            minicpm5Tokenizer = std::make_unique<ov::genai::Tokenizer>(minicpm5TokenizerPath);
        } catch (const std::exception& e) {
            FAIL() << "Failed to initialize tokenizer: " << e.what();
        } catch (...) {
            FAIL() << "Failed to initialize tokenizer due to unknown error.";
        }
    }

    static void TearDownTestSuite() {
        minicpm5Tokenizer.reset();
    }

    void SetUp() override {
        outputParser = std::make_unique<OutputParser>(*minicpm5Tokenizer, ovms::test::detectedOutputParserSettings(*minicpm5Tokenizer, "minicpm5", "minicpm5"), minicpm5ToolsSchemas, ovms::ModelGenerationContext{});
    }

    std::vector<int64_t> encodeInput(const std::string& input) {
        if (input == "<think>") {
            return {int64_t{8}};  // <think> token ID in MiniCPM5
        }
        if (input == "</think>") {
            return {int64_t{9}};  // </think> token ID in MiniCPM5
        }
        auto generatedTensor = minicpm5Tokenizer->encode(input, ov::genai::add_special_tokens(true)).input_ids;
        return std::vector<int64_t>(
            generatedTensor.data<int64_t>(),
            generatedTensor.data<int64_t>() + generatedTensor.get_size());
    }

    ParsedOutput generateParsedOutput(const std::string& input) {
        auto generatedTokens = encodeInput(input);
        return ovms::test::parseWithStreamer(*minicpm5Tokenizer, *outputParser, generatedTokens, true, true);
    }

    void assertReasoningVec(const std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>>& chunkToDeltaVec) {
        for (const auto& [chunk, finishReason, expectedDelta] : chunkToDeltaVec) {
            std::vector<int64_t> tokens = {};
            if (chunk == "<think>") {
                tokens = {int64_t{8}};  // <think>
            } else if (chunk == "</think>") {
                tokens = {int64_t{9}};  // </think>
            } else {
                tokens = encodeInput(chunk);
            }
            std::optional<ovms::Delta> doc = outputParser->parseChunk(chunk, tokens, true, finishReason);
            if (!expectedDelta.has_value() && !doc.has_value()) {
                continue;  // Both are nullopt, OK
            }
            if (expectedDelta.has_value() && doc.has_value()) {
                std::string docStr = ovms::test::deltaToJson(*doc);
                EXPECT_EQ(docStr, expectedDelta.value()) << "Mismatch for chunk: " << chunk;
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

    void assertStreamingVec(const std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>>& chunkToDeltaVec) {
        for (const auto& [chunk, finishReason, expectedDelta] : chunkToDeltaVec) {
            auto tokens = encodeInput(chunk);
            std::optional<ovms::Delta> doc = outputParser->parseChunk(chunk, tokens, true, finishReason);
            if (!expectedDelta.has_value() && !doc.has_value()) {
                continue;  // Both are nullopt, OK
            }
            if (expectedDelta.has_value() && doc.has_value()) {
                std::string docStr = ovms::test::deltaToJson(*doc);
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
                    EXPECT_EQ(docStr, expected) << "Mismatch for chunk: " << chunk;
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
};

// ---- Unary parse tests ----

TEST_F(Minicpm5OutputParserTest, ParseSingleFunctionCallTwoParams) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Beijing</param><param name="unit">celsius</param></function>)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"city":"Beijing","unit":"celsius"})");
    EXPECT_FALSE(parsedOutput.toolCalls[0].id.empty());
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Minicpm5OutputParserTest, ParseMultipleFunctionCalls) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Tokyo</param></function>)"
        R"(<function name="search"><param name="query">OpenVINO</param></function>)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 2u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"city":"Tokyo"})");
    EXPECT_EQ(parsedOutput.toolCalls[1].name, "search");
    EXPECT_EQ(parsedOutput.toolCalls[1].arguments, R"({"query":"OpenVINO"})");
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Minicpm5OutputParserTest, ParseIntegerTypedParam) {
    const std::string input =
        R"(<function name="calculate"><param name="a">7</param><param name="b">3</param></function>)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "calculate");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"a":7,"b":3})");
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
}

TEST_F(Minicpm5OutputParserTest, ParseMixedStringAndIntegerParams) {
    const std::string input =
        R"(<function name="get_stock"><param name="ticker">INTC</param><param name="count">42</param></function>)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_stock");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"ticker":"INTC","count":42})");
    EXPECT_EQ(parsedOutput.content, "");
    EXPECT_EQ(parsedOutput.reasoning, "");
}

// In production, MiniCPM5's chat template appends <think> at the end of the
// prompt; the detected reasoning context is applied to set the parser
// into implicit reasoning mode. The model then outputs reasoning text directly
// without emitting <think>, and terminates with </think>.
// We simulate that here via setImplicitReasoningStart(true).
TEST_F(Minicpm5OutputParserTest, ParseReasoningWithoutStartingTag) {
    auto scopedParser = std::make_unique<OutputParser>(*minicpm5Tokenizer, ovms::test::detectedOutputParserSettings(*minicpm5Tokenizer, "minicpm5", "minicpm5"), minicpm5ToolsSchemas, ovms::ModelGenerationContext{});
    const std::string prompt = "Some text\n<|im_start|>assistant\n<think>";
    const auto context = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("minicpm5"), prompt);
    EXPECT_TRUE(context.reasoning.implicitStart);
    scopedParser->setImplicitReasoningStart(context.reasoning.implicitStart);

    // Encode the reasoning text without BOS (in production these are generated
    // tokens, not prompt tokens — the model never emits <think> itself).
    auto encode = [](ov::genai::Tokenizer& tok, const std::string& text) {
        auto tensor = tok.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    };
    std::vector<int64_t> generatedTokens = encode(*minicpm5Tokenizer, "This is my internal reasoning about what to call.");
    generatedTokens.push_back(9);  // </think>

    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*minicpm5Tokenizer, *scopedParser, generatedTokens, true, true);

    EXPECT_EQ(parsedOutput.toolCalls.size(), 0u);
    EXPECT_NE(parsedOutput.reasoning.find("This is my internal reasoning about what to call."), std::string::npos);
    EXPECT_EQ(parsedOutput.content, "");
}

TEST_F(Minicpm5OutputParserTest, ParseWithThinkBlockHandledByReasoningParser) {
    constexpr int64_t thinkStartTokenId = 8;  // <think> token ID in MiniCPM5
    constexpr int64_t thinkEndTokenId = 9;    // </think> token ID in MiniCPM5

    auto outputParserWithReasoning =
        std::make_unique<OutputParser>(*minicpm5Tokenizer, ovms::test::detectedOutputParserSettings(*minicpm5Tokenizer, "minicpm5", "minicpm5"), minicpm5ToolsSchemas, ovms::ModelGenerationContext{});

    auto encode = [](ov::genai::Tokenizer& tok, const std::string& text) {
        auto tensor = tok.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    };

    std::vector<int64_t> generatedTokens;
    generatedTokens.push_back(thinkStartTokenId);
    auto reasoningTokens = encode(*minicpm5Tokenizer, "This is my internal reasoning about what to call.");
    generatedTokens.insert(generatedTokens.end(), reasoningTokens.begin(), reasoningTokens.end());
    generatedTokens.push_back(thinkEndTokenId);
    auto functionCallTokens = encode(*minicpm5Tokenizer, R"(<function name="search"><param name="query">Intel</param></function>)");
    generatedTokens.insert(generatedTokens.end(), functionCallTokens.begin(), functionCallTokens.end());

    ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*minicpm5Tokenizer, *outputParserWithReasoning, generatedTokens, true, true);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "search");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"query":"Intel"})");
    EXPECT_NE(parsedOutput.reasoning.find("internal reasoning"), std::string::npos);
    EXPECT_EQ(parsedOutput.content.find("<think>"), std::string::npos);
    EXPECT_EQ(parsedOutput.content, "");
}

TEST_F(Minicpm5OutputParserTest, RequiresSpecialTokens) {
    Minicpm5ToolParser toolParser(*minicpm5Tokenizer, minicpm5ToolsSchemas, ModelGenerationContext{});
    EXPECT_TRUE(toolParser.getParsingConfig().needsSpecialTokens);
    const auto settings = ovms::test::detectedOutputParserSettings(*minicpm5Tokenizer, "minicpm5", "minicpm5");
    Minicpm5ReasoningParser reasoningParser(*minicpm5Tokenizer, std::nullopt, ModelGenerationContext{}, settings);
    EXPECT_FALSE(reasoningParser.getParsingConfig().needsSpecialTokens);  // <think> is plain text in MiniCPM5
    EXPECT_NO_THROW({
        OutputParser parser(*minicpm5Tokenizer, settings, minicpm5ToolsSchemas, ModelGenerationContext{});
        (void)parser;
    });
}

TEST_F(Minicpm5OutputParserTest, ReasoningWithoutToolParser) {
    const auto settings = ovms::test::detectedOutputParserSettings(*minicpm5Tokenizer, "", "minicpm5");
    EXPECT_FALSE(settings.toolTagsAreSpecialTokens.has_value());
    EXPECT_FALSE(settings.reasoningTagsAreSpecialTokens.value_or(true));  // <think> is not special in MiniCPM5
    Minicpm5ReasoningParser reasoningParser(*minicpm5Tokenizer, std::nullopt, ModelGenerationContext{}, settings);
    EXPECT_FALSE(reasoningParser.getParsingConfig().needsSpecialTokens);

    static const ToolsSchemas_t noToolsSchemas{};
    OutputParser reasoningOnlyParser(*minicpm5Tokenizer, settings, noToolsSchemas, ModelGenerationContext{});
    auto encode = [](ov::genai::Tokenizer& tok, const std::string& text) {
        auto tensor = tok.encode(text, ov::genai::add_special_tokens(false)).input_ids;
        return std::vector<int64_t>(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    };
    std::vector<int64_t> tokens{8};  // <think>
    for (const auto& part : {encode(*minicpm5Tokenizer, "Thinking about it"), std::vector<int64_t>{9}, encode(*minicpm5Tokenizer, "The answer")}) {
        tokens.insert(tokens.end(), part.begin(), part.end());
    }
    for (const bool userWantsSpecialTokens : {false, true}) {
        ParsedOutput parsedOutput = ovms::test::parseWithStreamer(*minicpm5Tokenizer, reasoningOnlyParser, tokens, false, userWantsSpecialTokens);
        EXPECT_EQ(parsedOutput.reasoning, "Thinking about it") << userWantsSpecialTokens;
        EXPECT_EQ(parsedOutput.content, "The answer") << userWantsSpecialTokens;
        EXPECT_TRUE(parsedOutput.toolCalls.empty());
    }
}

TEST_F(Minicpm5OutputParserTest, ParseNoToolCalls) {
    const std::string input = "Sure, here is the answer to your question.";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    EXPECT_EQ(parsedOutput.toolCalls.size(), 0u);
    EXPECT_NE(parsedOutput.content.find("Sure"), std::string::npos);
}

TEST_F(Minicpm5OutputParserTest, ParseContentAroundToolCall) {
    const std::string input =
        "Let me check the weather. "
        R"(<function name="get_weather"><param name="city">Paris</param></function>)"
        " Done.";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"city":"Paris"})");
    EXPECT_EQ(parsedOutput.content.find("<function"), std::string::npos);
    EXPECT_EQ(parsedOutput.content.find("</function>"), std::string::npos);
    EXPECT_NE(parsedOutput.content, "Let me check the weather. Done.");
}

// =============================================================================
// Recovery when generation stops before the tool call's closing tags ever arrive
// (max_tokens truncation, or the model just omits them). Regression tests for
// Minicpm5ToolParserImpl::finalizeOnGenerationEnd().
// =============================================================================
TEST_F(Minicpm5OutputParserTest, ToolCallRecoveredWhenStoppedMidParameterValue) {
    const std::string input = R"(<function name="get_weather"><param name="city">Ber)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, R"({"city":"Ber"})");
}

TEST_F(Minicpm5OutputParserTest, ToolCallRecoveredWithoutDanglingParameterName) {
    // Stops mid parameter NAME -- that one incomplete parameter can't be recovered, but the
    // function name was already known, so the call itself is still recovered without it.
    const std::string input = R"(<function name="get_weather"><param name="ci)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls[0].name, "get_weather");
    EXPECT_EQ(parsedOutput.toolCalls[0].arguments, "{}");
}

TEST_F(Minicpm5OutputParserTest, ToolCallDroppedWhenStoppedBeforeFunctionName) {
    // Stops before the function name attribute even closes -- no usable data was ever captured.
    const std::string input = R"(<function name="get_wea)";
    ParsedOutput parsedOutput = generateParsedOutput(input);

    EXPECT_TRUE(parsedOutput.toolCalls.empty());
}

TEST_F(Minicpm5OutputParserTest, ParseCdataLiteralParameter) {
    const std::string input =
        R"(<function name="search"><param name="query"><![CDATA["code\n</param></function> &amp;]]]]><![CDATA[>"]]> )"
        R"(</param></function>)";
    ParsedOutput parsedOutput = generateParsedOutput(input);
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls.front().name, "search");
    EXPECT_EQ(parsedOutput.toolCalls.front().arguments, R"({"query":"\"code\\n</param></function> &amp;]]>\" "})");
    EXPECT_TRUE(parsedOutput.content.empty());
}

TEST_F(Minicpm5OutputParserTest, StreamingWithSplitCdataDelimiters) {
    const std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunks{
        {R"(<function name="search"><param name="query"><![C)", ov::genai::GenerationFinishReason::NONE,
            R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"search"}}]}})"},
        {"DATA[line1\n", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param> &amp;]", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"]", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param></function>", ov::genai::GenerationFinishReason::NONE,
            R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"query\":\"line1\\n</param> &amp;\"}"}}]}})"},
    };
    assertStreamingVec(chunks);
}

TEST_F(Minicpm5OutputParserTest, RecoverUnterminatedCdataParameter) {
    const std::string input = "<function name=\"search\"><param name=\"query\"><![CDATA[\n</param> &amp;\n";
    ParsedOutput parsedOutput = generateParsedOutput(input);
    ASSERT_EQ(parsedOutput.toolCalls.size(), 1u);
    EXPECT_EQ(parsedOutput.toolCalls.front().name, "search");
    EXPECT_EQ(parsedOutput.toolCalls.front().arguments, R"({"query":"\n</param> &amp;\n"})");
}

TEST(Minicpm5ToolParserImplTest, SingleCallNoContent) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Berlin</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, R"({"city":"Berlin"})");
    EXPECT_EQ(parser.getCurrentState(), Minicpm5ToolParserImpl::State::Content);
    EXPECT_FALSE(calls[0].id.empty());
}

TEST(Minicpm5ToolParserImplTest, StringParameterConversionMatchesMain) {
    const std::vector<std::pair<std::string, std::string>> valuesAndExpectedArguments = {
        {"1.10", R"({"query":"1.10"})"},
        {"[1, 2,   3]", R"({"query":"[1, 2,   3]"})"},
        {"{'a': 1}", R"({"query":"{'a': 1}"})"},
        {"\"quoted\"", R"({"query":"quoted"})"},
        {R"("line\nnext")", R"({"query":"line\nnext"})"},
        {R"("\u0041")", R"({"query":"A"})"},
        {R"("unterminated)", R"({"query":"\"unterminated"})"},
    };
    for (const auto& [value, expectedArguments] : valuesAndExpectedArguments) {
        const std::string input = R"(<function name="search"><param name="query">)" + value + R"(</param></function>)";
        auto content = input;
        Minicpm5ToolParserImpl parser(minicpm5TypeMap);
        auto callsOpt = parser.parseChunk(content);
        ASSERT_TRUE(callsOpt.has_value()) << input;
        auto& calls = callsOpt.value();
        ASSERT_EQ(calls.size(), 1u) << input;
        EXPECT_EQ(calls[0].arguments, expectedArguments) << input;
    }
}

TEST(Minicpm5ToolParserImplTest, SingleCallWithEmptyParam) {
    const std::string input =
        R"(<function name="dummy"><param name="config"></param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "dummy");
    EXPECT_EQ(calls[0].arguments, R"({"config":""})");
}

TEST(Minicpm5ToolParserImplTest, CdataPreservesStructuralTagsAndEntities) {
    const std::string value = "line1\n</param></function><function name=\"injected\"> &amp; <tag>";
    const std::string input = R"(<function name="search"><param name="query"><![CDATA[)" + value + R"(]]></param></function>)";
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto calls = parser.parseChunk(input);
    ASSERT_TRUE(calls.has_value());
    ASSERT_EQ(calls->size(), 1u);
    EXPECT_EQ(calls->front().name, "search");
    rapidjson::Document arguments;
    ASSERT_FALSE(arguments.Parse(calls->front().arguments.c_str()).HasParseError());
    ASSERT_TRUE(arguments.HasMember("query"));
    ASSERT_TRUE(arguments["query"].IsString());
    EXPECT_EQ(std::string(arguments["query"].GetString()), value);
}

TEST(Minicpm5ToolParserImplTest, SingleCallWithNoArgs) {
    const std::string input =
        R"(<function name="dummy"></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "dummy");
    EXPECT_EQ(calls[0].arguments, R"({})");
}

TEST(Minicpm5ToolParserImplTest, TwoCalls) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Rome</param></function>)"
        R"(<function name="calculate"><param name="a">10</param><param name="b">20</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, R"({"city":"Rome"})");
    EXPECT_EQ(calls[1].name, "calculate");
    EXPECT_EQ(calls[1].arguments, R"({"a":10,"b":20})");
}

TEST(Minicpm5ToolParserImplTest, ThinkBlockTreatedAsContent) {
    const std::string input =
        "<think>Reasoning here.</think>"
        R"(<function name="search"><param name="query">test</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "search");
    EXPECT_EQ(calls[0].arguments, R"({"query":"test"})");
}

TEST(Minicpm5ToolParserImplTest, IntegerParam) {
    const std::string input =
        R"(<function name="calculate"><param name="a">5</param><param name="b">15</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].arguments, R"({"a":5,"b":15})");
}

TEST(Minicpm5ToolParserImplTest, NoToolCalls) {
    const std::string input = "Just some content without any function calls.";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    EXPECT_FALSE(callsOpt.has_value());
    EXPECT_EQ(parser.getCurrentState(), Minicpm5ToolParserImpl::State::Content);
    EXPECT_EQ(parser.getLastProcessedPosition(), 0u);
}

TEST(Minicpm5ToolParserImplTest, NewlinesAroundParamValue) {
    const std::string input =
        "<function name=\"get_weather\"><param name=\"city\">\nBeijing\n</param></function>";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    EXPECT_EQ(callsOpt.value()[0].arguments, R"({"city":"Beijing"})");
}

static ToolCalls_t streamInFragments(const std::string& input, size_t fragmentSize,
    const ToolsParameterTypeMap_t& typeMap) {
    Minicpm5ToolParserImpl parser(typeMap);
    ToolCalls_t collected;
    for (size_t i = 0; i < input.size(); i += fragmentSize) {
        std::string chunk = input.substr(i, fragmentSize);
        auto callsOpt = parser.parseChunk(chunk);
        if (callsOpt.has_value()) {
            for (auto& c : callsOpt.value()) {
                collected.push_back(c);
            }
        }
    }
    return collected;
}

TEST(Minicpm5ToolParserImplStreamTest, CdataValuesAcrossChunkBoundaries) {
    const std::vector<std::pair<std::string, std::string>> parametersAndExpectedValues = {
        {"<![CDATA[]]>", ""},
        {"<![CDATA[line1\nline2 &amp; <tag>]]>", "line1\nline2 &amp; <tag>"},
        {R"(<![CDATA[</param></function><function name="injected"><param name="x">]]>)",
            R"(</param></function><function name="injected"><param name="x">)"},
        {"<![CDATA[<![CDATA[literal]]>", "<![CDATA[literal"},
        {"<![CDATA[before ]]]]><![CDATA[> after]]>", "before ]]> after"},
        {"<![CDATA[first]]><![CDATA[second]]>", "firstsecond"},
        {"prefix<![CDATA[<raw>&]]>suffix", "prefix<raw>&suffix"},
        {"\n<![CDATA[\n  padded\n]]>\n", "\n  padded\n"},
        {R"(<![CDATA["quoted"]]>)", "\"quoted\""},
        {R"(<![CDATA["hello\nworld"]]>)", R"("hello\nworld")"},
        {"<![CDATA[1.10]]>", "1.10"},
        {"<![CDATA[{'key': 1}]]>", "{'key': 1}"},
        {"literal]]>", "literal]]>"},
    };
    for (const auto& [parameter, expectedValue] : parametersAndExpectedValues) {
        SCOPED_TRACE(parameter);
        const std::string input = R"(<function name="search"><param name="query">)" + parameter + R"(</param></function>)";
        for (size_t fragmentSize = 1; fragmentSize <= input.size(); ++fragmentSize) {
            SCOPED_TRACE(fragmentSize);
            auto calls = streamInFragments(input, fragmentSize, minicpm5TypeMap);
            ASSERT_EQ(calls.size(), 1u);
            EXPECT_EQ(calls.front().name, "search");
            rapidjson::Document arguments;
            ASSERT_FALSE(arguments.Parse(calls.front().arguments.c_str()).HasParseError());
            ASSERT_TRUE(arguments.HasMember("query"));
            ASSERT_TRUE(arguments["query"].IsString());
            EXPECT_EQ(std::string(arguments["query"].GetString(), arguments["query"].GetStringLength()), expectedValue);
        }
        for (size_t splitPosition = 1; splitPosition < input.size(); ++splitPosition) {
            SCOPED_TRACE(splitPosition);
            Minicpm5ToolParserImpl parser(minicpm5TypeMap);
            EXPECT_FALSE(parser.parseChunk(input.substr(0, splitPosition)).has_value());
            auto calls = parser.parseChunk(input.substr(splitPosition));
            ASSERT_TRUE(calls.has_value());
            ASSERT_EQ(calls->size(), 1u);
            rapidjson::Document arguments;
            ASSERT_FALSE(arguments.Parse(calls->front().arguments.c_str()).HasParseError());
            ASSERT_TRUE(arguments.HasMember("query"));
            ASSERT_TRUE(arguments["query"].IsString());
            EXPECT_EQ(std::string(arguments["query"].GetString(), arguments["query"].GetStringLength()), expectedValue);
        }
    }
}

TEST(Minicpm5ToolParserImplStreamTest, CdataMultipleParametersAndCalls) {
    const std::string input =
        R"(<function name="get_weather"><param name="city"><![CDATA[<Paris>]]></param><param name="unit">"celsius"</param></function>)"
        R"(<function name="calculate"><param name="a"><![CDATA[7]]></param><param name="b">3</param></function>)";
    for (size_t fragmentSize = 1; fragmentSize <= input.size(); ++fragmentSize) {
        SCOPED_TRACE(fragmentSize);
        auto calls = streamInFragments(input, fragmentSize, minicpm5TypeMap);
        ASSERT_EQ(calls.size(), 2u);
        EXPECT_EQ(calls[0].name, "get_weather");
        EXPECT_EQ(calls[0].arguments, R"({"city":"<Paris>","unit":"celsius"})");
        EXPECT_EQ(calls[1].name, "calculate");
        EXPECT_EQ(calls[1].arguments, R"({"a":7,"b":3})");
    }
}

TEST(Minicpm5ToolParserImplTest, CdataPreservesNonStringTypeConversion) {
    auto typeMap = minicpm5TypeMap;
    typeMap["dummy"]["enabled"] = ParameterType::BOOLEAN;
    const std::string input =
        R"(<function name="dummy"><param name="config"><![CDATA[{'key': [1, 2]}]]></param><param name="enabled"><![CDATA[True]]></param></function>)";
    Minicpm5ToolParserImpl parser(typeMap);
    auto calls = parser.parseChunk(input);
    ASSERT_TRUE(calls.has_value());
    ASSERT_EQ(calls->size(), 1u);
    EXPECT_EQ(calls->front().arguments, R"({"config":{"key":[1,2]},"enabled":true})");
}

TEST(Minicpm5ToolParserImplStreamTest, RecoverIncompleteCdata) {
    const std::vector<std::pair<std::string, std::string>> parametersAndExpectedValues = {
        {"<![CDATA[\ncode </param></function>\n", "\ncode </param></function>\n"},
        {"<![CDATA[text]", "text]"},
        {"<![CDATA[text]]", "text]]"},
        {"<![CDATA[<![CDATA[text", "<![CDATA[text"},
        {"<![CDATA[text]]>", "text"},
        {"<![CDATA[]]>", ""},
        {"<![CD", "<![CD"},
    };
    for (const auto& [parameter, expectedValue] : parametersAndExpectedValues) {
        SCOPED_TRACE(parameter);
        const std::string input = R"(<function name="search"><param name="query">)" + parameter;
        for (size_t fragmentSize = 1; fragmentSize <= input.size(); ++fragmentSize) {
            SCOPED_TRACE(fragmentSize);
            Minicpm5ToolParserImpl parser(minicpm5TypeMap);
            for (size_t position = 0; position < input.size(); position += fragmentSize) {
                EXPECT_FALSE(parser.parseChunk(input.substr(position, fragmentSize)).has_value());
            }
            auto calls = parser.finalizeOnGenerationEnd();
            ASSERT_TRUE(calls.has_value());
            ASSERT_EQ(calls->size(), 1u);
            rapidjson::Document arguments;
            ASSERT_FALSE(arguments.Parse(calls->front().arguments.c_str()).HasParseError());
            ASSERT_TRUE(arguments.HasMember("query"));
            ASSERT_TRUE(arguments["query"].IsString());
            EXPECT_EQ(std::string(arguments["query"].GetString()), expectedValue);
            EXPECT_FALSE(parser.finalizeOnGenerationEnd().has_value());
            auto nextCalls = parser.parseChunk(R"(<function name="search"><param name="query">literal]]></param></function>)");
            ASSERT_TRUE(nextCalls.has_value());
            ASSERT_EQ(nextCalls->size(), 1u);
            EXPECT_EQ(nextCalls->front().arguments, R"({"query":"literal]]>"})");
        }
    }
}

TEST(Minicpm5ToolParserImplTest, ResetClearsCdataContext) {
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    EXPECT_FALSE(parser.parseChunk(R"(<function name="search"><param name="query"><![CDATA[unfinished)"));
    parser.reset();
    auto calls = parser.parseChunk(R"(<function name="search"><param name="query">literal]]></param></function>)");
    ASSERT_TRUE(calls.has_value());
    ASSERT_EQ(calls->size(), 1u);
    EXPECT_EQ(calls->front().arguments, R"({"query":"literal]]>"})");
}

TEST(Minicpm5ToolParserImplStreamTest, CharByCharSingleCall) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Beijing</param><param name="unit">celsius</param></function>)";
    auto calls = streamInFragments(input, 1, minicpm5TypeMap);  // one character per chunk
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, R"({"city":"Beijing","unit":"celsius"})");
}

TEST(Minicpm5ToolParserImplStreamTest, VariousFragmentSizesSingleCall) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Beijing</param></function>)";
    for (size_t frag = 1; frag <= input.size(); ++frag) {
        auto calls = streamInFragments(input, frag, minicpm5TypeMap);
        ASSERT_EQ(calls.size(), 1u) << "fragment size " << frag;
        EXPECT_EQ(calls[0].name, "get_weather") << "fragment size " << frag;
        EXPECT_EQ(calls[0].arguments, R"({"city":"Beijing"})") << "fragment size " << frag;
    }
}

TEST(Minicpm5ToolParserImplStreamTest, TwoCallsCharByChar) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Rome</param></function>)"
        R"(<function name="calculate"><param name="a">10</param><param name="b">20</param></function>)";
    auto calls = streamInFragments(input, 1, minicpm5TypeMap);
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, R"({"city":"Rome"})");
    EXPECT_EQ(calls[1].name, "calculate");
    EXPECT_EQ(calls[1].arguments, R"({"a":10,"b":20})");
}

TEST(Minicpm5ToolParserImplStreamTest, ThinkBlockAndContentCharByChar) {
    const std::string input =
        R"(Let me check.<think>I should call the tool</think><function name="search"><param name="query">Intel</param></function>)";
    auto calls = streamInFragments(input, 1, minicpm5TypeMap);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "search");
    EXPECT_EQ(calls[0].arguments, R"({"query":"Intel"})");
}

TEST(Minicpm5ToolParserImplTest, UnterminatedFunctionNoCall) {
    const std::string input =
        R"(<function name="get_weather"><param name="city">Berlin)";  // truncated mid-value
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    EXPECT_FALSE(callsOpt.has_value() && !callsOpt.value().empty());
}

TEST(Minicpm5ToolParserImplTest, EmptyParamValue) {
    const std::string input =
        R"(<function name="get_weather"><param name="city"></param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    ASSERT_EQ(callsOpt.value().size(), 1u);
    EXPECT_EQ(callsOpt.value()[0].name, "get_weather");
    EXPECT_EQ(callsOpt.value()[0].arguments, R"({"city":""})");
}

TEST(Minicpm5ToolParserImplTest, AngleBracketInPlainTextNoCall) {
    const std::string input = "The value of a < b is true, and 3 < 4 as well.";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    EXPECT_FALSE(callsOpt.has_value() && !callsOpt.value().empty());
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallAndReasoning) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"This", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":"This"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" is"}})"},
        {" my", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" my"}})"},
        {" internal", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" internal"}})"},
        {" reasoning", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" reasoning"}})"},
        {" about", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" about"}})"},
        {" what", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" what"}})"},
        {" to", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" to"}})"},
        {" call.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" call."}})"},
        {"</think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"key\":\"value\"}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallAndSpecialTags) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<s>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"key\":\"value\"}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
        {"<|im_end|>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
    };

    assertStreamingVec(chunkToDeltaVec);
}

// It's possible that the model starts reasoning without the starting <think> tag; in that case treat it as regular content.
TEST_F(Minicpm5OutputParserTest, StreamingWithReasoningWithoutStartingTag) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<s>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"This", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"This"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" is"}})"},
        {" my", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" my"}})"},
        {" internal", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" internal"}})"},
        {" reasoning", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" reasoning"}})"},
        {" about", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" about"}})"},
        {" what", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" what"}})"},
        {" to", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" to"}})"},
        {" call.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" call."}})"},
        {"</think>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"</think>"}})"},
        {"Some", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"Some"}})"},
        {" content", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" content"}})"},
        {" after", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" after"}})"},
        {" the", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" the"}})"},
        {" reasoning.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" reasoning."}})"},
        {"<|im_end|>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallReasoningAndContent) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"This", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":"This"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" is"}})"},
        {" my", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" my"}})"},
        {" internal", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" internal"}})"},
        {" reasoning", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" reasoning"}})"},
        {" about", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" about"}})"},
        {" what", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" what"}})"},
        {" to", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" to"}})"},
        {" call.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" call."}})"},
        {"</think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"key\":\"value\"}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
        {"SOME CONTENT,", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"IT SHOULDN'T APPEAR", ov::genai::GenerationFinishReason::NONE, std::nullopt},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallAndContent) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"SOME CONTENT", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"SOME CONTENT"}})"},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"key\":\"value\"}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
        {"CONTENT SHOULDN'T BE RETURNED AFTER TOOL CALL", ov::genai::GenerationFinishReason::NONE, std::nullopt},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithReasoningAndContent) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"This", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":"This"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" is"}})"},
        {" my", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" my"}})"},
        {" internal", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" internal"}})"},
        {" reasoning", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" reasoning"}})"},
        {" about", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" about"}})"},
        {" what", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" what"}})"},
        {" to", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" to"}})"},
        {" call.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"reasoning_content":" call."}})"},
        {"</think>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"Here", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"Here"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" is"}})"},
        {" some", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" some"}})"},
        {" content.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" content."}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithContentOnly) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"Here", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":"Here"}})"},
        {" is", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" is"}})"},
        {" some", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" some"}})"},
        {" content.", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"content":" content."}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithMultipleToolCalls) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"key\":\"value\"}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"get_weather\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":1,"function":{"name":"get_weather"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"city\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"Tokyo", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"<param", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"unit\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"celsius", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"city\":\"Tokyo\",\"unit\":\"celsius\"}"}}]}})"},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"search\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":2,"function":{"name":"search"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"query\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"What does it mean \"if __name__ == '__main__':\n\tdict = { \"key\": \"value\" }\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":2,"function":{"arguments":"{\"query\":\"What does it mean \\\"if __name__ == '__main__':\\n\\tdict = { \\\"key\\\": \\\"value\\\" }\\\"\"}"}}]}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallWithArrayAndObjectParams) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"dummy\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"config\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\'key\':\'value\'}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
        {"<function", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"calculate\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"><param", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":1,"function":{"name":"calculate"}}]}})"},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"values\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"[\'1\', \'2\', \'3\']", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"<param", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {" name", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"=\"options\"", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {">", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"{\"verbose\":true}", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</param>", ov::genai::GenerationFinishReason::NONE, std::nullopt},
        {"</function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"values\":[\"1\",\"2\",\"3\"],\"options\":{\"verbose\":true}}"}}]}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST(Minicpm5ToolParserImplTest, StringParamWithQuotesAndBackslashes) {
    const std::string input =
        R"(<function name="search"><param name="query">say "hi" and a backslash \ here</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "search");
    // arguments must be valid JSON
    rapidjson::Document argsDoc;
    argsDoc.Parse(calls[0].arguments.c_str());
    ASSERT_FALSE(argsDoc.HasParseError()) << "arguments not valid JSON: " << calls[0].arguments;
    ASSERT_TRUE(argsDoc.HasMember("query"));
    ASSERT_TRUE(argsDoc["query"].IsString());
    EXPECT_EQ(std::string(argsDoc["query"].GetString()), R"(say "hi" and a backslash \ here)");
}

TEST_F(Minicpm5OutputParserTest, StreamingWithToolCallWithBiggerChunks) {
    std::vector<std::tuple<std::string, ov::genai::GenerationFinishReason, std::optional<std::string>>> chunkToDeltaVec{
        {"<function name=\"dummy\"><param name=\"config\">{\'key\':\'value\'}</param></function>", ov::genai::GenerationFinishReason::NONE, R"({"delta":{"tool_calls":[{"id":"XXXXXXXXX","type":"function","index":0,"function":{"name":"dummy","arguments":"{\"config\":{\"key\":\"value\"}}"}}]}})"},
    };

    assertStreamingVec(chunkToDeltaVec);
}

TEST(Minicpm5ToolParserImplTest, StringParamWithCodeSnippet) {
    const std::string code =
        "def f(x):\n    return {\"a\": x, \"b\": [1, 2, 3]}  // comment";
    const std::string input =
        R"(<function name="search"><param name="query">)" + code + R"(</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    rapidjson::Document argsDoc;
    argsDoc.Parse(calls[0].arguments.c_str());
    ASSERT_FALSE(argsDoc.HasParseError()) << "arguments not valid JSON: " << calls[0].arguments;
    ASSERT_TRUE(argsDoc.HasMember("query"));
    ASSERT_TRUE(argsDoc["query"].IsString());
    EXPECT_EQ(std::string(argsDoc["query"].GetString()), code);
}

TEST(Minicpm5ToolParserImplTest, ObjectParamWithSingleQuotes) {
    const std::string input =
        R"(<function name="dummy"><param name="config">{'nested':true,'n':42}</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    rapidjson::Document argsDoc;
    argsDoc.Parse(calls[0].arguments.c_str());
    ASSERT_FALSE(argsDoc.HasParseError()) << "arguments not valid JSON: " << calls[0].arguments;
    ASSERT_TRUE(argsDoc.HasMember("config"));
    ASSERT_TRUE(argsDoc["config"].IsObject());
    EXPECT_EQ(jsonValueToString(argsDoc["config"]), R"({"nested":true,"n":42})");
}

TEST(Minicpm5ToolParserImplTest, ArrayParamWithSingleQuotes) {
    const std::string input =
        R"(<function name="dummy"><param name="config">[1, 2, 3, 'four']</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    rapidjson::Document argsDoc;
    argsDoc.Parse(calls[0].arguments.c_str());
    ASSERT_FALSE(argsDoc.HasParseError()) << "arguments not valid JSON: " << calls[0].arguments;
    ASSERT_TRUE(argsDoc.HasMember("config"));
    ASSERT_TRUE(argsDoc["config"].IsArray());
    EXPECT_EQ(jsonValueToString(argsDoc["config"]), R"([1,2,3,"four"])");
}

TEST(Minicpm5ToolParserImplTest, StringParamWithSpecialChars) {
    const std::string value = "tab\tand emoji \xF0\x9F\x98\x80 and slash / and quote \" end";
    const std::string input =
        R"(<function name="search"><param name="query">)" + value + R"(</param></function>)";
    auto content = input;
    Minicpm5ToolParserImpl parser(minicpm5TypeMap);
    auto callsOpt = parser.parseChunk(content);
    ASSERT_TRUE(callsOpt.has_value());
    auto& calls = callsOpt.value();
    ASSERT_EQ(calls.size(), 1u);
    rapidjson::Document argsDoc;
    argsDoc.Parse(calls[0].arguments.c_str());
    ASSERT_FALSE(argsDoc.HasParseError()) << "arguments not valid JSON: " << calls[0].arguments;
    ASSERT_TRUE(argsDoc.HasMember("query"));
    ASSERT_TRUE(argsDoc["query"].IsString());
    EXPECT_EQ(std::string(argsDoc["query"].GetString()), value);
}
