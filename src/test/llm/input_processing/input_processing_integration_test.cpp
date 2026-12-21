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

// Integration tests for the full input processing pipeline:
//   JSON string
//   → OpenAIApiHandler::parseRequest()        (wire format → chatHistory + request fields)
//   → handler-specific extractRequest() (protocol request → task contract)
//   → InputProcessor::process()              (ImageDecoding / TextNorm / ChatTemplate / Tokenize)
//
// The tokenizer is loaded once per test suite from a known test fixture
// (dummy-cyclic-gpt2-ov). No inference is performed.

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
#include <fstream>

#include <gtest/gtest.h>
#include <openvino/genai/generation_config.hpp>
#include <openvino/genai/tokenizer.hpp>
#include <rapidjson/document.h>

#pragma warning(push)
#pragma warning(disable : 6001)
#include "absl/strings/escaping.h"
#pragma warning(pop)

#include "../../../llm/apis/openai_completions.hpp"
#include "../../../llm/apis/openai_responses.hpp"
#include "../../../llm/apis/openai_transcriptions.hpp"
#include "../../../llm/io_processing/base_generation_config_builder.hpp"
#include "../../../llm/io_processing/generation_config_builder.hpp"
#include "../../../llm/io_processing/input_processor.hpp"
#include "../../../llm/io_processing/input_processor_context.hpp"
#include "../../../llm/io_processing/input_request.hpp"
#include "../../../llm/runtime_chat_template_runtime_loader.hpp"
#include "../../../llm/servable.hpp"
#include "../../../llm/visual_language_model/continuous_batching/servable.hpp"
#include "../../../config.hpp"
#include "../../../http_payload.hpp"
#include "../../../multi_part_parser.hpp"
#include "../../../utils/rapidjson_utils.hpp"
#include "../../platform_utils.hpp"
#include "../../wav_test_utils.hpp"

namespace ovms {
namespace {

using test_utils::buildWavBuffer;

// Dummy model injects this default system turn when the first message
// is not 'system' (verified from tokenizer_config.json chat_template).
constexpr const char* LLM_DEFAULT_SYSTEM = "<|im_start|>system\\n"
                                           "You are Dummy, a helpful AI assistant that explains what OpenVINO is to users.<|im_end|>\n";

// Minimal 1×1 PNG (same fixture used throughout the handler test suite).
constexpr const char* TINY_PNG =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
    "AAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";

// ---------------------------------------------------------------------------
// Shared fixture
// ---------------------------------------------------------------------------

static std::unique_ptr<ov::genai::Tokenizer> sharedTokenizer;
static std::unique_ptr<PreparedChatTemplateRuntime> sharedPreparedRuntimeTemplate;

class MultipartParserForTest : public MultiPartParser {
public:
    MultipartParserForTest(const std::string& audioData, const std::string& prompt, const std::string& stream, const std::string& streamOptions, std::string temperature = {}) :
        audioData(audioData),
        prompt(prompt),
        stream(stream),
        streamOptions(streamOptions),
        temperature(std::move(temperature)) {}

    bool parse() override { return true; }
    bool hasParseError() const override { return false; }
    std::vector<std::string> getArrayFieldByName(const std::string&) const override { return {}; }
    std::string getFieldByName(const std::string& name) const override {
        if (name == "model") {
            return "m";
        }
        if (name == "prompt") {
            return prompt;
        }
        if (name == "stream_options") {
            return streamOptions;
        }
        if (name == "temperature") {
            return temperature;
        }
        return name == "stream" ? stream : "";
    }
    std::string_view getFileContentByFieldName(const std::string& name) const override {
        return name == "file" ? std::string_view(audioData) : std::string_view{};
    }
    std::vector<std::string_view> getFilesArrayByFieldName(const std::string&) const override { return {}; }
    std::set<std::string> getAllFieldNames() const override { return {"file", "model", "prompt"}; }

private:
    const std::string audioData;
    const std::string prompt = "Transcribe in English.";
    const std::string stream;
    const std::string streamOptions;
    const std::string temperature;
};

class TranscriptionTestServable : public GenAiServable {
public:
    TranscriptionTestServable() :
        properties(std::make_shared<GenAiServableProperties>()) {}

    absl::Status validateEndpoint(Endpoint endpoint) const override {
        return endpoint == Endpoint::TRANSCRIPTIONS ? absl::OkStatus() : absl::InvalidArgumentError("Unsupported endpoint");
    }
    std::shared_ptr<GenAiServableExecutionContext> createExecutionContext() override {
        return std::make_shared<GenAiServableExecutionContext>();
    }
    std::shared_ptr<GenAiServableProperties> getProperties() override {
        return properties;
    }
    absl::Status scheduleExecution(std::shared_ptr<GenAiServableExecutionContext>&) override {
        return absl::OkStatus();
    }
    absl::Status readCompleteExecutionResults(std::shared_ptr<GenAiServableExecutionContext>&) override {
        return absl::OkStatus();
    }
    absl::Status readPartialExecutionResults(std::shared_ptr<GenAiServableExecutionContext>&) override {
        return absl::OkStatus();
    }

private:
    std::shared_ptr<GenAiServableProperties> properties;
};

class InputProcessingIntegrationTest : public testing::TestWithParam<Endpoint> {
protected:
    static void SetUpTestSuite() {
        const std::string modelPath = getGenericFullPathForSrcTest(
            "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
        sharedTokenizer = std::make_unique<ov::genai::Tokenizer>(modelPath);
        std::ifstream templateFile(modelPath + "/chat_template.jinja");
        ASSERT_TRUE(templateFile.is_open()) << "Failed to open chat_template.jinja in " << modelPath;
        const std::string chatTemplate{
            std::istreambuf_iterator<char>(templateFile), std::istreambuf_iterator<char>()};
        sharedTokenizer->set_chat_template(chatTemplate);

        auto prepared = std::make_unique<PreparedChatTemplateRuntime>();
        std::string errorMessage;
        const bool preparedSuccessfully = prepared->prepare(
            modelPath,
            sharedTokenizer->get_chat_template(),
            sharedTokenizer->get_bos_token(),
            sharedTokenizer->get_eos_token(),
            errorMessage);
        ASSERT_TRUE(preparedSuccessfully) << errorMessage;
        sharedPreparedRuntimeTemplate = std::move(prepared);
    }

    static void TearDownTestSuite() {
        sharedPreparedRuntimeTemplate.reset();
        sharedTokenizer.reset();
    }
    // ------------------------------------------------------------------
    // Run result — owns the Document so the handler's reference stays valid.
    // ------------------------------------------------------------------
    struct RunResult {
        absl::Status loadStatus;
        absl::Status parseStatus;
        absl::Status processStatus;
        PipelineInput req;
        std::optional<CompletionOrConversationRequest> request;
        std::shared_ptr<OpenAIApiHandler> handler;
        std::shared_ptr<rapidjson::Document> doc;  // keeps handler's reference alive
        std::shared_ptr<MultiPartParser> multipartParser;
    };

    RunResult runPipeline(const std::string& json,
        bool supportsVisualInputs = false,
        std::optional<AudioInputConfig> audioInputConfig = std::nullopt) {
        RunResult result;

        result.doc = std::make_shared<rapidjson::Document>();
        result.doc->Parse(json.c_str());
        if (result.doc->HasParseError()) {
            result.parseStatus = absl::InvalidArgumentError("JSON parse error");
            return result;
        }

        auto& doc = *result.doc;
        auto now = std::chrono::system_clock::now();
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            result.handler = std::make_shared<OpenAIChatCompletionsHandler>(
                doc, GetParam(), now, *sharedTokenizer);
        } else {
            result.handler = std::make_shared<OpenAIResponsesHandler>(
                doc, GetParam(), now, *sharedTokenizer);
        }

        result.parseStatus = result.handler->parseRequest(
            /*maxTokensLimit=*/std::nullopt,
            /*bestOfLimit=*/0,
            /*maxModelLength=*/std::nullopt);
        if (!result.parseStatus.ok()) {
            return result;
        }

        const auto textGenerationHandler = std::static_pointer_cast<OpenAITextGenerationHandler>(result.handler);
        auto requestResult = textGenerationHandler->extractRequest();
        if (!requestResult.ok()) {
            result.parseStatus = requestResult.status();
            return result;
        }
        result.request = std::move(*requestResult);

        InputProcessorContext ctx;
        if (supportsVisualInputs) {
            ctx.config.visionInputConfig = VisionInputConfig{};
        }
        ctx.config.audioInputConfig = audioInputConfig;
        ctx.tokenizer = *sharedTokenizer;
        ctx.templateProcessor = sharedPreparedRuntimeTemplate.get();

        InputProcessor processor(ctx);
        auto pipelineResult = std::visit([&](const auto& request) { return processor.process(request); }, *result.request);
        if (!pipelineResult.ok()) {
            result.processStatus = pipelineResult.status();
            return result;
        }
        result.req = std::move(*pipelineResult);
        if (result.processStatus.ok()) {
            GenerationConfigBuilder configBuilder(
                ov::genai::GenerationConfig{}, "", false, DecodingMethod::STANDARD);
            try {
                std::visit([&](const auto& request) { configBuilder.build(request, {}, "", *sharedTokenizer); }, *result.request);
                result.req.generationConfig = configBuilder.getConfig();
            } catch (const std::invalid_argument& e) {
                result.processStatus = absl::InvalidArgumentError(e.what());
            }
        }
        return result;
    }

    RunResult runMultipartTranscriptionPipeline(const std::string& audioData, const std::string& prompt = "", const std::string& stream = "", const std::string& streamOptions = "") {
        RunResult result;
        auto parser = std::make_shared<MultipartParserForTest>(audioData, prompt, stream, streamOptions);
        HttpPayload payload;
        payload.parsedJson = std::make_shared<rapidjson::Document>();
        payload.uri = "/v1/audio/transcriptions";
        payload.multipartParser = std::move(parser);

        TranscriptionTestServable servable;
        const auto properties = servable.getProperties();
        properties->chatTemplateStatus = ChatTemplateStatus::AVAILABLE;
        properties->tokenizer = *sharedTokenizer;
        properties->inputProcessorContext.config.audioInputConfig = AudioInputConfig::withResampling();
        properties->inputProcessorContext.tokenizer = *sharedTokenizer;
        properties->inputProcessorContext.templateProcessor = sharedPreparedRuntimeTemplate.get();

        auto context = servable.createExecutionContext();
        result.loadStatus = servable.loadRequest(context, payload);
        if (!result.loadStatus.ok()) {
            return result;
        }
        result.parseStatus = servable.parseRequest(context);
        if (!result.parseStatus.ok()) {
            return result;
        }
        result.handler = context->apiHandler;
        result.doc = context->payload.parsedJson;
        result.multipartParser = context->payload.multipartParser;
        result.processStatus = servable.prepareInputs(context);
        result.req = context->pipelineInput;
        return result;
    }

    // ------------------------------------------------------------------
    // JSON builders — produce the correct wire format per endpoint.
    // ------------------------------------------------------------------

    // Single text message, with optional extra top-level fields.
    std::string textJson(const std::string& text, const std::string& extraFields = "") const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            return R"({"model":"m","messages":[{"role":"user","content":")" +
                   text + R"("}])" + extraFields + "}";
        }
        return R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":")" +
               text + R"("}]}])" + extraFields + "}";
    }

    // Single message: one text part + one image.
    std::string singleImageJson(const std::string& imageUrl) const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            return R"({"model":"m","messages":[{"role":"user","content":[)"
                   R"({"type":"text","text":"Describe this."},)"
                   R"({"type":"image_url","image_url":{"url":")" +
                   imageUrl + R"("}}]}]})";
        }
        return R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":"Describe this."},)"
               R"({"type":"input_image","image_url":{"url":")" +
               imageUrl + R"("}}]}]})";
    }

    // Single message: text + N images.
    std::string multiImageJson(const std::vector<std::string>& urls) const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            std::string parts = R"({"type":"text","text":"Describe all."})";
            for (const auto& url : urls)
                parts += R"(,{"type":"image_url","image_url":{"url":")" + url + R"("}})";
            return R"({"model":"m","messages":[{"role":"user","content":[)" + parts + R"(]}]})";
        }
        std::string parts = R"({"type":"input_text","text":"Describe all."})";
        for (const auto& url : urls)
            parts += R"(,{"type":"input_image","image_url":{"url":")" + url + R"("}})";
        return R"({"model":"m","input":[{"type":"message","role":"user","content":[)" + parts + R"(]}]})";
    }

    // Single message: text — image — text (interleaved).
    std::string interleavedJson(const std::string& imageUrl) const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            return R"({"model":"m","messages":[{"role":"user","content":[)"
                   R"({"type":"text","text":"Before."},)"
                   R"({"type":"image_url","image_url":{"url":")" +
                   imageUrl + R"("}},)"
                              R"({"type":"text","text":"After."}]}]})";
        }
        return R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":"Before."},)"
               R"({"type":"input_image","image_url":{"url":")" +
               imageUrl + R"("}},)"
                          R"({"type":"input_text","text":"After."}]}]})";
    }

    // Multi-turn: system + user + assistant + user-with-image.
    std::string multiTurnWithImageJson(const std::string& imageUrl) const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            return R"({"model":"m","messages":[)"
                   R"({"role":"system","content":"You are helpful."},)"
                   R"({"role":"user","content":"First question."},)"
                   R"({"role":"assistant","content":"That's a great question!"},)"
                   R"({"role":"user","content":[)"
                   R"({"type":"image_url","image_url":{"url":")" +
                   imageUrl + R"("}},)"
                              R"({"type":"text","text":"Describe it."}]}]})";
        }
        return R"({"model":"m","input":[)"
               R"({"type":"message","role":"system","content":[{"type":"input_text","text":"You are helpful."}]},)"
               R"({"type":"message","role":"user","content":[{"type":"input_text","text":"First question."}]},)"
               R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"That's a great question!"}]},)"
               R"({"type":"message","role":"user","content":[)"
               R"({"type":"input_image","image_url":{"url":")" +
               imageUrl + R"("}},)"
                          R"({"type":"input_text","text":"Describe it."}]}]})";
    }

    // Text-only content array (two text parts, no images).
    std::string textArrayJson() const {
        if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
            return R"({"model":"m","messages":[{"role":"user","content":[)"
                   R"({"type":"text","text":"First part."},)"
                   R"({"type":"text","text":"Second part."}]}]})";
        }
        return R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":"First part."},)"
               R"({"type":"input_text","text":"Second part."}]}]})";
    }

    // Extra fields string that works for both endpoints.
    std::string genConfigExtra() const {
        const std::string maxField = (GetParam() == Endpoint::RESPONSES)
                                         ? "\"max_output_tokens\""
                                         : "\"max_completion_tokens\"";
        return "," + maxField + R"(:42,"temperature":0.7,"top_p":0.85)";
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST_P(InputProcessingIntegrationTest, TextOnly_PromptAndGenConfigPopulated) {
    auto result = runPipeline(textJson("What is OpenVINO?", genConfigExtra()));

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: What is OpenVINO?"
        "Assistant: ";
    EXPECT_EQ(result.req.promptText, expected);
    EXPECT_GT(result.req.inputIds.get_size(), 0u);
    EXPECT_TRUE(result.req.inputImages.empty());
    EXPECT_EQ(result.handler->getMaxTokens(), 42);
    ASSERT_TRUE(result.request.has_value());
    ASSERT_TRUE(std::holds_alternative<ConversationRequest>(*result.request));
    EXPECT_EQ(std::get<ConversationRequest>(*result.request).options.generation.stopping.maxTokens, 42);
    EXPECT_NEAR(result.req.generationConfig.temperature, 0.7f, 1e-5f);
    EXPECT_NEAR(result.req.generationConfig.top_p, 0.85f, 1e-5f);
}

TEST_P(InputProcessingIntegrationTest, SingleBase64Image_DecodedAndTagInPrompt) {
    auto result = runPipeline(singleImageJson(TINY_PNG), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // Preserve the multipart order: [text("Describe this."), image].
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Describe this.\n<ov_genai_image_0>"
        "Assistant: ";
    ASSERT_EQ(result.req.inputImages.size(), 1u);
    EXPECT_EQ(result.req.promptText, expected);
    EXPECT_GT(result.req.inputIds.get_size(), 0u);
}

TEST_P(InputProcessingIntegrationTest, ThreeImages_AllDecodedWithCorrectTagIndices) {
    auto result = runPipeline(multiImageJson({TINY_PNG, TINY_PNG, TINY_PNG}), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // Preserve the multipart order: [text("Describe all."), image, image, image].
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Describe all.\n"
        "<ov_genai_image_0>\n<ov_genai_image_1>\n<ov_genai_image_2>"
        "Assistant: ";
    ASSERT_EQ(result.req.inputImages.size(), 3u);
    EXPECT_EQ(result.req.promptText, expected);
}

TEST_P(InputProcessingIntegrationTest, InterleavedTextAndImage_BothTextPartsInPrompt) {
    auto result = runPipeline(interleavedJson(TINY_PNG), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // Preserve the multipart order: [text("Before."), image, text("After.")].
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Before.\n<ov_genai_image_0>\nAfter."
        "Assistant: ";
    ASSERT_EQ(result.req.inputImages.size(), 1u);
    EXPECT_EQ(result.req.promptText, expected);
}

TEST_P(InputProcessingIntegrationTest, MultiTurnConversation_AllTurnsInPrompt) {
    auto result = runPipeline(multiTurnWithImageJson(TINY_PNG), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // First message is 'system'.
    // ImageDecodingProcessor also flattens the Responses endpoint's assistant
    // text array ([{type:text,text:"..."}]) to a plain string before ChatTemplateProcessor.
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "System: You are helpful.\n"
        "User: First question."
        "Assistant: That's a great question!\n"
        "User: <ov_genai_image_0>\nDescribe it."
        "Assistant: ";
    ASSERT_EQ(result.req.inputImages.size(), 1u);
    EXPECT_EQ(result.req.promptText, expected);
}

TEST_P(InputProcessingIntegrationTest, GenerationConfigFields_SurviveFullPipeline) {
    auto result = runPipeline(textJson("Hello.", genConfigExtra()));

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Hello."
        "Assistant: ";
    EXPECT_EQ(result.req.promptText, expected);
    EXPECT_EQ(result.handler->getMaxTokens(), 42);
    EXPECT_NEAR(result.req.generationConfig.temperature, 0.7f, 1e-5f);
    EXPECT_NEAR(result.req.generationConfig.top_p, 0.85f, 1e-5f);
}

TEST_P(InputProcessingIntegrationTest, TextArrayContent_FlattenedByNormalizationProcessor) {
    // A text-only content array must be flattened by TextContentNormalizationProcessor
    // so both strings appear in the final prompt. This holds on both the LM path and the
    // VLM path used without images (VLM is a superset of LM).
    // TextContentNormalizationProcessor joins the two parts with \n before the template runs.
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: First part.\nSecond part."
        "Assistant: ";

    for (bool isVLM : {false, true}) {
        auto result = runPipeline(textArrayJson(), isVLM);

        ASSERT_TRUE(result.parseStatus.ok()) << "isVLM=" << isVLM << ": " << result.parseStatus.message();
        ASSERT_TRUE(result.processStatus.ok()) << "isVLM=" << isVLM << ": " << result.processStatus.message();
        EXPECT_EQ(result.req.promptText, expected) << "isVLM=" << isVLM;
        EXPECT_TRUE(result.req.inputImages.empty()) << "isVLM=" << isVLM;
    }
}

// ---------------------------------------------------------------------------
// Negative tests — verify that pipeline errors are surfaced correctly and
// that downstream stages are NOT executed when an upstream stage fails.
// ---------------------------------------------------------------------------

// When handler parsing fails (e.g. empty input), the InputProcessor chain
// must never run: promptText and inputImages stay at their zero-values.
TEST_P(InputProcessingIntegrationTest, HandlerParseError_ProcessorNeverRuns) {
    // Empty messages / input array is rejected by each endpoint's parseRequest().
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[]})"
                                 : R"({"model":"m","input":[]})";

    auto result = runPipeline(json);

    ASSERT_FALSE(result.parseStatus.ok());
    // Processors never ran: promptText and inputImages remain empty.
    EXPECT_TRUE(result.req.promptText.empty());
    EXPECT_TRUE(result.req.inputImages.empty());
}

// When string content already contains an <ov_genai_image_N> tag,
// ImageDecodingProcessor's injection guard must reject the request.
// parseRequest() must have already succeeded (handler has no such restriction).
// Chat uses flat-string content; Responses uses an array text-part — both
// exercise different code paths in the injection guard.
TEST_P(InputProcessingIntegrationTest, InjectionGuardInContent_ProcessingFails) {
    auto result = runPipeline(textJson("look at <ov_genai_image_0> this"), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_FALSE(result.processStatus.ok());
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.processStatus.message(), "Message contains restricted <ov_genai_image> tag");
    EXPECT_TRUE(result.req.promptText.empty());
    EXPECT_TRUE(result.req.inputImages.empty());
}

// When the base64 payload of an image URL is malformed, ImageDecodingProcessor
// must fail after the handler has successfully accepted the request.
TEST_P(InputProcessingIntegrationTest, InvalidBase64Image_ImageDecodingFails) {
    auto result = runPipeline(singleImageJson("data:image/jpeg;base64,NOT_VALID_BASE64!!!"), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_FALSE(result.processStatus.ok());
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.processStatus.message(), "Invalid base64 string in request");
    EXPECT_TRUE(result.req.inputImages.empty());
    EXPECT_TRUE(result.req.promptText.empty());
}

// When an HTTP image URL is provided but no allowed domain list is configured,
// ImageDecodingProcessor must reject the URL after the handler accepts it.
// This tests the boundary between handler (wire-format acceptance) and
// ImageDecodingProcessor (policy enforcement).
TEST_P(InputProcessingIntegrationTest, HttpImageUrlNoAllowedDomains_ImageDecodingFails) {
    auto result = runPipeline(singleImageJson("http://example.com/photo.jpg"), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_FALSE(result.processStatus.ok());
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.processStatus.message(),
        "Given url does not match any allowed domain from allowed_media_domains");
    EXPECT_TRUE(result.req.inputImages.empty());
    EXPECT_TRUE(result.req.promptText.empty());
}

INSTANTIATE_TEST_SUITE_P(BothEndpoints, InputProcessingIntegrationTest,
    testing::Values(Endpoint::CHAT_COMPLETIONS, Endpoint::RESPONSES),
    [](const testing::TestParamInfo<Endpoint>& info) {
        return info.param == Endpoint::CHAT_COMPLETIONS ? "ChatCompletions" : "Responses";
    });

// ---------------------------------------------------------------------------
// Omni (text + image + audio) integration test
// ---------------------------------------------------------------------------

static std::string toBase64(const std::string& raw) {
    return absl::Base64Escape(raw);
}

TEST_F(InputProcessingIntegrationTest, CompletionRequestPreservedAfterPreparation) {
    TranscriptionTestServable servable;
    const auto properties = servable.getProperties();
    properties->decodingMethod = DecodingMethod::STANDARD;
    properties->tokenizer = *sharedTokenizer;
    properties->inputProcessorContext.tokenizer = *sharedTokenizer;

    rapidjson::Document doc;
    doc.SetObject();
    auto context = servable.createExecutionContext();
    context->endpoint = Endpoint::COMPLETIONS;
    context->apiHandler = std::make_shared<OpenAIChatCompletionsHandler>(doc, Endpoint::COMPLETIONS,
        std::chrono::system_clock::now(), *sharedTokenizer);
    CompletionRequest request;
    request.prompt = "Hello";
    request.options.echo = true;
    request.options.generation.stopping.maxTokens = 8;
    request.options.generation.returnLogprobs = true;
    request.options.generation.skipSpecialTokens = false;
    context->request = std::move(request);

    const auto status = servable.prepareInputs(context);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(context->pipelineInput.promptText, "Hello");
    EXPECT_GT(context->pipelineInput.inputIds.get_size(), 0u);
    ASSERT_TRUE(context->request.has_value());
    ASSERT_TRUE(std::holds_alternative<CompletionRequest>(*context->request));
    const auto& retained = std::get<CompletionRequest>(*context->request);
    EXPECT_EQ(retained.prompt, "Hello");
    EXPECT_TRUE(retained.options.echo);
    EXPECT_EQ(retained.options.generation.stopping.maxTokens, 8);
    EXPECT_TRUE(context->pipelineInput.generationConfig.echo);
    EXPECT_EQ(context->pipelineInput.generationConfig.logprobs, 1u);
    const auto* generationOptions = context->getTokenGenerationOptions();
    ASSERT_EQ(generationOptions, &retained.options.generation);
    EXPECT_TRUE(generationOptions->returnLogprobs);
    EXPECT_FALSE(generationOptions->skipSpecialTokens);
}

TEST_F(InputProcessingIntegrationTest, ChatAndTranscriptionSelectIndependentRequestContexts) {
    const std::string audioData = buildWavBuffer(240, 24000);
    const std::string chatJson = R"({"model":"m","max_completion_tokens":8,"temperature":0.0,"logprobs":true,"skip_special_tokens":false,"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                 toBase64(audioData) + R"(","format":"wav"}}]}]})";
    const std::string prompt;
    const std::string stream = "true";
    const std::string streamOptions;

    HttpPayload chatPayload;
    chatPayload.uri = "/v1/chat/completions";
    chatPayload.parsedJson = std::make_shared<rapidjson::Document>();
    chatPayload.parsedJson->Parse(chatJson.c_str());
    ASSERT_FALSE(chatPayload.parsedJson->HasParseError());

    HttpPayload transcriptionPayload;
    transcriptionPayload.uri = "/v1/audio/transcriptions";
    transcriptionPayload.parsedJson = std::make_shared<rapidjson::Document>();
    transcriptionPayload.multipartParser = std::make_shared<MultipartParserForTest>(audioData, prompt, stream, streamOptions, "0.5");

    VisualLanguageModelServable servable;
    const auto properties = servable.getProperties();
    properties->chatTemplateStatus = ChatTemplateStatus::AVAILABLE;
    properties->tokenizer = *sharedTokenizer;
    properties->inputProcessorContext.config.audioInputConfig = AudioInputConfig::withResampling();
    properties->inputProcessorContext.tokenizer = *sharedTokenizer;
    properties->inputProcessorContext.templateProcessor = sharedPreparedRuntimeTemplate.get();

    auto chatContext = servable.createExecutionContext();
    auto transcriptionContext = servable.createExecutionContext();
    ASSERT_TRUE(servable.loadRequest(chatContext, chatPayload).ok());
    ASSERT_TRUE(servable.loadRequest(transcriptionContext, transcriptionPayload).ok());
    ASSERT_TRUE(servable.parseRequest(chatContext).ok());
    ASSERT_TRUE(servable.parseRequest(transcriptionContext).ok());
    ASSERT_NE(chatContext->apiHandler, transcriptionContext->apiHandler);
    EXPECT_EQ(chatContext->apiHandler->getEndpoint(), Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(transcriptionContext->apiHandler->getEndpoint(), Endpoint::TRANSCRIPTIONS);
    EXPECT_FALSE(chatContext->apiHandler->isStream());
    EXPECT_TRUE(transcriptionContext->apiHandler->isStream());
    ASSERT_TRUE(chatContext->request.has_value());
    ASSERT_TRUE(transcriptionContext->request.has_value());
    ASSERT_TRUE(std::holds_alternative<ConversationRequest>(*chatContext->request));
    ASSERT_TRUE(std::holds_alternative<SpeechToTextRequest>(*transcriptionContext->request));
    const auto& chatTask = std::get<ConversationRequest>(*chatContext->request);
    const auto& speechTask = std::get<SpeechToTextRequest>(*transcriptionContext->request);
    EXPECT_EQ(chatTask.options.generation.stopping.maxTokens, 8);
    ASSERT_TRUE(chatTask.options.generation.sampling.temperature.has_value());
    EXPECT_FLOAT_EQ(chatTask.options.generation.sampling.temperature.value(), 0.0f);
    ASSERT_TRUE(speechTask.options.temperature.has_value());
    EXPECT_FLOAT_EQ(speechTask.options.temperature.value(), 0.5f);
    EXPECT_FALSE(speechTask.prompt.has_value());
    ASSERT_TRUE(std::holds_alternative<std::string_view>(speechTask.audio.data));
    EXPECT_EQ(std::get<std::string_view>(speechTask.audio.data), std::string_view(audioData));
    const auto& chatHistory = chatTask.chatHistory;
    EXPECT_EQ(chatHistory[0]["content"][0]["type"].as_string().value_or(""), "input_audio");
    const HttpPayload missingMultipart;
    const auto transcriptionHandler = std::static_pointer_cast<OpenAITranscriptionsHandler>(transcriptionContext->apiHandler);
    EXPECT_EQ(transcriptionHandler->extractRequest(missingMultipart).status().code(), absl::StatusCode::kInvalidArgument);

    const auto chatStatus = servable.prepareInputs(chatContext);
    ASSERT_TRUE(chatStatus.ok()) << chatStatus.message();
    const auto transcriptionStatus = servable.prepareInputs(transcriptionContext);
    ASSERT_TRUE(transcriptionStatus.ok()) << transcriptionStatus.message();
    ASSERT_TRUE(chatContext->request.has_value());
    ASSERT_TRUE(transcriptionContext->request.has_value());
    EXPECT_EQ(chatTask.chatHistory[0]["content"][0]["type"].as_string().value_or(""), "input_audio");
    EXPECT_EQ(chatTask.options.generation.stopping.maxTokens, 8);
    const auto* generationOptions = chatContext->getTokenGenerationOptions();
    ASSERT_EQ(generationOptions, &chatTask.options.generation);
    EXPECT_TRUE(generationOptions->returnLogprobs);
    EXPECT_FALSE(generationOptions->skipSpecialTokens);
    EXPECT_EQ(transcriptionContext->getTokenGenerationOptions(), nullptr);
    EXPECT_EQ(speechTask.options.temperature, 0.5f);
    ASSERT_TRUE(std::holds_alternative<std::string_view>(speechTask.audio.data));
    EXPECT_EQ(std::get<std::string_view>(speechTask.audio.data), std::string_view(audioData));
    EXPECT_NE(transcriptionContext->pipelineInput.promptText.find("<ov_genai_audio_0>"), std::string::npos);
    EXPECT_EQ(chatContext->pipelineInput.generationConfig.max_new_tokens, 8u);
    EXPECT_EQ(chatContext->pipelineInput.generationConfig.logprobs, 1u);
    EXPECT_FLOAT_EQ(chatContext->pipelineInput.generationConfig.temperature, 0.0f);
    EXPECT_FLOAT_EQ(transcriptionContext->pipelineInput.generationConfig.temperature, 0.5f);
    ASSERT_EQ(chatContext->pipelineInput.inputAudios.size(), 1u);
    ASSERT_EQ(transcriptionContext->pipelineInput.inputAudios.size(), 1u);
    ASSERT_EQ(chatContext->pipelineInput.inputAudios[0].get_shape()[0], 160u);
    ASSERT_EQ(transcriptionContext->pipelineInput.inputAudios[0].get_shape()[0], 160u);
    const float* chatSamples = chatContext->pipelineInput.inputAudios[0].data<float>();
    const float* transcriptionSamples = transcriptionContext->pipelineInput.inputAudios[0].data<float>();
    for (size_t sampleIndex = 0; sampleIndex < 160; ++sampleIndex) {
        EXPECT_FLOAT_EQ(chatSamples[sampleIndex], transcriptionSamples[sampleIndex]);
    }

    const ConversationResponse output{{{ContentDelta{"recognized text"}}}, {ov::genai::GenerationFinishReason::STOP}, {}};
    const std::string chatResponse = chatContext->apiHandler->serializeUnaryResponse(output);
    const std::string transcriptionResponse = transcriptionContext->apiHandler->serializeUnaryResponse(
        output.choices, output.finishReasons, output.logprobs);
    rapidjson::Document chatResponseJson;
    rapidjson::Document transcriptionResponseJson;
    chatResponseJson.Parse(chatResponse.c_str());
    transcriptionResponseJson.Parse(transcriptionResponse.c_str());
    ASSERT_FALSE(chatResponseJson.HasParseError());
    ASSERT_FALSE(transcriptionResponseJson.HasParseError());
    ASSERT_TRUE(chatResponseJson.HasMember("choices"));
    ASSERT_TRUE(transcriptionResponseJson.HasMember("text"));
    ASSERT_TRUE(chatResponseJson["choices"].IsArray());
    ASSERT_FALSE(chatResponseJson["choices"].Empty());
    ASSERT_TRUE(chatResponseJson["choices"][0].IsObject());
    ASSERT_TRUE(chatResponseJson["choices"][0].HasMember("message"));
    ASSERT_TRUE(chatResponseJson["choices"][0]["message"].IsObject());
    ASSERT_TRUE(chatResponseJson["choices"][0]["message"].HasMember("content"));
    ASSERT_TRUE(chatResponseJson["choices"][0]["message"]["content"].IsString());
    ASSERT_TRUE(transcriptionResponseJson["text"].IsString());
    EXPECT_STREQ(chatResponseJson["choices"][0]["message"]["content"].GetString(), "recognized text");
    EXPECT_STREQ(transcriptionResponseJson["text"].GetString(), "recognized text");

    const std::string transcriptionDelta = transcriptionContext->apiHandler->serializeStreamingChunk(
        ContentDelta{"recognized text"}, ov::genai::GenerationFinishReason::NONE);
    const std::string transcriptionDone = transcriptionContext->apiHandler->serializeStreamingChunk(
        FinishDelta{}, ov::genai::GenerationFinishReason::STOP);
    rapidjson::Document deltaJson;
    rapidjson::Document doneJson;
    deltaJson.Parse(transcriptionDelta.c_str());
    doneJson.Parse(transcriptionDone.c_str());
    ASSERT_FALSE(deltaJson.HasParseError());
    ASSERT_FALSE(doneJson.HasParseError());
    ASSERT_TRUE(deltaJson.HasMember("type"));
    ASSERT_TRUE(doneJson.HasMember("type"));
    ASSERT_TRUE(doneJson.HasMember("text"));
    ASSERT_TRUE(deltaJson["type"].IsString());
    ASSERT_TRUE(doneJson["type"].IsString());
    ASSERT_TRUE(doneJson["text"].IsString());
    EXPECT_STREQ(deltaJson["type"].GetString(), "transcript.text.delta");
    EXPECT_STREQ(doneJson["type"].GetString(), "transcript.text.done");
    EXPECT_STREQ(doneJson["text"].GetString(), "recognized text");
}

TEST_F(InputProcessingIntegrationTest, CbVlmRejectsTranscriptionsWithoutAudioSupport) {
    VisualLanguageModelServable servable;
    auto context = servable.createExecutionContext();
    HttpPayload payload;
    payload.uri = "/v1/audio/transcriptions";

    EXPECT_NO_THROW(logRequestDetails(payload));
    const auto status = servable.loadRequest(context, payload);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "VLM Servable does not support audio transcriptions");
}

TEST_F(InputProcessingIntegrationTest, SpeechTaskRequiresModelChatTemplate) {
    const std::string audioData = buildWavBuffer(160);
    const std::string prompt;
    const std::string stream;
    const std::string streamOptions;
    HttpPayload payload;
    payload.uri = "/v1/audio/transcriptions";
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.multipartParser = std::make_shared<MultipartParserForTest>(audioData, prompt, stream, streamOptions);

    VisualLanguageModelServable servable;
    const auto properties = servable.getProperties();
    properties->chatTemplateStatus = ChatTemplateStatus::MISSING;
    properties->tokenizer = *sharedTokenizer;
    properties->inputProcessorContext.config.audioInputConfig = AudioInputConfig::withResampling();
    auto context = servable.createExecutionContext();
    ASSERT_TRUE(servable.loadRequest(context, payload).ok());
    ASSERT_TRUE(servable.parseRequest(context).ok());
    ASSERT_TRUE(context->request.has_value());
    ASSERT_TRUE(std::holds_alternative<SpeechToTextRequest>(*context->request));
    EXPECT_FALSE(std::get<SpeechToTextRequest>(*context->request).options.temperature.has_value());

    const auto status = servable.prepareInputs(context);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Chat requests are unavailable because the model has no chat template.");
    EXPECT_TRUE(context->pipelineInput.inputAudios.empty());
}

TEST_F(InputProcessingIntegrationTest, FailedAudioPreparationRetainsSpeechRequest) {
    const std::string audioData = "invalid audio";
    HttpPayload payload;
    payload.uri = "/v1/audio/transcriptions";
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.multipartParser = std::make_shared<MultipartParserForTest>(audioData, "", "", "", "0.5");

    TranscriptionTestServable servable;
    const auto properties = servable.getProperties();
    properties->chatTemplateStatus = ChatTemplateStatus::AVAILABLE;
    properties->inputProcessorContext.config.audioInputConfig = AudioInputConfig::withResampling();
    auto context = servable.createExecutionContext();
    ASSERT_TRUE(servable.loadRequest(context, payload).ok());
    ASSERT_TRUE(servable.parseRequest(context).ok());
    EXPECT_EQ(servable.prepareInputs(context).code(), absl::StatusCode::kInvalidArgument);
    ASSERT_TRUE(context->request.has_value());
    ASSERT_TRUE(std::holds_alternative<SpeechToTextRequest>(*context->request));
    const auto& retained = std::get<SpeechToTextRequest>(*context->request);
    EXPECT_EQ(retained.options.temperature, 0.5f);
    ASSERT_TRUE(std::holds_alternative<std::string_view>(retained.audio.data));
    EXPECT_EQ(std::get<std::string_view>(retained.audio.data), std::string_view(audioData));
}

TEST_F(InputProcessingIntegrationTest, CbVlmRejectsChatAudioWithoutAudioSupport) {
    const std::string audioData = toBase64(buildWavBuffer(160));
    const std::string request = R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                audioData + R"(","format":"wav"}}]}]})";
    HttpPayload payload;
    payload.uri = "/v1/chat/completions";
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(request.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());

    VisualLanguageModelServable servable;
    const auto properties = servable.getProperties();
    properties->chatTemplateStatus = ChatTemplateStatus::AVAILABLE;
    properties->tokenizer = *sharedTokenizer;
    auto context = servable.createExecutionContext();
    ASSERT_TRUE(servable.loadRequest(context, payload).ok());
    ASSERT_TRUE(servable.parseRequest(context).ok());
    const auto status = servable.prepareInputs(context);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "This servable does not support audio input");
}

TEST_P(InputProcessingIntegrationTest, VlmAudioInput_DecodesWithoutOmni) {
    const std::string audioB64 = toBase64(buildWavBuffer(160));
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"Describe this audio."},{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Describe this audio."},{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})";

    auto result = runPipeline(json, /*supportsVisualInputs=*/true, AudioInputConfig{true});
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_FALSE(result.req.chatHistory.has_value());
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 160u);
    EXPECT_NE(result.req.promptText.find("<ov_genai_audio_0>"), std::string::npos);
}

TEST_P(InputProcessingIntegrationTest, VlmAudioInput_ResamplesTo16Khz) {
    const std::string audioB64 = toBase64(buildWavBuffer(240, /*sampleRate=*/24000));
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})";

    auto result = runPipeline(json, /*supportsVisualInputs=*/true, AudioInputConfig{true});
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 160u);
}

TEST_P(InputProcessingIntegrationTest, VlmAudioInput_DefaultsToWavWithoutFormat) {
    const std::string audioB64 = toBase64(buildWavBuffer(160));
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"("}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"("}}]}]})";
    const auto result = runPipeline(json, true, AudioInputConfig::withResampling());
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 160u);
}

TEST_P(InputProcessingIntegrationTest, VlmAudioInput_RejectsInvalidInlineData) {
    const std::vector<std::pair<std::string, std::string>> invalidInputs{
        {"", "input_audio data field is empty"},
        {"NOT_VALID_BASE64!!!", "Invalid base64 string in input_audio data"},
    };
    for (const auto& [data, expectedMessage] : invalidInputs) {
        const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                     ? R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                           data + R"(","format":"wav"}}]}]})"
                                     : R"({"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                           data + R"(","format":"wav"}}]}]})";
        const auto result = runPipeline(json, true, AudioInputConfig::withResampling());
        EXPECT_TRUE(result.parseStatus.ok());
        EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
        EXPECT_EQ(result.processStatus.message(), expectedMessage);
        EXPECT_TRUE(result.req.inputAudios.empty());
    }
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_DecodesAudioAndUsesIndexedTag) {
    const std::string wavData = buildWavBuffer(/*numSamples=*/240, /*sampleRate=*/24000);
    auto result = runMultipartTranscriptionPipeline(wavData);

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 160u);

    EXPECT_NE(result.req.promptText.find("<ov_genai_audio_0>"), std::string::npos);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_UsesPromptAsSystemMessage) {
    const std::string prompt = "Transcribe in English.";
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), prompt);

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    EXPECT_NE(result.req.promptText.find(prompt), std::string::npos);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_PreservesPromptContainingAudioTag) {
    const std::string prompt = "Transcribe <ov_genai_audio_0>.";
    const auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), prompt);

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    EXPECT_NE(result.req.promptText.find(prompt), std::string::npos);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_EnablesStreaming) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true");

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_NE(result.handler, nullptr);
    EXPECT_TRUE(result.handler->isStream());
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_ParsesStreamingUsageOptions) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true", R"({"include_usage":true})");

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_NE(result.handler, nullptr);
    EXPECT_TRUE(result.handler->getStreamOptions().includeUsage);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsMalformedStreamOptions) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true", "{");

    EXPECT_EQ(result.loadStatus.code(), absl::StatusCode::kInvalidArgument);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsExcessivelyNestedStreamOptions) {
    const std::string streamOptions = std::string(DEFAULT_MAX_JSON_NESTING_DEPTH + 1, '[') + "0" +
                                      std::string(DEFAULT_MAX_JSON_NESTING_DEPTH + 1, ']');
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true", streamOptions);

    EXPECT_EQ(result.loadStatus.code(), absl::StatusCode::kInvalidArgument);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_EnforcesStreamOptionsComplexityLimit) {
    auto& config = const_cast<ServerSettingsImpl&>(Config::instance().getServerSettings());
    const auto previousMaxComplexity = config.jsonMaxComplexity;
    struct JsonMaxComplexityGuard {
        ServerSettingsImpl& config;
        std::optional<size_t> previousMaxComplexity;
        ~JsonMaxComplexityGuard() {
            config.jsonMaxComplexity = previousMaxComplexity;
        }
    } restore{config, previousMaxComplexity};
    config.jsonMaxComplexity = 3;

    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true", R"({"include_usage":true})");

    EXPECT_EQ(result.loadStatus.code(), absl::StatusCode::kInvalidArgument);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsInvalidStreamOptions) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "true", R"({"include_usage":"true"})");

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    EXPECT_EQ(result.parseStatus.code(), absl::StatusCode::kInvalidArgument);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsStreamOptionsWithoutStreaming) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "false", R"({"include_usage":true})");

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    EXPECT_EQ(result.parseStatus.code(), absl::StatusCode::kInvalidArgument);
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsInvalidStreamDuringLoad) {
    auto result = runMultipartTranscriptionPipeline(buildWavBuffer(160), "", "invalid");

    EXPECT_EQ(result.loadStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.loadStatus.message(), "stream must be true or false");
}

TEST_P(InputProcessingIntegrationTest, MultipartTranscription_RejectsMalformedAudio) {
    auto result = runMultipartTranscriptionPipeline("not valid audio");

    ASSERT_TRUE(result.loadStatus.ok()) << result.loadStatus.message();
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(result.req.inputAudios.empty());
}

TEST_P(InputProcessingIntegrationTest, OmniAudioInput_PreservesNativeSampleRate) {
    const std::string audioB64 = toBase64(buildWavBuffer(240, /*sampleRate=*/24000));
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":")" +
                                       audioB64 + R"(","format":"wav"}}]}]})";

    auto result = runPipeline(json, /*supportsVisualInputs=*/true, AudioInputConfig{});
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 240u);
}

TEST_P(InputProcessingIntegrationTest, TextImageAudio_AllModalitiesDecoded) {
    // Build a request with text + image + audio in a single message.
    const std::string audioB64 = toBase64(buildWavBuffer(160));

    std::string json;
    if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
        json = R"({"model":"m","messages":[{"role":"user","content":[)"
               R"({"type":"text","text":"Describe both."},)"
               R"({"type":"image_url","image_url":{"url":")" +
               std::string(TINY_PNG) + R"("}},)"
                                       R"({"type":"input_audio","input_audio":{"data":")" +
               audioB64 + R"(","format":"wav"}}]}]})";
    } else {
        json = R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":"Describe both."},)"
               R"({"type":"input_image","image_url":{"url":")" +
               std::string(TINY_PNG) + R"("}},)"
                                       R"({"type":"input_audio","input_audio":{"data":")" +
               audioB64 + R"(","format":"wav"}}]}]})";
    }

    auto result = runPipeline(json, /*supportsVisualInputs=*/true, AudioInputConfig{});

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // Image decoded
    ASSERT_EQ(result.req.inputImages.size(), 1u);
    // Audio decoded
    ASSERT_EQ(result.req.inputAudios.size(), 1u);
    EXPECT_EQ(result.req.inputAudios[0].get_shape()[0], 160u);
    // Prompt retains each modality at its position in the content array.
    EXPECT_NE(result.req.promptText.find("Describe both."), std::string::npos);
    EXPECT_NE(result.req.promptText.find("<ov_genai_image_0>"), std::string::npos);
    EXPECT_NE(result.req.promptText.find("<ov_genai_audio_0>"), std::string::npos);
}

TEST_P(InputProcessingIntegrationTest, MultiTurnAudio_PreservesPlacement) {
    const std::string audioB64 = toBase64(buildWavBuffer(160));
    const std::string firstAudio = R"({"type":"input_audio","input_audio":{"data":")" +
                                   audioB64 + R"(","format":"wav"}})";
    std::string json;
    if (GetParam() == Endpoint::CHAT_COMPLETIONS) {
        json = R"({"model":"m","messages":[{"role":"user","content":[)"
               R"({"type":"text","text":"First."},)" +
               firstAudio + R"(]},)"
                            R"({"role":"assistant","content":"I heard it."},)"
                            R"({"role":"user","content":[{"type":"text","text":"Before."},)" +
               firstAudio +
               R"(,{"type":"text","text":"After."}]}]})";
    } else {
        json = R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
               R"({"type":"input_text","text":"First."},)" +
               firstAudio + R"(]},)"
                            R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"I heard it."}]},)"
                            R"({"type":"message","role":"user","content":[{"type":"input_text","text":"Before."},)" +
               firstAudio +
               R"(,{"type":"input_text","text":"After."}]}]})";
    }

    auto result = runPipeline(json, /*supportsVisualInputs=*/true, AudioInputConfig{});
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();
    ASSERT_EQ(result.req.inputAudios.size(), 2u);
    const std::string& prompt = result.req.promptText;
    const size_t firstText = prompt.find("First.");
    const size_t firstTag = prompt.find("<ov_genai_audio_0>");
    const size_t assistantText = prompt.find("I heard it.");
    const size_t secondText = prompt.find("Before.");
    const size_t secondTag = prompt.find("<ov_genai_audio_1>");
    const size_t lastText = prompt.find("After.");
    ASSERT_NE(lastText, std::string::npos);
    EXPECT_LT(firstText, firstTag) << "First audio tag should come after 'First.'";
    EXPECT_LT(firstTag, assistantText) << "First audio tag should come before assistant's response";
    EXPECT_LT(assistantText, secondText) << "Second text ('Before.') should come after assistant's response";
    EXPECT_LT(secondText, secondTag) << "Second audio tag should come after 'Before.'";
    EXPECT_LT(secondTag, lastText) << "Second audio tag should come before 'After.'";
    EXPECT_LT(firstTag, secondTag) << "Audio tags must be in order: <ov_genai_audio_0> before <ov_genai_audio_1>";
}

TEST_P(InputProcessingIntegrationTest, AudioTagInUserTextRejected) {
    auto result = runPipeline(textJson("<ov_genai_audio_0>"), /*supportsVisualInputs=*/true, AudioInputConfig{});
    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
}

// ---------------------------------------------------------------------------
// Video (client-extracted frames) integration tests. Chat uses video_url; the
// Responses endpoint uses the OVMS-specific input_video part, which is
// converted to the same video_url entry. VideoFramesProcessor stacks frames into
// a single video tensor and emits a single <ov_genai_video_0> tag.
// ---------------------------------------------------------------------------

TEST_P(InputProcessingIntegrationTest, VideoFrames_DecodedAndTagInPrompt) {
    // One message: text part + one video made of three frames.
    const std::string frames = R"([")" + std::string(TINY_PNG) + R"(",")" + std::string(TINY_PNG) + R"(",")" +
                               std::string(TINY_PNG) + R"("])";
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[)"
                                   R"({"type":"text","text":"Describe this video."},)"
                                   R"({"type":"video_url","video_url":{"url":)" +
                                       frames + R"(}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
                                   R"({"type":"input_text","text":"Describe this video."},)"
                                   R"({"type":"input_video","video_url":)" +
                                       frames + R"(}]}]})";

    auto result = runPipeline(json, /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    // The three frames are stacked into a single [N, H, W, C] video tensor.
    ASSERT_EQ(result.req.inputVideos.size(), 1u);
    ASSERT_EQ(result.req.inputVideos[0].get_shape().size(), 4u);
    EXPECT_EQ(result.req.inputVideos[0].get_shape()[0], 3u);
    // No images were sent.
    EXPECT_TRUE(result.req.inputImages.empty());
    // Preserve the multipart order: [text("Describe this video."), video tag].
    const std::string expected =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Describe this video.\n<ov_genai_video_0>"
        "Assistant: ";
    EXPECT_EQ(result.req.promptText, expected);
    EXPECT_GT(result.req.inputIds.get_size(), 0u);
}

// video_url content combined with image_url in the same message: both the video
// tag and the image tag must appear, each modality filling its own tensor list.
TEST_P(InputProcessingIntegrationTest, VideoAndImageTogether_BothTagsInPrompt) {
    const std::string frames = R"([")" + std::string(TINY_PNG) + R"(",")" + std::string(TINY_PNG) + R"("])";
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[)"
                                   R"({"type":"text","text":"Compare."},)"
                                   R"({"type":"image_url","image_url":{"url":")" +
                                       std::string(TINY_PNG) + R"("}},)"
                                                               R"({"type":"video_url","video_url":{"url":)" +
                                       frames + R"(}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
                                   R"({"type":"input_text","text":"Compare."},)"
                                   R"({"type":"input_image","image_url":")" +
                                       std::string(TINY_PNG) + R"("},)"
                                                               R"({"type":"input_video","video_url":{"url":)" +
                                       frames + R"(}}]}]})";

    auto result = runPipeline(json, /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_TRUE(result.processStatus.ok()) << result.processStatus.message();

    ASSERT_EQ(result.req.inputImages.size(), 1u);
    ASSERT_EQ(result.req.inputVideos.size(), 1u);
    EXPECT_EQ(result.req.inputVideos[0].get_shape()[0], 2u);
    EXPECT_NE(result.req.promptText.find("<ov_genai_image_0>"), std::string::npos);
    EXPECT_NE(result.req.promptText.find("<ov_genai_video_0>"), std::string::npos);
}

// Injection guard: a pre-baked <ov_genai_video_N> tag in user text must be rejected.
TEST_P(InputProcessingIntegrationTest, VideoTagInjectionInContent_ProcessingFails) {
    auto result = runPipeline(textJson("look at <ov_genai_video_0> this"), /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_FALSE(result.processStatus.ok());
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(result.processStatus.message(), "Message contains restricted <ov_genai_video> tag");
    EXPECT_TRUE(result.req.inputVideos.empty());
    EXPECT_TRUE(result.req.promptText.empty());
}

// A malformed base64 frame inside video_url must fail during VideoFramesProcessor.
TEST_P(InputProcessingIntegrationTest, InvalidBase64VideoFrame_VideoDecodingFails) {
    const std::string json = (GetParam() == Endpoint::CHAT_COMPLETIONS)
                                 ? R"({"model":"m","messages":[{"role":"user","content":[)"
                                   R"({"type":"video_url","video_url":{"url":["data:image/jpeg;base64,NOT_VALID_BASE64!!!"]}}]}]})"
                                 : R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
                                   R"({"type":"input_video","video_url":["data:image/jpeg;base64,NOT_VALID_BASE64!!!"]}]}]})";

    auto result = runPipeline(json, /*isVLM=*/true);

    ASSERT_TRUE(result.parseStatus.ok()) << result.parseStatus.message();
    ASSERT_FALSE(result.processStatus.ok());
    EXPECT_EQ(result.processStatus.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(result.req.inputVideos.empty());
    EXPECT_TRUE(result.req.promptText.empty());
}

// ---------------------------------------------------------------------------
// Endpoint equivalence — non-parameterized, runs both explicitly.
// ---------------------------------------------------------------------------

TEST(InputProcessingEquivalenceTest, ChatAndResponsesProduceSamePromptAndImages) {
    const std::string tokPath = getGenericFullPathForSrcTest(
        "/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov");
    std::ifstream templateFile(tokPath + "/chat_template.jinja");
    ASSERT_TRUE(templateFile.is_open()) << "Failed to open chat_template.jinja in " << tokPath;
    const std::string chatTemplate{
        std::istreambuf_iterator<char>(templateFile), std::istreambuf_iterator<char>()};

    // The tokenizer is shared between both endpoint runs in this one test.
    ov::genai::Tokenizer tokenizer(tokPath);
    tokenizer.set_chat_template(chatTemplate);
    std::string initializationError;
    ASSERT_TRUE(ensurePythonRuntimeInitialized(initializationError)) << initializationError;
    PreparedChatTemplateRuntime preparedRuntimeTemplate;
    std::string errorMessage;
    const bool preparedSuccessfully = preparedRuntimeTemplate.prepare(
        tokPath,
        tokenizer.get_chat_template(),
        tokenizer.get_bos_token(),
        tokenizer.get_eos_token(),
        errorMessage);
    ASSERT_TRUE(preparedSuccessfully) << errorMessage;

    const auto run = [&](Endpoint ep) -> std::pair<std::string, size_t> {
        const std::string chatJson =
            R"({"model":"m","messages":[{"role":"user","content":[)"
            R"({"type":"text","text":"Describe this."},)"
            R"({"type":"image_url","image_url":{"url":")" +
            std::string(TINY_PNG) + R"("}}]}]})";
        const std::string responsesJson =
            R"({"model":"m","input":[{"type":"message","role":"user","content":[)"
            R"({"type":"input_text","text":"Describe this."},)"
            R"({"type":"input_image","image_url":{"url":")" +
            std::string(TINY_PNG) + R"("}}]}]})";

        auto doc = std::make_shared<rapidjson::Document>();
        doc->Parse((ep == Endpoint::CHAT_COMPLETIONS ? chatJson : responsesJson).c_str());

        std::shared_ptr<OpenAIApiHandler> handler;
        auto now = std::chrono::system_clock::now();
        if (ep == Endpoint::CHAT_COMPLETIONS) {
            handler = std::make_shared<OpenAIChatCompletionsHandler>(*doc, ep, now, tokenizer);
        } else {
            handler = std::make_shared<OpenAIResponsesHandler>(*doc, ep, now, tokenizer);
        }

        EXPECT_TRUE(handler->parseRequest(std::nullopt, 0, std::nullopt).ok());

        const auto textGenerationHandler = std::static_pointer_cast<OpenAITextGenerationHandler>(handler);
        auto requestResult = textGenerationHandler->extractRequest();
        EXPECT_TRUE(requestResult.ok());
        if (!requestResult.ok()) {
            return std::pair<std::string, size_t>{};
        }

        InputProcessorContext ctx;
        ctx.config.visionInputConfig = VisionInputConfig{};
        ctx.tokenizer = tokenizer;
        ctx.templateProcessor = &preparedRuntimeTemplate;

        InputProcessor processor(ctx);
        auto pipelineResult = std::visit([&](auto& request) { return processor.process(std::move(request)); }, *requestResult);
        EXPECT_TRUE(pipelineResult.ok());
        if (!pipelineResult.ok()) {
            return std::pair<std::string, size_t>{};
        }
        auto req = std::move(*pipelineResult);
        return {req.promptText, req.inputImages.size()};
    };

    auto [chatPrompt, chatImages] = run(Endpoint::CHAT_COMPLETIONS);
    auto [responsesPrompt, responsesImages] = run(Endpoint::RESPONSES);

    const std::string expectedPrompt =
        std::string(LLM_DEFAULT_SYSTEM) +
        "User: Describe this.\n<ov_genai_image_0>"
        "Assistant: ";
    EXPECT_EQ(chatPrompt, expectedPrompt);
    EXPECT_EQ(responsesPrompt, expectedPrompt);
    EXPECT_EQ(chatImages, 1u);
    EXPECT_EQ(responsesImages, 1u);
}

}  // namespace
}  // namespace ovms
