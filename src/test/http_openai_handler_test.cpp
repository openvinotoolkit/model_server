//*****************************************************************************
// Copyright 2024 Intel Corporation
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
#include <chrono>
#include <algorithm>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/escaping.h"

#include "../config.hpp"
#include "../http_rest_api_handler.hpp"
#include "../filesystem/filesystem.hpp"
#include "../llm/apis/openai_completions.hpp"
#include "../llm/apis/openai_responses.hpp"
#include "../llm/apis/openai_transcriptions.hpp"
#include "../llm/io_processing/video_utils.hpp"
#include "../llm/io_processing/output_parser.hpp"
#include "../llm/io_processing/generation_config_builder.hpp"
#include "../llm/language_model/continuous_batching/servable.hpp"
#include "../llm/language_model/legacy/servable.hpp"
#include "../llm/omni_model/legacy/servable.hpp"
#include "../llm/ovms_text_streamer.hpp"
#include "../llm/visual_language_model/legacy/servable.hpp"
#include "../client_connection.hpp"
#include <openvino/genai/visual_language/pipeline.hpp>
#include "../module_names.hpp"
#include "src/servable_management/servablemanagermodule.hpp"
#include "src/utils/rapidjson_utils.hpp"
#include "../server.hpp"
#include "environment.hpp"
#include "src/utils/env_guard.hpp"
#include "test_http_utils.hpp"
#include "test_utils.hpp"
#include "platform_utils.hpp"

class HttpOpenAIHandlerTest : public ::testing::Test {
protected:
    ovms::Server& server = ovms::Server::instance();
    std::unique_ptr<ovms::HttpRestApiHandler> handler;

    std::unique_ptr<std::thread> t;
    std::string port = "9173";

    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    std::string endpoint = "/v1/chat/completions";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    ovms::HttpResponseComponents responseComponents;

    void SetUpServer(const char* configPath) {
        ::SetUpServer(this->t, this->server, this->port, configPath);
        EnsureServerStartedWithTimeout(this->server, 5);
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5);
    }

    void SetUp() {
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        SetUpServer(getGenericFullPathForSrcTest("/ovms/src/test/mediapipe/config_mediapipe_openai_chat_completions_mock.json").c_str());
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    void TearDown() {
        handler.reset();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
    }
};

class HttpOpenAIHandlerAuthorizationTest : public ::testing::Test {
protected:
    ovms::Server& server = ovms::Server::instance();
    std::unique_ptr<ovms::HttpRestApiHandler> handler;

    std::unique_ptr<std::thread> t;
    std::string port = "9173";

    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    const std::string endpoint = "/v1/chat/completions";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    ovms::HttpResponseComponents responseComponents;

    void SetUpServer(const char* configPath) {
        // create temp file with api key
        std::string apiKeyFile = getGenericFullPathForSrcTest("test_api_key.txt");
        std::ofstream ofs(apiKeyFile);
        std::string absoluteApiKeyPath = std::filesystem::absolute(apiKeyFile).string();
        ofs << "1234";
        ofs.close();
        randomizeAndEnsureFree(this->port);
        ::SetUpServer(this->t, this->server, this->port, configPath, 10, absoluteApiKeyPath);
        EnsureServerStartedWithTimeout(this->server, 20);
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5, "1234");
        // remove temp file with api key
        std::filesystem::remove(absoluteApiKeyPath);
    }

    void SetUp() {
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        SetUpServer(getGenericFullPathForSrcTest("/ovms/src/test/mediapipe/config_mediapipe_openai_chat_completions_mock.json").c_str());
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    void TearDown() {
        handler.reset();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
    }
};

TEST_F(HttpOpenAIHandlerAuthorizationTest, CorrectApiKey) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "messages": []
        }
    )";
    const std::string URI = "/v1/chat/completions";
    comp.headers["authorization"] = "Bearer 1234";
    std::cout << "URI" << URI << std::endl;
    std::cout << "BODY" << requestBody << std::endl;
    std::cout << "KEY" << comp.headers["authorization"] << std::endl;
    std::shared_ptr<MockedServerRequestInterface> stream = std::make_shared<MockedServerRequestInterface>();
    std::shared_ptr<MockedMultiPartParser> multiPartParser = std::make_shared<MockedMultiPartParser>();
    auto streamPtr = std::static_pointer_cast<ovms::HttpAsyncWriter>(stream);
    std::string response;
    ovms::HttpResponseComponents responseComponents;
    auto status = handler->processOpenAI("/v1/completions", comp, response, requestBody, responseComponents, streamPtr, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::OK) << status.string();
}

TEST_F(HttpOpenAIHandlerAuthorizationTest, CorrectApiKeyMissingModel) {
    std::string requestBody = R"(
        {
            "model": "gpt-missing",
            "messages": []
        }
    )";
    const std::string URI = "/v1/chat/completions";
    comp.headers["authorization"] = "Bearer 1234";
    std::cout << "URI" << URI << std::endl;
    std::cout << "BODY" << requestBody << std::endl;
    std::cout << "KEY" << comp.headers["authorization"] << std::endl;
    std::shared_ptr<MockedServerRequestInterface> stream = std::make_shared<MockedServerRequestInterface>();
    std::shared_ptr<MockedMultiPartParser> multiPartParser = std::make_shared<MockedMultiPartParser>();
    auto streamPtr = std::static_pointer_cast<ovms::HttpAsyncWriter>(stream);
    std::string response;
    ovms::HttpResponseComponents responseComponents;
    auto status = handler->processOpenAI("/v1/completions", comp, response, requestBody, responseComponents, streamPtr, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_DEFINITION_NAME_MISSING) << status.string();
}

TEST_F(HttpOpenAIHandlerAuthorizationTest, IncorrectApiKey) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "messages": []
        }
    )";
    const std::string URI = "/v1/chat/completions";
    comp.headers["authorization"] = "Bearer ABCD";
    std::shared_ptr<MockedServerRequestInterface> stream = std::make_shared<MockedServerRequestInterface>();
    std::shared_ptr<MockedMultiPartParser> multiPartParser = std::make_shared<MockedMultiPartParser>();
    auto streamPtr = std::static_pointer_cast<ovms::HttpAsyncWriter>(stream);
    std::string response;
    ovms::HttpResponseComponents responseComponents;
    auto status = handler->processOpenAI("/v1/completions", comp, response, requestBody, responseComponents, streamPtr, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::UNAUTHORIZED) << status.string();
}

TEST_F(HttpOpenAIHandlerAuthorizationTest, MissingApiKey) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "messages": []
        }
    )";
    const std::string URI = "/v1/chat/completions";
    std::shared_ptr<MockedServerRequestInterface> stream = std::make_shared<MockedServerRequestInterface>();
    std::shared_ptr<MockedMultiPartParser> multiPartParser = std::make_shared<MockedMultiPartParser>();
    auto streamPtr = std::static_pointer_cast<ovms::HttpAsyncWriter>(stream);
    std::string response;
    ovms::HttpResponseComponents responseComponents;
    auto status = handler->processOpenAI("/v1/completions", comp, response, requestBody, responseComponents, streamPtr, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::UNAUTHORIZED) << status.string();
}

TEST_F(HttpOpenAIHandlerTest, Unary) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    )";

    const std::string URI = "/v1/something";
    ASSERT_EQ(
        handler->dispatchToProcessor(URI, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    std::string expectedResponse = R"(URI: /v1/something
Key: content-type; Value: application/json
Body:

        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    
JSON Parser:
{"model":"gpt","stream":false,"messages":[]}0)";  // non-queue path: fresh graph, poller gets first packet only
    ASSERT_EQ(response, expectedResponse);
}

TEST_F(HttpOpenAIHandlerTest, UnaryWithHeaders) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    )";
    comp.headers["test1"] = "header";
    comp.headers["test2"] = "header";

    ASSERT_EQ(
        handler->dispatchToProcessor("/v1/completions/", requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    std::string expectedResponse = R"(URI: /v1/completions/
Key: content-type; Value: application/json
Key: test1; Value: header
Key: test2; Value: header
Body:

        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    
JSON Parser:
{"model":"gpt","stream":false,"messages":[]}0)";  // non-queue path: fresh graph, poller gets first packet only
    ASSERT_EQ(response, expectedResponse);
}

TEST_F(HttpOpenAIHandlerTest, Stream) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "stream": true,
            "messages": []
        }
    )";

    EXPECT_CALL(*writer, PartialReplyBegin(::testing::_)).WillOnce(testing::Invoke([](std::function<void()> fn) { fn(); }));
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(9);
    EXPECT_CALL(*writer, IsDisconnected()).Times(9);

    ASSERT_EQ(
        handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    ASSERT_EQ(response, "");
}

TEST_F(HttpOpenAIHandlerTest, ResponsesStream) {
    std::string requestBody = R"(
      {
        "model": "gpt",
        "stream": true,
        "input": "What is OpenVINO?"
      }
    )";

    EXPECT_CALL(*writer, PartialReplyBegin(::testing::_)).WillOnce(testing::Invoke([](std::function<void()> fn) { fn(); }));
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(9);
    EXPECT_CALL(*writer, IsDisconnected()).Times(9);

    ASSERT_EQ(
        handler->dispatchToProcessor("/v1/responses", requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    ASSERT_EQ(response, "");
}

TEST_F(HttpOpenAIHandlerTest, BodyNotAJson) {
    std::string requestBody = "not a json";

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::JSON_INVALID);
    ASSERT_EQ(status.string(), "The file is not valid json - Cannot parse JSON body");
}

TEST_F(HttpOpenAIHandlerTest, JsonBodyValidButNotAnObject) {
    std::string requestBody = "[1, 2, 3]";

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::JSON_INVALID);
    ASSERT_EQ(status.string(), "The file is not valid json - JSON body must be an object");
}

TEST_F(HttpOpenAIHandlerTest, JsonBodyExceedsNestingDepth_NestedObjects) {
    // Deeply nested objects: {"a":{"a":{"a":...}}} - 200 levels
    // Make it valid JSON by using key-value pairs
    std::string requestBody;
    for (int i = 0; i < 200; i++) {
        requestBody += R"({"a":)";
    }
    requestBody += "{}";
    for (int i = 0; i < 200; i++) {
        requestBody += "}";
    }

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::JSON_INVALID);
    ASSERT_EQ(status.string(), "The file is not valid json - JSON body exceeds maximum nesting depth");
}

TEST_F(HttpOpenAIHandlerTest, JsonBodyExceedsNestingDepth_NestedArrays) {
    // Deeply nested arrays inside a valid object: {"model":"m","data":[[[...]]]}
    std::string requestBody = R"({"model":"m","data":)" + std::string(200, '[') + "0" + std::string(200, ']') + "}";

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::JSON_INVALID);
    ASSERT_EQ(status.string(), "The file is not valid json - JSON body exceeds maximum nesting depth");
}

TEST_F(HttpOpenAIHandlerTest, JsonBodyExceedsComplexityLimit) {
    std::string requestBody = R"({"a":[0]})";
    auto& config = const_cast<ovms::ServerSettingsImpl&>(ovms::Config::instance().getServerSettings());
    const auto previousMaxComplexity = config.jsonMaxComplexity;
    struct JsonMaxComplexityGuard {
        ovms::ServerSettingsImpl& config;
        std::optional<size_t> previousMaxComplexity;
        ~JsonMaxComplexityGuard() {
            config.jsonMaxComplexity = previousMaxComplexity;
        }
    } restore{config, previousMaxComplexity};
    config.jsonMaxComplexity = 5;

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::JSON_COMPLEXITY_EXCEEDED);
    ASSERT_EQ(status.string(), "JSON structure exceeds the allowed complexity - JSON body exceeds maximum complexity");
}

TEST_F(HttpOpenAIHandlerTest, GraphWithANameDoesNotExist) {
    std::string requestBody = R"(
        {
            "model": "not_exist",
            "stream": false,
            "messages": []
        }
    )";

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_DEFINITION_NAME_MISSING);
}

class HttpOpenAIHandlerParsingTest : public ::testing::Test {
protected:
    rapidjson::Document doc;
    std::shared_ptr<ov::genai::Tokenizer> tokenizer = std::make_shared<ov::genai::Tokenizer>(getGenericFullPathForSrcTest("/ovms/src/test/llm_testing/mzeglars/dummy-cyclic-gpt2-ov"));

    std::shared_ptr<ovms::OpenAITextGenerationHandler> createHandler(ovms::Endpoint ep,
        const std::string& toolParserName = "", const std::string& reasoningParserName = "") {
        if (ep == ovms::Endpoint::RESPONSES) {
            return std::make_shared<ovms::OpenAIResponsesHandler>(doc, ep, std::chrono::system_clock::now(), *tokenizer, toolParserName, reasoningParserName);
        }
        return std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ep, std::chrono::system_clock::now(), *tokenizer, toolParserName, reasoningParserName);
    }

    void assertRequestWithTools(std::string providedTools, std::string toolsChoice, absl::StatusCode status = absl::StatusCode::kOk) {
        assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{}, status);
    }

    void assertRequestWithTools(std::string providedTools, std::string toolsChoice,
        std::vector<std::string> expectedToolNames, absl::StatusCode status = absl::StatusCode::kOk) {
        std::string json = R"({
    "messages": [
      {"role": "user", "content": "What is the weather like in Paris today?"},
      {"role": "assistant", "reasoning_content": null, "content": "", "tool_calls": [{"id": "chatcmpl-tool-d39b13c90f9b4d48b08c16455553dbec", "type": "function", "function": {"name": "get_weather2", "arguments": "{\"location\": \"Paris, France\"}"}}]},
      {"role": "tool", "tool_call_id": "chatcmpl-tool-d39b13c90f9b4d48b08c16455553dbec", "content": "15 degrees Celsius"}],
    "model": "llama",
    "tools": [)";
        json += providedTools;
        json += R"(],
)";
        if (toolsChoice != "") {
            json += R"("tool_choice": )";
            json += toolsChoice;
        }
        json += R"(})";

        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError()) << json;
        uint32_t maxTokensLimit = 100;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength).code(), status) << json;
        if (status == absl::StatusCode::kOk) {
            const auto& toolMap = apiHandler->getRequest().toolNameSchemaMap;
            EXPECT_EQ(toolMap.size(), expectedToolNames.size());
            for (const auto& name : expectedToolNames) {
                EXPECT_TRUE(toolMap.count(name) > 0) << "Expected tool '" << name << "' not found in toolNameSchemaMap";
            }
        }
    }
};

class HttpOpenAIHandlerCommonParsingValidationTest : public HttpOpenAIHandlerParsingTest,
                                                     public ::testing::WithParamInterface<ovms::Endpoint> {
protected:
    ovms::Endpoint endpoint() const {
        return GetParam();
    }

    std::string createRequestWithRawStreamValue(const std::string& streamRawValue) const {
        if (endpoint() == ovms::Endpoint::COMPLETIONS) {
            return std::string("{\"model\":\"llama\",\"stream\":") + streamRawValue + ",\"prompt\":\"valid prompt\"}";
        }
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"model\":\"llama\",\"stream\":") + streamRawValue + ",\"input\":\"valid prompt\"}";
        }
        return std::string("{\"model\":\"llama\",\"stream\":") + streamRawValue + ",\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}]}";
    }

    std::string createRequestWithoutModel() const {
        if (endpoint() == ovms::Endpoint::COMPLETIONS) {
            return "{\"prompt\":\"valid prompt\"}";
        }
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return "{\"input\":\"valid prompt\"}";
        }
        return "{\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}]}";
    }

    std::string createRequestWithNonStringModel() const {
        if (endpoint() == ovms::Endpoint::COMPLETIONS) {
            return "{\"model\":2,\"prompt\":\"valid prompt\"}";
        }
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return "{\"model\":2,\"input\":\"valid prompt\"}";
        }
        return "{\"model\":2,\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}]}";
    }

    std::string createRequestWithSkipSpecialTokensRawValue(const std::string& rawValue) const {
        if (endpoint() == ovms::Endpoint::COMPLETIONS) {
            return "{\"model\":\"llama\",\"prompt\":\"valid prompt\",\"skip_special_tokens\":" + rawValue + "}";
        }
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return "{\"model\":\"llama\",\"input\":\"valid prompt\",\"skip_special_tokens\":" + rawValue + "}";
        }
        return "{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}],\"skip_special_tokens\":" + rawValue + "}";
    }

    std::string createRequestWithField(const std::string& name, const std::string& rawValue) const {
        const std::string field = "\"" + name + "\":" + rawValue;
        if (endpoint() == ovms::Endpoint::COMPLETIONS) {
            return "{\"model\":\"llama\",\"prompt\":\"valid prompt\"," + field + "}";
        }
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return "{\"model\":\"llama\",\"input\":\"valid prompt\"," + field + "}";
        }
        return "{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}]," + field + "}";
    }

    // The Responses API names its token limit max_output_tokens, the other endpoints max_tokens.
    std::string tokenLimitFieldName() const {
        return endpoint() == ovms::Endpoint::RESPONSES ? "max_output_tokens" : "max_tokens";
    }
};

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, StreamFieldNotABooleanFails) {
    std::string json = createRequestWithRawStreamValue("2");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("Stream is not bool"));
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, ModelFieldMissingFails) {
    std::string json = createRequestWithoutModel();
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("model missing in request"));
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, ModelFieldNotStringFails) {
    std::string json = createRequestWithNonStringModel();
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("model is not a string"));
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, SkipSpecialTokensDefaultIsTrue) {
    std::string jsonWithoutField;
    if (endpoint() == ovms::Endpoint::COMPLETIONS) {
        jsonWithoutField = "{\"model\":\"llama\",\"prompt\":\"valid prompt\"}";
    } else if (endpoint() == ovms::Endpoint::RESPONSES) {
        jsonWithoutField = "{\"model\":\"llama\",\"input\":\"valid prompt\"}";
    } else {
        jsonWithoutField = "{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":\"valid prompt\"}]}";
    }
    doc.Parse(jsonWithoutField.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getRequest().skipSpecialTokens);
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, SkipSpecialTokensFalseNoParser) {
    std::string json = createRequestWithSkipSpecialTokensRawValue("false");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_FALSE(apiHandler->getRequest().skipSpecialTokens);
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
}

// Requesting special tokens (skip_special_tokens=false) must only affect the CONTENT/UNKNOWN
// decode mode. A tool parser whose format needs no special tokens (llama3) must keep ignoring
// them once its own phase is active, regardless of what the caller asked for.
TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, UserSpecialTokensPreferenceOnlyAppliesInContentPhase) {
    std::string json = createRequestWithSkipSpecialTokensRawValue("false");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint(), "llama3");
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});
    auto outputParser = apiHandler->getOutputParser();
    ASSERT_NE(outputParser, nullptr);

    // Still in UNKNOWN phase: the caller's preference is honoured here.
    EXPECT_TRUE(outputParser->needSpecialTokensForCurrentDecode(/*userWantsSpecialTokens=*/true));

    // Drive the parser into the tool-call phase (llama3's start tag is consumed silently).
    auto delta = outputParser->parseChunk("<|python_tag|>", {}, /*toolsAvailable=*/true, ov::genai::GenerationFinishReason::NONE);
    EXPECT_FALSE(delta.has_value());

    // llama3's tool body needs no special tokens: the phase must not inherit the user's preference.
    EXPECT_FALSE(outputParser->needSpecialTokensForCurrentDecode(/*userWantsSpecialTokens=*/true));
}

// Symmetric case: a reasoning parser whose format DOES need special tokens (gemma4) must keep
// requiring them once its own phase is active, even when the caller asked for the opposite.
TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, ReasoningParserSpecialTokenNeedIgnoresUserPreference) {
    std::string json = createRequestWithSkipSpecialTokensRawValue("true");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint(), "", "gemma4");
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});
    auto outputParser = apiHandler->getOutputParser();
    ASSERT_NE(outputParser, nullptr);

    // Drive the parser into the reasoning phase (gemma4's start tag is consumed silently).
    auto delta = outputParser->parseChunk("<|channel>thought\n", {}, /*toolsAvailable=*/false, ov::genai::GenerationFinishReason::NONE);
    EXPECT_FALSE(delta.has_value());

    // gemma4 reasoning needs special tokens visible: still required even though the caller
    // asked for skip_special_tokens=true (userWantsSpecialTokens=false).
    EXPECT_TRUE(outputParser->needSpecialTokensForCurrentDecode(/*userWantsSpecialTokens=*/false));
}

// max_tokens_limit and best_of_limit are documented as the maximum accepted value, so a request that
// asks for exactly the limit must be accepted and one above it rejected.
TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, TokenLimitEqualToConfiguredLimitIsAccepted) {
    std::string json = createRequestWithField(tokenLimitFieldName(), "100");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, TokenLimitAboveConfiguredLimitIsRejected) {
    std::string json = createRequestWithField(tokenLimitFieldName(), "101");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError(tokenLimitFieldName() + " exceeds limit provided in graph config: 100"));
}

// A null token limit means the client did not set it, so the limit from the graph config applies.
TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, TokenLimitNullFallsBackToConfiguredLimit) {
    std::string json = createRequestWithField(tokenLimitFieldName(), "null");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    ASSERT_TRUE(apiHandler->getMaxTokens().has_value());
    EXPECT_EQ(apiHandler->getMaxTokens().value(), 100);
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, HighUint32TokenLimitPreservesUnsignedValue) {
    const std::vector<std::pair<std::string, uint32_t>> cases = {
        {"2147483647", 2147483647u},
        {"2147483648", 2147483648u},
        {"4294967294", 4294967294u},
        {"4294967295", 4294967295u},
    };
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    for (const auto& [rawValue, expected] : cases) {
        SCOPED_TRACE(rawValue);
        std::string json = createRequestWithField(tokenLimitFieldName(), rawValue);
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError());
        auto apiHandler = createHandler(endpoint());

        ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
        ASSERT_TRUE(apiHandler->getMaxTokens().has_value());
        EXPECT_EQ(static_cast<uint64_t>(apiHandler->getMaxTokens().value()), static_cast<uint64_t>(expected));
    }
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, BestOfEqualToConfiguredLimitIsAccepted) {
    std::string json = createRequestWithField("best_of", "20");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 20;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, BestOfAboveConfiguredLimitIsRejected) {
    std::string json = createRequestWithField("best_of", "21");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 20;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError("best_of exceeds limit provided in graph config: 20"));
}

TEST_P(HttpOpenAIHandlerCommonParsingValidationTest, SkipSpecialTokensNotBoolFails) {
    std::string json = createRequestWithSkipSpecialTokensRawValue("\"yes\"");
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = createHandler(endpoint());

    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError("skip_special_tokens is not a bool"));
}

INSTANTIATE_TEST_SUITE_P(
    CommonParsingValidation,
    HttpOpenAIHandlerCommonParsingValidationTest,
    ::testing::Values(ovms::Endpoint::CHAT_COMPLETIONS, ovms::Endpoint::COMPLETIONS, ovms::Endpoint::RESPONSES),
    [](const testing::TestParamInfo<ovms::Endpoint>& info) {
        switch (info.param) {
        case ovms::Endpoint::CHAT_COMPLETIONS:
            return "ChatCompletions";
        case ovms::Endpoint::COMPLETIONS:
            return "Completions";
        case ovms::Endpoint::RESPONSES:
            return "Responses";
        default:
            return "Unknown";
        }
    });

class HttpOpenAIHandlerChatAndResponsesParsingTest : public HttpOpenAIHandlerParsingTest,
                                                     public ::testing::WithParamInterface<ovms::Endpoint> {
protected:
    ovms::Endpoint endpoint() const {
        return GetParam();
    }

    std::string createTextRequest(const std::string& text, const std::string& extraJsonFields = "") const {
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"model\":\"llama\",\"input\":\"") + text + "\"" + extraJsonFields + "}";
        }
        return std::string("{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":\"") + text + "\"}]" + extraJsonFields + "}";
    }

    std::string createMultimodalRequestWithImageUrl(const std::string& dataUrl) const {
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"model\":\"llama\",\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"what is in this image?\"},{\"type\":\"input_image\",\"image_url\":\"") + dataUrl + "\"}]}] }";
        }
        return std::string("{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"what is in this image?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"") + dataUrl + "\"}}]}]}";
    }

    // Builds a single image content item in the natural shape for the current endpoint.
    std::string formatImageContentItem(const std::string& url) const {
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"type\":\"input_image\",\"image_url\":\"") + url + "\"}";
        }
        return std::string("{\"type\":\"image_url\",\"image_url\":{\"url\":\"") + url + "\"}}";
    }

    std::string formatTextContentItem(const std::string& text) const {
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"type\":\"input_text\",\"text\":\"") + text + "\"}";
        }
        return std::string("{\"type\":\"text\",\"text\":\"") + text + "\"}";
    }

    // Builds a multimodal request whose single user message has the given content items
    // (already formatted by formatTextContentItem / formatImageContentItem).
    std::string createMultimodalRequestFromItems(const std::vector<std::string>& items) const {
        std::string contentArray = "[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0)
                contentArray += ",";
            contentArray += items[i];
        }
        contentArray += "]";
        if (endpoint() == ovms::Endpoint::RESPONSES) {
            return std::string("{\"model\":\"llama\",\"input\":[{\"role\":\"user\",\"content\":") + contentArray + "}]}";
        }
        return std::string("{\"model\":\"llama\",\"messages\":[{\"role\":\"user\",\"content\":") + contentArray + "}]}";
    }

    // Builds an image-only (no text) request.
    std::string createImageOnlyRequest(const std::string& url) const {
        return createMultimodalRequestFromItems({formatImageContentItem(url)});
    }

    // Builds a request with multiple images interleaved with one text item in the same user turn.
    std::string createMultipleImagesRequest(const std::vector<std::string>& urls) const {
        std::vector<std::string> items;
        items.push_back(formatTextContentItem("what is in these images?"));
        for (const auto& u : urls) {
            items.push_back(formatImageContentItem(u));
        }
        return createMultimodalRequestFromItems(items);
    }

    std::string createToolRequest(const std::string& toolChoiceJson) const {
        std::string base = createTextRequest("What is the weather like in Boston today?", ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_current_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"}},\"required\":[\"location\"]}}}]");
        if (toolChoiceJson.empty()) {
            return base;
        }
        base.pop_back();  // remove trailing '}'
        base += ",\"tool_choice\":" + toolChoiceJson + "}";
        return base;
    }

    std::shared_ptr<ovms::OpenAITextGenerationHandler> parseCurrentRequest(const std::string& json) {
        return parseCurrentRequest(json, "", "");
    }

    std::shared_ptr<ovms::OpenAITextGenerationHandler> parseCurrentRequest(const std::string& json,
        const std::string& toolParserName, const std::string& reasoningParserName) {
        doc.Parse(json.c_str());
        if (doc.HasParseError()) {
            ADD_FAILURE() << "Failed to parse JSON: " << json;
            return nullptr;
        }
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        auto apiHandler = createHandler(endpoint(), toolParserName, reasoningParserName);
        auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
        if (!status.ok()) {
            ADD_FAILURE() << "parseRequest failed: " << status << " for JSON: " << json;
            return nullptr;
        }
        return apiHandler;
    }

    std::string responseFormatRequest(const std::string& extraFields) const {
        return createTextRequest("Is 7 prime?",
            R"(,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}}})" + extraFields);
    }

    // Parses the request with media-auth parameters plumbed through parseRequest. Returns
    // the handler (regardless of status) and the parse status separately so that both
    // success and failure cases can assert on the resulting status.
    absl::Status parseCurrentRequestWithMediaAuth(
        std::shared_ptr<ovms::OpenAIApiHandler>& outHandler,
        const std::string& json,
        std::optional<std::string> allowedLocalMediaPath = std::nullopt,
        std::optional<std::vector<std::string>> allowedMediaDomains = std::nullopt) {
        doc.Parse(json.c_str());
        if (doc.HasParseError()) {
            outHandler.reset();
            return absl::InvalidArgumentError("json parse error");
        }
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        outHandler = createHandler(endpoint());
        return outHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength,
            std::move(allowedLocalMediaPath), std::move(allowedMediaDomains));
    }
};

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ResponseFormatContinuesImplicitReasoningBeforeFinalAnswer) {
    auto apiHandler = parseCurrentRequest(responseFormatRequest(""), "qwen3coder", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "qwen3coder", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    ov::genai::GenerationConfig generationConfig;
    ASSERT_FALSE(generationConfig.structured_output_config.has_value());
    const std::string promptText = "<|im_start|>assistant\n<think>\n";
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    builder.build(std::get<ovms::ConversationRequest>(*requestResult), reasoningContext, "qwen3", *tokenizer);
    generationConfig = builder.getConfig();
    const auto& config = generationConfig.structured_output_config;
    ASSERT_TRUE(config.has_value());
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& structuralTag = std::get<SOC::StructuralTag>(*config->structural_tags_config);
    const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(structuralTag);
    ASSERT_EQ(sequence->elements.size(), 2);
    const auto reasoning = std::get<std::shared_ptr<SOC::Tag>>(sequence->elements[0]);
    EXPECT_TRUE(reasoning->begin.empty());
    EXPECT_EQ(reasoning->end, "</think>");
    EXPECT_TRUE(std::holds_alternative<SOC::AnyText>(reasoning->content));
    rapidjson::Document answer;
    answer.Parse(std::get<std::string>(sequence->elements[1]).c_str());
    ASSERT_FALSE(answer.HasParseError());
    EXPECT_STREQ(answer["type"].GetString(), "json_schema");
    EXPECT_TRUE(answer["json_schema"].HasMember("properties"));
    EXPECT_FALSE(answer["json_schema"].HasMember("schema"));
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
    apiHandler->initOutputParser(reasoningContext);
    ASSERT_NE(apiHandler->getOutputParser(), nullptr);
    const auto delta = apiHandler->getOutputParser()->parseChunk("thinking", {}, false, ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(delta.has_value());
    EXPECT_TRUE(std::holds_alternative<ovms::ReasoningDelta>(*delta));
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ResponseFormatAllowsExplicitReasoningOrDirectAnswer) {
    auto apiHandler = parseCurrentRequest(responseFormatRequest(""), "", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const std::string promptText = "<|im_start|>assistant\n";
    ov::genai::GenerationConfig generationConfig;
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    builder.build(std::get<ovms::ConversationRequest>(*requestResult), reasoningContext, "qwen3", *tokenizer);
    generationConfig = builder.getConfig();
    ASSERT_TRUE(generationConfig.structured_output_config.has_value());
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& structuralTag = std::get<SOC::StructuralTag>(*generationConfig.structured_output_config->structural_tags_config);
    const auto alternatives = std::get<std::shared_ptr<SOC::Union>>(structuralTag);
    ASSERT_EQ(alternatives->elements.size(), 2);
    EXPECT_TRUE(std::holds_alternative<std::string>(alternatives->elements[0]));
    const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(alternatives->elements[1]);
    const auto reasoning = std::get<std::shared_ptr<SOC::Tag>>(sequence->elements[0]);
    EXPECT_EQ(reasoning->begin, "<think>");
    EXPECT_EQ(reasoning->end, "</think>");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ResponseFormatUnchangedWhenThinkingDisabledOrCompleted) {
    for (const std::string& prompt : {std::string("<|im_start|>assistant\n"), std::string("<|im_start|>assistant\n<think>\n\n</think>\n\n")}) {
        const bool completedPrompt = prompt.find("</think>") != std::string::npos;
        auto apiHandler = parseCurrentRequest(responseFormatRequest(
                                                  completedPrompt ? "" : R"(,"chat_template_kwargs":{"enable_thinking":false})"),
            "", "qwen3");
        ASSERT_NE(apiHandler, nullptr);
        EXPECT_EQ(apiHandler->getRequest().enableThinking.has_value(), !completedPrompt);
        ovms::GenerationConfigBuilder builder{{}, "", false, ovms::DecodingMethod::STANDARD};
        auto requestResult = apiHandler->extractRequest();
        ASSERT_TRUE(requestResult.ok()) << requestResult.status();
        ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
        const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
        ov::genai::GenerationConfig generationConfig;
        const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), prompt);
        builder.build(conversation, reasoningContext, "qwen3", *tokenizer);
        generationConfig = builder.getConfig();
        ASSERT_TRUE(generationConfig.structured_output_config.has_value());
        using SOC = ov::genai::StructuredOutputConfig;
        const auto& structuralTag = std::get<SOC::StructuralTag>(*generationConfig.structured_output_config->structural_tags_config);
        EXPECT_EQ(std::get<std::string>(structuralTag), *apiHandler->getRequest().responseFormat);
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, InputExtractionDoesNotConfigureGeneration) {
    auto apiHandler = parseCurrentRequest(responseFormatRequest(""), "", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ReasoningEnvelopeDoesNotRestoreInvalidResponseFormat) {
    auto apiHandler = parseCurrentRequest(createTextRequest("Is 7 prime?",
                                              R"(,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"my_integer"}}})"),
        "", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const std::string promptText = "<|im_start|>assistant\n<think>\n";
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    builder.build(std::get<ovms::ConversationRequest>(*requestResult), reasoningContext, "qwen3", *tokenizer);
    const auto generationConfig = builder.getConfig();
    EXPECT_FALSE(generationConfig.structured_output_config.has_value());
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ReasoningEnvelopePreservesNonJsonFinalAnswerFormat) {
    auto apiHandler = parseCurrentRequest(createTextRequest("Is 7 prime?",
                                              R"(,"response_format":{"type":"const_string","value":"answer"})"),
        "", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const std::string promptText = "<|im_start|>assistant\n<think>\n";
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    builder.build(std::get<ovms::ConversationRequest>(*requestResult), reasoningContext, "qwen3", *tokenizer);
    const auto generationConfig = builder.getConfig();
    ASSERT_TRUE(generationConfig.structured_output_config.has_value());
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& structuralTag = std::get<SOC::StructuralTag>(*generationConfig.structured_output_config->structural_tags_config);
    const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(structuralTag);
    ASSERT_EQ(sequence->elements.size(), 2);
    rapidjson::Document answer;
    answer.Parse(std::get<std::string>(sequence->elements[1]).c_str());
    ASSERT_FALSE(answer.HasParseError());
    EXPECT_STREQ(answer["type"].GetString(), "const_string");
    EXPECT_STREQ(answer["value"].GetString(), "answer");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, RequiredToolChoiceRejectsResponseFormat) {
    auto apiHandler = parseCurrentRequest(responseFormatRequest(
                                              R"(,"tools":[{"type":"function","function":{"name":"clock"}}],"tool_choice":"required")"),
        "hermes3", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "hermes3", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const std::string promptText = "<|im_start|>assistant\n<think>\n";
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    EXPECT_THROW(builder.build(std::get<ovms::ConversationRequest>(*requestResult), reasoningContext, "qwen3", *tokenizer), ovms::ToolGuidanceRequestError);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ReasoningEnvelopePrecedesRequiredToolGrammar) {
    auto apiHandler = parseCurrentRequest(createTextRequest("Is 7 prime?",
                                              R"(,"tools":[{"type":"function","function":{"name":"clock"}}],"tool_choice":"required")"),
        "hermes3", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "hermes3", false, ovms::DecodingMethod::STANDARD};
    auto result = apiHandler->extractRequest();
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*result));
    const std::string promptText = "<|im_start|>assistant\n<think>\n";
    const auto reasoningContext = ovms::determineModelGenerationContext(ovms::getDefaultReasoningParsingConfig("qwen3"), promptText);
    builder.build(std::get<ovms::ConversationRequest>(*result), reasoningContext, "qwen3", *tokenizer);
    const auto generationConfig = builder.getConfig();
    ASSERT_TRUE(generationConfig.structured_output_config.has_value());
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& structuralTag = std::get<SOC::StructuralTag>(*generationConfig.structured_output_config->structural_tags_config);
    const auto sequence = std::get<std::shared_ptr<SOC::Concat>>(structuralTag);
    ASSERT_EQ(sequence->elements.size(), 2);
    const auto reasoning = std::get<std::shared_ptr<SOC::Tag>>(sequence->elements[0]);
    EXPECT_TRUE(reasoning->begin.empty());
    EXPECT_EQ(reasoning->end, "</think>");
    EXPECT_TRUE(std::holds_alternative<SOC::AnyText>(reasoning->content));
    const auto toolGrammar = std::get<std::shared_ptr<SOC::TriggeredTags>>(sequence->elements[1]);
    ASSERT_EQ(toolGrammar->triggers, std::vector<std::string>{"<tool_call>"});
    EXPECT_TRUE(toolGrammar->at_least_one);
    EXPECT_FALSE(toolGrammar->stop_after_first);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ResponseFormatWithoutParsersKeepsDirectContentPath) {
    auto apiHandler = parseCurrentRequest(responseFormatRequest(""));
    ASSERT_NE(apiHandler, nullptr);
    ovms::GenerationConfigBuilder builder{{}, "", false, ovms::DecodingMethod::STANDARD};
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    builder.build(std::get<ovms::ConversationRequest>(*requestResult), {}, "", *tokenizer);
    const auto generationConfig = builder.getConfig();
    apiHandler->initOutputParser({});
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
    ASSERT_TRUE(generationConfig.structured_output_config.has_value());
    using SOC = ov::genai::StructuredOutputConfig;
    const auto& structuralTag = std::get<SOC::StructuralTag>(*generationConfig.structured_output_config->structural_tags_config);
    EXPECT_EQ(std::get<std::string>(structuralTag), *apiHandler->getRequest().responseFormat);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ThinkingSettingIsParsedAfterReasoningEffortNormalization) {
    const std::string extra = endpoint() == ovms::Endpoint::RESPONSES ? R"(,"reasoning":{"effort":"none"})" : R"(,"reasoning_effort":"none")";
    auto apiHandler = parseCurrentRequest(createTextRequest("hello", extra), "hermes3", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    ASSERT_TRUE(apiHandler->getRequest().enableThinking.has_value());
    EXPECT_FALSE(*apiHandler->getRequest().enableThinking);
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, UnspecifiedThinkingSettingRemainsUnset) {
    auto apiHandler = parseCurrentRequest(createTextRequest("hello"), "hermes3", "qwen3");
    ASSERT_NE(apiHandler, nullptr);
    EXPECT_FALSE(apiHandler->getRequest().enableThinking.has_value());
    EXPECT_EQ(apiHandler->getOutputParser(), nullptr);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ExplicitThinkingSettingOverridesReasoningEffort) {
    const std::string effort = endpoint() == ovms::Endpoint::RESPONSES ? R"(,"reasoning":{"effort":"high"})" : R"(,"reasoning_effort":"high")";
    auto apiHandler = parseCurrentRequest(createTextRequest("hello",
        effort + R"(,"chat_template_kwargs":{"enable_thinking":false})"));
    ASSERT_NE(apiHandler, nullptr);
    ASSERT_TRUE(apiHandler->getRequest().enableThinking.has_value());
    EXPECT_FALSE(*apiHandler->getRequest().enableThinking);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, OmittedToolParametersBecomeEmptyObjectSchema) {
    for (const std::string& tools : {
             std::string(R"(,"tools":[{"type":"function","function":{"name":"clock"}}])"),
             std::string(R"(,"tools":[{"type":"function","name":"clock"}])")}) {
        auto apiHandler = parseCurrentRequest(createTextRequest("What time is it?", tools));
        ASSERT_NE(apiHandler, nullptr);
        const auto& schemas = apiHandler->getRequest().toolNameSchemaMap;
        ASSERT_EQ(schemas.size(), 1);
        const auto& schema = schemas.at("clock");
        ASSERT_NE(schema.rapidjsonRepr, nullptr);
        EXPECT_STREQ((*schema.rapidjsonRepr)["type"].GetString(), "object");
        EXPECT_TRUE((*schema.rapidjsonRepr)["properties"].ObjectEmpty());
        EXPECT_FALSE((*schema.rapidjsonRepr)["additionalProperties"].GetBool());
        rapidjson::Document serialized;
        serialized.Parse(schema.stringRepr.c_str());
        ASSERT_FALSE(serialized.HasParseError());
        EXPECT_EQ(serialized, *schema.rapidjsonRepr);
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ExplicitToolParametersArePreserved) {
    auto apiHandler = parseCurrentRequest(createTextRequest("What time is it?",
        R"(,"tools":[{"type":"function","function":{"name":"clock","parameters":{"type":"object","additionalProperties":true}}}])"));
    ASSERT_NE(apiHandler, nullptr);
    const auto& schema = apiHandler->getRequest().toolNameSchemaMap.at("clock");
    ASSERT_NE(schema.rapidjsonRepr, nullptr);
    EXPECT_TRUE((*schema.rapidjsonRepr)["additionalProperties"].GetBool());
    EXPECT_FALSE(schema.rapidjsonRepr->HasMember("properties"));
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingTextInputCreatesUserChatMessage) {
    std::string json = createTextRequest("What is OpenVINO?");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    ASSERT_TRUE(chatHistory[0].contains("role"));
    ASSERT_TRUE(chatHistory[0].contains("content"));
    EXPECT_EQ(chatHistory[0]["role"], "user");
    EXPECT_EQ(chatHistory[0]["content"], "What is OpenVINO?");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingTokenLimitSetsMaxTokens) {
    std::string tokenField = endpoint() == ovms::Endpoint::RESPONSES ? "max_output_tokens" : "max_completion_tokens";
    std::string json = createTextRequest("valid prompt", ",\"" + tokenField + "\":7");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    EXPECT_TRUE(apiHandler->getMaxTokens().has_value());
    EXPECT_EQ(apiHandler->getMaxTokens().value(), 7);
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingHighUint32TokenLimitPreservesUnsignedValue) {
    const std::string tokenField = endpoint() == ovms::Endpoint::RESPONSES ? "max_output_tokens" : "max_completion_tokens";
    const std::vector<std::pair<std::string, uint32_t>> cases = {
        {"2147483648", 2147483648u},
        {"4294967294", 4294967294u},
        {"4294967295", 4294967295u},
    };
    for (const auto& [rawValue, expected] : cases) {
        SCOPED_TRACE(rawValue);
        std::string json = createTextRequest("valid prompt", ",\"" + tokenField + "\":" + rawValue);
        auto apiHandler = parseCurrentRequest(json);
        ASSERT_NE(apiHandler, nullptr);
        ASSERT_TRUE(apiHandler->getMaxTokens().has_value());
        EXPECT_EQ(static_cast<uint64_t>(apiHandler->getMaxTokens().value()), static_cast<uint64_t>(expected));
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingFunctionToolsWithAutoChoiceSucceeds) {
    std::string json = createToolRequest("\"auto\"");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    EXPECT_TRUE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "auto");
    EXPECT_FALSE(apiHandler->getRequest().toolChoiceFunctionName.has_value());
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingToolChoiceFunctionObjectSucceeds) {
    std::string json = createToolRequest("{\"type\":\"function\",\"function\":{\"name\":\"get_current_weather\"}}");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    EXPECT_TRUE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "get_current_weather");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingToolChoiceNoneRemovesTools) {
    std::string json = createToolRequest("\"none\"");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    EXPECT_FALSE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "none");
    EXPECT_FALSE(apiHandler->getRequest().toolChoiceFunctionName.has_value());
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, RequiredAndNamedChoicesWithoutToolsFail) {
    for (const std::string choice : {R"("required")", R"({"type":"function","function":{"name":"weather"}})", R"({"type":"function","name":"weather"})"}) {
        for (const std::string tools : {"", R"(,"tools":null)", R"(,"tools":[])"}) {
            SCOPED_TRACE(choice + tools);
            const std::string json = createTextRequest("hi", ",\"tool_choice\":" + choice + tools);
            doc.Parse(json.c_str());
            ASSERT_FALSE(doc.HasParseError());
            auto apiHandler = createHandler(endpoint());
            const auto status = apiHandler->parseRequest(std::nullopt, 0, std::nullopt);
            EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
        }
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, UnknownAndEmptyNamedToolChoicesFail) {
    for (const std::string choice : {
             R"({"type":"function","function":{"name":"unknown"}})",
             R"({"type":"function","name":"unknown"})",
             R"({"type":"function","function":{"name":""}})",
             R"({"type":"function","name":""})"}) {
        SCOPED_TRACE(choice);
        const std::string json = createToolRequest(choice);
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError());
        auto apiHandler = createHandler(endpoint());
        const auto status = apiHandler->parseRequest(std::nullopt, 0, std::nullopt);
        EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, PolicyWordsRemainValidNamedFunctions) {
    for (const std::string name : {"auto", "none", "required"}) {
        for (const bool flatChoice : {false, true}) {
            SCOPED_TRACE(name + (flatChoice ? " flat" : " nested"));
            const std::string choice = flatChoice
                                           ? R"({"type":"function","name":")" + name + R"("})"
                                           : R"({"type":"function","function":{"name":")" + name + R"("}})";
            const std::string tools = R"(,"tools":[{"type":"function","function":{"name":")" + name +
                                      R"("}},{"type":"function","function":{"name":"other"}}])";
            auto apiHandler = parseCurrentRequest(createTextRequest("hi", ",\"tool_choice\":" + choice + tools));
            ASSERT_NE(apiHandler, nullptr);
            const auto& request = apiHandler->getRequest();
            EXPECT_EQ(request.toolChoice, ovms::ToolChoiceMode::NamedFunction);
            ASSERT_TRUE(request.toolChoiceFunctionName.has_value());
            EXPECT_EQ(request.toolChoiceFunctionName.value(), name);
            ASSERT_EQ(request.toolNameSchemaMap.size(), 1);
            EXPECT_EQ(request.toolNameSchemaMap.count(name), 1);
            EXPECT_TRUE(apiHandler->areToolsAvailable());
            ASSERT_EQ(doc["tools"].Size(), 1);

            auto requestResult = apiHandler->extractRequest();
            ASSERT_TRUE(requestResult.ok()) << requestResult.status();
            ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
            const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
            ovms::GenerationConfigBuilder builder{{}, "hermes3", false, ovms::DecodingMethod::STANDARD};
            builder.configureStructuredGeneration(conversation.options.guidance, ovms::getChatTemplateEnableThinking(conversation.chatHistory), ovms::PreparedToolInputs::fromChatHistory(conversation.chatHistory, conversation.options.toolCalling), {}, "");
            const auto& config = builder.getConfig();
            ASSERT_TRUE(config.structured_output_config.has_value());
            using SOC = ov::genai::StructuredOutputConfig;
            const auto& structuralTag = std::get<SOC::StructuralTag>(*config.structured_output_config->structural_tags_config);
            const auto tags = std::get<std::shared_ptr<SOC::TriggeredTags>>(structuralTag);
            EXPECT_TRUE(tags->at_least_one);
            EXPECT_TRUE(tags->stop_after_first);
            ASSERT_EQ(tags->tags.size(), 1);
            EXPECT_NE(tags->tags.front().begin.find("\"" + name + "\""), std::string::npos);

            if (endpoint() == ovms::Endpoint::RESPONSES) {
                const std::vector<ovms::Delta> deltas{ovms::ContentDelta{"answer"}};
                rapidjson::Document response;
                response.Parse(apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP).c_str());
                ASSERT_FALSE(response.HasParseError());
                ASSERT_TRUE(response["tool_choice"].IsObject());
                EXPECT_STREQ(response["tool_choice"]["type"].GetString(), "function");
                EXPECT_STREQ(response["tool_choice"]["name"].GetString(), name.c_str());
            }
        }
    }
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingMultimodalInputImageSucceeds) {
    const std::string base64Image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";
    std::string json = createMultimodalRequestWithImageUrl(base64Image);
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    // Image decoding is deferred to ImageDecodingProcessor; imageHistory is no longer populated.
    // The content array with image_url is preserved in chatHistory.
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1u);
    auto content = chatHistory[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageOnlyNoTextSucceeds) {
    const std::string base64Image = "data:image/jpeg;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGIy+/oREAAA//8DiQIftNKCRwAAAABJRU5ErkJggg==";
    std::string json = createImageOnlyRequest(base64Image);
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingMultipleImagesInOneTurnSucceeds) {
    const std::string base64Image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";
    std::string json = createMultipleImagesRequest({base64Image, base64Image, base64Image});
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);

    // Image decoding is deferred; imageHistory is no longer populated.
    // The content array (1 text + 3 images) is preserved in chatHistory.
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1u);
    auto content = chatHistory[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content.size(), 4u);  // 1 text + 3 image_url entries
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "image_url");
    EXPECT_EQ(content[2]["type"].as_string().value_or(""), "image_url");
    EXPECT_EQ(content[3]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageEmptyUrlPreservedInChatHistory) {
    // Image loading is deferred to ImageDecodingProcessor; the handler only validates structure.
    // An empty URL passes structural validation and is preserved in chatHistory.
    std::string json = createImageOnlyRequest("");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
    EXPECT_EQ(content[0]["image_url"]["url"].as_string().value_or("MISSING"), "");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageMalformedBase64PreservedInChatHistory) {
    // Malformed base64 is not validated at parse time; decoding happens in ImageDecodingProcessor.
    std::string json = createImageOnlyRequest("data:image/png;base64,NOT_BASE64!@#");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageStringWithNoMimePrefixPreservedInChatHistory) {
    // Without a "data:..." prefix the URL is treated as a local filesystem path
    // at decode time. The handler no longer rejects at parse; ImageDecodingProcessor handles it.
    std::string json = createImageOnlyRequest("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageLocalFilesystemPreservesUrlInChatHistory) {
    // Image loading from local filesystem is deferred to ImageDecodingProcessor.
    // The handler now just preserves the URL in chatHistory.
    const std::string imageUrl = getGenericFullPathForSrcTest("/ovms/src/test/binaryutils/rgb.jpg");
    std::string json = createImageOnlyRequest(imageUrl);
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
    EXPECT_FALSE(content[0]["image_url"]["url"].as_string().value_or("").empty());
}

TEST_P(HttpOpenAIHandlerChatAndResponsesParsingTest, ParsingImageUrlNotInAllowedDomainsPreservesUrlInChatHistory) {
    // Domain validation is deferred to ImageDecodingProcessor; handler just preserves URL.
    std::string json = createImageOnlyRequest("http://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/main/demos/common/static/images/zebra.jpeg");
    auto apiHandler = parseCurrentRequest(json);
    ASSERT_NE(apiHandler, nullptr);
    auto content = apiHandler->getChatHistory()[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "image_url");
}

INSTANTIATE_TEST_SUITE_P(
    ChatAndResponses,
    HttpOpenAIHandlerChatAndResponsesParsingTest,
    ::testing::Values(ovms::Endpoint::CHAT_COMPLETIONS, ovms::Endpoint::RESPONSES),
    [](const testing::TestParamInfo<ovms::Endpoint>& info) {
        switch (info.param) {
        case ovms::Endpoint::CHAT_COMPLETIONS:
            return "ChatCompletions";
        case ovms::Endpoint::RESPONSES:
            return "Responses";
        default:
            return "Unknown";
        }
    });

// Test helper: wraps the old serializeStreamingChunk(string, reason) behaviour for migration period.
// Calls outputParser->parseChunk when a parser is present; otherwise builds a trivial content delta.
static std::string serializeStreamingChunkFromText(ovms::OpenAIApiHandler& handler,
    const std::string& text,
    ov::genai::GenerationFinishReason finishReason) {
    const auto& outputParser = handler.getOutputParser();
    if (outputParser != nullptr) {
        auto parsed = outputParser->parseChunk(text, {}, handler.areToolsAvailable(), finishReason);
        if (!parsed.has_value()) {
            if (finishReason == ov::genai::GenerationFinishReason::NONE)
                return "";
            return handler.serializeStreamingChunk(ovms::FinishDelta{}, finishReason);
        }
        return handler.serializeStreamingChunk(std::move(*parsed), finishReason);
    }
    ovms::Delta delta = text.empty() ? ovms::Delta{ovms::FinishDelta{}} : ovms::Delta{ovms::ContentDelta{text}};
    return handler.serializeStreamingChunk(std::move(delta), finishReason);
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkReturnsIntermediateNullAndFinallyToolCallsFinishReason) {
    std::string json = R"({
    "model": "llama",
    "stream": true,
    "messages": [{"role": "user", "content": "What is weather?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_humidity",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          }
        }
      }
    }]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, "hermes3");
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});

    std::vector<std::pair<std::string, ov::genai::GenerationFinishReason>> stream = {
        {"<tool_call>", ov::genai::GenerationFinishReason::NONE},
        {"{\"name\":", ov::genai::GenerationFinishReason::NONE},
        {" \"get", ov::genai::GenerationFinishReason::NONE},
        {"_humidity\",", ov::genai::GenerationFinishReason::NONE},
        {" \"arguments\":", ov::genai::GenerationFinishReason::NONE},
        {" {\"location\":", ov::genai::GenerationFinishReason::NONE},
        {" \"Paris\"}}", ov::genai::GenerationFinishReason::NONE},
        {"</tool_call>", ov::genai::GenerationFinishReason::STOP},
    };

    std::vector<std::string> serializedChunks;
    for (const auto& [chunk, finishReason] : stream) {
        std::string serialized = serializeStreamingChunkFromText(*apiHandler, chunk, finishReason);
        if (!serialized.empty()) {
            serializedChunks.push_back(serialized);
        }
    }
    ASSERT_FALSE(serializedChunks.empty());
    const std::string& lastChunk = serializedChunks.back();
    ASSERT_NE(lastChunk.find("\"tool_calls\""), std::string::npos) << lastChunk;
    ASSERT_NE(lastChunk.find("\"finish_reason\":\"tool_calls\""), std::string::npos) << lastChunk;
    // Verify that intermediate chunks with NONE finish_reason are serialized correctly
    ASSERT_GE(serializedChunks.size(), 2u);
    for (size_t i = 0; i + 1 < serializedChunks.size(); ++i) {
        const std::string& chunkStr = serializedChunks[i];
        ASSERT_NE(chunkStr.find("\"finish_reason\":null"), std::string::npos) << chunkStr;
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkReturnsToolCallsFinishReasonWhenEmptyChunkFollowsToolCall) {
    std::string json = R"({
    "model": "llama",
    "stream": true,
    "messages": [{"role": "user", "content": "What is weather?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_humidity",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          }
        }
      }
    }]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, "hermes3");
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});

    // Simulate scenario where tool call completes with NONE finish reason, then an empty chunk arrives with STOP
    std::vector<std::pair<std::string, ov::genai::GenerationFinishReason>> stream = {
        {"<tool_call>", ov::genai::GenerationFinishReason::NONE},
        {"{\"name\":", ov::genai::GenerationFinishReason::NONE},
        {" \"get", ov::genai::GenerationFinishReason::NONE},
        {"_humidity\",", ov::genai::GenerationFinishReason::NONE},
        {" \"arguments\":", ov::genai::GenerationFinishReason::NONE},
        {" {\"location\":", ov::genai::GenerationFinishReason::NONE},
        {" \"Paris\"}}", ov::genai::GenerationFinishReason::NONE},
        {"</tool_call>", ov::genai::GenerationFinishReason::NONE},
        {"", ov::genai::GenerationFinishReason::STOP},
    };

    std::vector<std::string> serializedChunks;
    for (const auto& [chunk, finishReason] : stream) {
        std::string serialized = serializeStreamingChunkFromText(*apiHandler, chunk, finishReason);
        if (!serialized.empty()) {
            serializedChunks.push_back(serialized);
        }
    }
    ASSERT_FALSE(serializedChunks.empty());
    const std::string& lastChunk = serializedChunks.back();
    ASSERT_NE(lastChunk.find("\"finish_reason\":\"tool_calls\""), std::string::npos) << lastChunk;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkAlwaysIncludesDeltaField) {
    // Verify that when parsedDelta has no "delta" member (empty Document from
    // flush_chunk when generation ended on a swallowed token), the serialized
    // chunk still contains "delta":{} — required by the OpenAI API spec.
    std::string json = R"({
    "model": "llama",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello"}]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, std::string{});
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Simulate an empty Document (no "delta" member) with a finish reason — this
    std::string serialized = apiHandler->serializeStreamingChunk(ovms::FinishDelta{}, ov::genai::GenerationFinishReason::LENGTH);

    ASSERT_NE(serialized.find("\"delta\":{}"), std::string::npos) << "Expected empty delta object in: " << serialized;
    ASSERT_NE(serialized.find("\"finish_reason\":\"length\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, textStreamerKeepsLogprobsWithDelayedTokens) {
    const std::string text = "Alpha beta gamma delta\nOne two three four \xc3\xa9";
    const auto tensor = tokenizer->encode(text, ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> ids(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    ASSERT_GT(ids.size(), 3);
    std::vector<float> scores;
    for (size_t i = 0; i < ids.size(); ++i)
        scores.push_back(-0.1f * static_cast<float>(i + 1));

    std::string emittedText;
    std::vector<ovms::TokenLogprob> emittedLogprobs;
    ovms::OVMSTextStreamer streamer(*tokenizer, nullptr, false, [&](ovms::Delta delta, bool) {
            if (const auto* content = std::get_if<ovms::ContentDelta>(&delta)) {
                emittedText += content->text;
                emittedLogprobs.insert(emittedLogprobs.end(), content->logprobs.begin(), content->logprobs.end());
            }
            return ov::genai::StreamingStatus::RUNNING; }, ov::AnyMap{});
    for (size_t i = 0; i < ids.size();) {
        const size_t count = std::min<size_t>(i % 2 + 1, ids.size() - i);
        const std::vector<int64_t> batch(ids.begin() + i, ids.begin() + i + count);
        const std::vector<float> batchScores(scores.begin() + i, scores.begin() + i + count);
        ASSERT_EQ(streamer.write(batch, batchScores), ov::genai::StreamingStatus::RUNNING);
        i += count;
    }
    EXPECT_FALSE(emittedLogprobs.empty());
    streamer.end();

    EXPECT_EQ(emittedText, tokenizer->decode(ids));
    ASSERT_EQ(emittedLogprobs.size(), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(emittedLogprobs[i].tokenId, ids[i]);
        EXPECT_FLOAT_EQ(emittedLogprobs[i].logprob, scores[i]);
    }
}

class SplitUtf8TextStreamerTest : public HttpOpenAIHandlerParsingTest {
protected:
    const std::string grinningFace = "\xf0\x9f\x98\x80";      // 😀 (U+1F600)
    const std::string replacementCharacter = "\xef\xbf\xbd";  // � (U+FFFD), used for incomplete UTF-8. NOLINT(readability/utf8)
    static constexpr int64_t prefixTokenId = 51;              // GPT-2 token for "T".
    static constexpr float tokenLogprob = -0.5f;
    std::vector<int64_t> group;
    std::vector<ovms::ContentDelta> chunks;
    std::unique_ptr<ovms::OVMSTextStreamer> streamer;

    void SetUp() override {
        const auto& vocab = tokenizer->get_vocab_vector();
        for (const char byte : grinningFace) {
            const auto token = std::find(vocab.begin(), vocab.end(), std::string(1, byte));
            ASSERT_NE(token, vocab.end());
            group.push_back(static_cast<int64_t>(token - vocab.begin()));
        }
        ASSERT_EQ(tokenizer->decode(group), grinningFace);
        for (size_t i = 1; i < group.size(); ++i) {
            const std::vector<int64_t> prefix(group.begin(), group.begin() + i);
            ASSERT_TRUE(tokenizer->decode(prefix).ends_with(replacementCharacter));
        }
        ASSERT_EQ(tokenizer->decode(std::vector<int64_t>{prefixTokenId}), "T");
        streamer = std::make_unique<ovms::OVMSTextStreamer>(*tokenizer, nullptr, false, [&](ovms::Delta delta, bool) {
                if (auto* content = std::get_if<ovms::ContentDelta>(&delta))
                    chunks.push_back(std::move(*content));
                return ov::genai::StreamingStatus::RUNNING; }, ov::AnyMap{});
    }

    void expectGroupLogprobs(const ovms::ContentDelta& chunk, size_t groupStart, size_t groupOffset) {
        ASSERT_EQ(chunk.logprobs.size(), group.size() + groupStart);
        std::string recovered;
        for (size_t i = 0; i < group.size(); ++i) {
            const auto& entry = chunk.logprobs[groupStart + i];
            EXPECT_EQ(entry.tokenId, group[i]);
            EXPECT_FLOAT_EQ(entry.logprob, tokenLogprob);
            EXPECT_EQ(entry.byteOffset, groupOffset);
            ASSERT_TRUE(entry.bytes.has_value());
            recovered += *entry.bytes;
            EXPECT_EQ(*entry.bytes, std::string(1, grinningFace[i]));
        }
        EXPECT_EQ(recovered, grinningFace);
    }
};

TEST_F(SplitUtf8TextStreamerTest, RecoversBytesDuringDelayedWrite) {
    // "T" followed by the character's byte tokens.
    std::vector<int64_t> ids{prefixTokenId};
    ids.insert(ids.end(), group.begin(), group.end());
    ASSERT_EQ(streamer->write(ids, std::vector<float>(ids.size(), tokenLogprob)), ov::genai::StreamingStatus::RUNNING);
    // The delay-selected position is inside the incomplete character, so nothing is emitted.
    ASSERT_TRUE(chunks.empty());

    // The three-token delay counts the character's final byte token. Two more writes
    // move the selected position to that token, allowing "T" and the character to flush.
    const std::vector<int64_t> trailingIds{prefixTokenId, prefixTokenId};
    ASSERT_EQ(streamer->write(trailingIds, std::vector<float>(trailingIds.size(), tokenLogprob)), ov::genai::StreamingStatus::RUNNING);
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks.front().text, "T" + grinningFace);
    ASSERT_FALSE(chunks.front().logprobs.empty());
    EXPECT_EQ(chunks.front().logprobs.front().byteOffset, 0);
    expectGroupLogprobs(chunks.front(), 1, 1);

    // The two trailing "T" tokens are still unprinted; end() emits them separately.
    streamer->end();
    ASSERT_EQ(chunks.size(), 3);
    EXPECT_EQ(chunks[1].text, "T");
    EXPECT_EQ(chunks[2].text, "T");
}

TEST_F(SplitUtf8TextStreamerTest, RecoversBytesDuringEnd) {
    // With no trailing tokens, "T" and the character stay buffered until end().
    std::vector<int64_t> ids{prefixTokenId};
    ids.insert(ids.end(), group.begin(), group.end());
    ASSERT_EQ(streamer->write(ids, std::vector<float>(ids.size(), tokenLogprob)), ov::genai::StreamingStatus::RUNNING);
    ASSERT_TRUE(chunks.empty());
    streamer->end();

    // end() emits the prefix and character as separate chunks.
    ASSERT_EQ(chunks.size(), 2);
    EXPECT_EQ(chunks.front().text, "T");
    ASSERT_EQ(chunks.front().logprobs.size(), 1);
    EXPECT_EQ(chunks.front().logprobs.front().byteOffset, 0);
    EXPECT_EQ(chunks.back().text, grinningFace);
    expectGroupLogprobs(chunks.back(), 0, 0);
}

TEST_F(HttpOpenAIHandlerParsingTest, textStreamerEmitsLogprobsOfTokensWithoutText) {
    const auto tensor = tokenizer->encode("Alpha beta gamma delta", ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> ids(tensor.data<int64_t>(), tensor.data<int64_t>() + tensor.get_size());
    ASSERT_GT(ids.size(), 1);
    const int64_t eos = tokenizer->get_eos_token_id();
    ASSERT_GE(eos, 0);
    ASSERT_TRUE(tokenizer->decode(std::vector<int64_t>{eos}).empty());
    ids.insert(ids.begin() + 1, eos);
    ids.push_back(eos);
    std::vector<float> scores;
    for (size_t i = 0; i < ids.size(); ++i)
        scores.push_back(-0.1f * static_cast<float>(i + 1));

    std::string emittedText;
    std::vector<ovms::TokenLogprob> emittedLogprobs;
    ovms::OVMSTextStreamer streamer(*tokenizer, nullptr, false, [&](ovms::Delta delta, bool) {
            if (const auto* content = std::get_if<ovms::ContentDelta>(&delta)) {
                emittedText += content->text;
                emittedLogprobs.insert(emittedLogprobs.end(), content->logprobs.begin(), content->logprobs.end());
            }
            return ov::genai::StreamingStatus::RUNNING; }, ov::AnyMap{});
    for (size_t i = 0; i < ids.size(); ++i)
        ASSERT_EQ(streamer.write(std::vector<int64_t>{ids[i]}, std::vector<float>{scores[i]}), ov::genai::StreamingStatus::RUNNING);
    streamer.end();

    EXPECT_EQ(emittedText, tokenizer->decode(ids));
    ASSERT_EQ(emittedLogprobs.size(), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(emittedLogprobs[i].tokenId, ids[i]);
        EXPECT_FLOAT_EQ(emittedLogprobs[i].logprob, scores[i]);
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, streamingCompletionAndChatLogprobs) {
    const auto tensor = tokenizer->encode("Hello", ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_GT(tensor.get_size(), 0);
    const int64_t id = tensor.data<int64_t>()[0];
    const std::string text = tokenizer->decode(std::vector<int64_t>{id});
    ASSERT_FALSE(text.empty());

    for (const auto endpoint : {ovms::Endpoint::COMPLETIONS, ovms::Endpoint::CHAT_COMPLETIONS}) {
        doc.Parse(endpoint == ovms::Endpoint::COMPLETIONS
                      ? R"({"model":"m","prompt":"test","stream":true,"logprobs":1})"
                      : R"({"model":"m","messages":[{"role":"user","content":"test"}],"stream":true,"logprobs":true})");
        ovms::OpenAIChatCompletionsHandler handler(doc, endpoint, std::chrono::system_clock::now(), *tokenizer);
        ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
        const ovms::ContentDelta delta{text, {{id, -0.25f, 0}}};
        rapidjson::Document response;
        response.Parse(handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE).c_str());
        ASSERT_FALSE(response.HasParseError());
        const auto& choice = response["choices"][0];
        ASSERT_TRUE(choice["logprobs"].IsObject());
        if (endpoint == ovms::Endpoint::CHAT_COMPLETIONS) {
            EXPECT_FLOAT_EQ(choice["logprobs"]["content"][0]["logprob"].GetFloat(), -0.25f);
            EXPECT_TRUE(choice["logprobs"]["content"][0]["top_logprobs"].Empty());
        } else {
            EXPECT_FLOAT_EQ(choice["logprobs"]["token_logprobs"][0].GetFloat(), -0.25f);
            EXPECT_EQ(choice["logprobs"]["text_offset"][0].GetUint(), 0);
            response.Parse(handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE).c_str());
            EXPECT_EQ(response["choices"][0]["logprobs"]["text_offset"][0].GetUint(), text.size());
        }
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, logprobsDecodeSpecialTokensIndependentlyOfVisibleOutput) {
    const int64_t eos = tokenizer->get_eos_token_id();
    ASSERT_GE(eos, 0);
    const std::string special = tokenizer->decode(std::vector<int64_t>{eos}, ov::genai::skip_special_tokens(false));
    ASSERT_FALSE(special.empty());
    ASSERT_TRUE(tokenizer->decode(std::vector<int64_t>{eos}, ov::genai::skip_special_tokens(true)).empty());
    const auto tensor = tokenizer->encode("Hello", ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_GT(tensor.get_size(), 0);
    const int64_t id = tensor.data<int64_t>()[0];
    const std::string text = tokenizer->decode(std::vector<int64_t>{id});
    const ovms::ContentDelta delta{text, {{eos, -0.5f, 0}, {id, -0.25f, 0}}};
    const std::vector<std::vector<ovms::Delta>> choices{{ovms::ContentDelta{text}}};
    const std::vector<ov::genai::GenerationFinishReason> reasons{ov::genai::GenerationFinishReason::STOP};
    const std::vector<ovms::UnaryChoiceLogprobs> rawLogprobs{{{eos, id}, {-0.5f, -0.25f}}};

    for (const auto endpoint : {ovms::Endpoint::COMPLETIONS, ovms::Endpoint::CHAT_COMPLETIONS}) {
        doc.Parse(endpoint == ovms::Endpoint::COMPLETIONS
                      ? R"({"model":"m","prompt":"test","stream":true,"logprobs":1})"
                      : R"({"model":"m","messages":[{"role":"user","content":"test"}],"stream":true,"logprobs":true})");
        ovms::OpenAIChatCompletionsHandler handler(doc, endpoint, std::chrono::system_clock::now(), *tokenizer);
        ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
        for (const bool stream : {true, false}) {
            const std::string json = stream
                                         ? handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE)
                                         : handler.serializeUnaryResponse(choices, reasons, rawLogprobs);
            rapidjson::Document response;
            response.Parse(json.c_str());
            ASSERT_FALSE(response.HasParseError());
            const auto& choice = response["choices"][0];
            const auto& logprobs = choice["logprobs"];
            if (endpoint == ovms::Endpoint::COMPLETIONS) {
                EXPECT_EQ(std::string(choice["text"].GetString()), text);
                EXPECT_EQ(std::string(logprobs["tokens"][0].GetString()), special);
                EXPECT_TRUE(logprobs["top_logprobs"][0].HasMember(special.c_str()));
                EXPECT_EQ(logprobs["text_offset"][0].GetUint(), 0);
                EXPECT_EQ(logprobs["text_offset"][1].GetUint(), 0);
            } else {
                const auto& content = logprobs["content"][0];
                EXPECT_EQ(std::string(content["token"].GetString()), special);
                ASSERT_EQ(content["bytes"].Size(), special.size());
                for (size_t i = 0; i < special.size(); ++i)
                    EXPECT_EQ(content["bytes"][static_cast<rapidjson::SizeType>(i)].GetUint(), static_cast<unsigned char>(special[i]));
                if (stream)
                    EXPECT_EQ(std::string(choice["delta"]["content"].GetString()), text);
                else
                    EXPECT_EQ(std::string(choice["message"]["content"].GetString()), text);
            }
        }
    }

    doc.Parse(R"({"model":"m","input":"test","stream":true,"include":["message.output_text.logprobs"]})");
    ovms::OpenAIResponsesHandler handler(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
    const std::string events = handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE);
    const size_t match = events.find("\"type\":\"response.output_text.delta\"");
    ASSERT_NE(match, std::string::npos);
    const size_t separator = events.rfind("\n\ndata: ", match);
    const size_t begin = separator == std::string::npos ? 0 : separator + 8;
    const size_t end = events.find("\n\ndata: ", match);
    rapidjson::Document streamed;
    streamed.Parse(events.substr(begin, end - begin).c_str());
    ASSERT_FALSE(streamed.HasParseError());
    EXPECT_EQ(std::string(streamed["delta"].GetString()), text);
    EXPECT_EQ(std::string(streamed["logprobs"][0]["token"].GetString()), special);

    rapidjson::Document unary;
    unary.Parse(handler.serializeUnaryResponse(choices, reasons, rawLogprobs).c_str());
    ASSERT_FALSE(unary.HasParseError());
    const auto& part = unary["output"][0]["content"][0];
    EXPECT_EQ(std::string(part["text"].GetString()), text);
    EXPECT_EQ(std::string(part["logprobs"][0]["token"].GetString()), special);
}

TEST_F(HttpOpenAIHandlerParsingTest, servableValidatesLogprobsCompatibility) {
    auto makeContext = [&](bool stream) {
        doc.Parse(stream ? R"({"model":"m","prompt":"test","stream":true,"logprobs":1})"
                         : R"({"model":"m","prompt":"test","logprobs":1})");
        auto handler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
            doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        EXPECT_TRUE(handler->parseRequest(100, 1, std::nullopt).ok());
        auto context = std::make_shared<ovms::GenAiServableExecutionContext>();
        context->endpoint = ovms::Endpoint::COMPLETIONS;
        context->apiHandler = handler;
        ovms::CompletionRequest request;
        request.prompt = "test";
        request.options.generation.returnLogprobs = true;
        context->request.emplace(std::move(request));
        return context;
    };

    ovms::LegacyServable legacy;
    auto streamContext = makeContext(true);
    EXPECT_EQ(legacy.validateInputCompatibility(streamContext).code(), absl::StatusCode::kInvalidArgument);
    auto unaryContext = makeContext(false);
    EXPECT_TRUE(legacy.validateInputCompatibility(unaryContext).ok());

    ovms::ContinuousBatchingServable continuousBatching;
    streamContext = makeContext(true);
    EXPECT_TRUE(continuousBatching.validateInputCompatibility(streamContext).ok());

    // Output parsers do not restrict streamed logprobs on continuous batching servables.
    continuousBatching.getProperties()->toolParserName = "hermes3";
    streamContext = makeContext(true);
    EXPECT_TRUE(continuousBatching.validateInputCompatibility(streamContext).ok());
}

TEST_F(HttpOpenAIHandlerParsingTest, partialGenerationPropagatesLogprobs) {
    doc.Parse(R"({"model":"m","prompt":"test","stream":true,"logprobs":1})");
    auto handler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(handler->parseRequest(100, 1, std::nullopt).ok());

    auto context = std::make_shared<ovms::GenAiServableExecutionContext>();
    context->apiHandler = handler;
    ovms::CompletionRequest request;
    request.prompt = "test";
    request.options.generation.returnLogprobs = true;
    context->request.emplace(std::move(request));
    const auto tensor = tokenizer->encode("Hello", ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_GT(tensor.get_size(), 0);
    context->generationOutputs.resize(1);
    context->generationOutputs[0].generated_ids = {tensor.data<int64_t>()[0]};
    context->generationOutputs[0].generated_log_probs = {-0.25f};
    context->generationOutputs[0].finish_reason = ov::genai::GenerationFinishReason::STOP;
    context->textStreamer = std::make_shared<ovms::OVMSTextStreamer>(
        *tokenizer, nullptr, false,
        [ctx = context.get()](ovms::Delta delta, bool isLast) {
            ctx->deltaChannel.push(std::move(delta), isLast);
            return ov::genai::StreamingStatus::RUNNING;
        },
        ov::AnyMap{});

    ovms::ContinuousBatchingServable servable;
    ASSERT_TRUE(servable.ovms::GenAiServable::preparePartialResponse(context).ok());
    const size_t start = context->response.find("data: ");
    ASSERT_NE(start, std::string::npos);
    const size_t end = context->response.find("\n", start);
    rapidjson::Document response;
    response.Parse(context->response.substr(start + 6, end - start - 6).c_str());
    ASSERT_FALSE(response.HasParseError());
    EXPECT_FLOAT_EQ(response["choices"][0]["logprobs"]["token_logprobs"][0].GetFloat(), -0.25f);

    context->generationOutputs[0].generated_log_probs.clear();
    EXPECT_EQ(servable.ovms::GenAiServable::preparePartialResponse(context).code(), absl::StatusCode::kInternal);
}

TEST_F(HttpOpenAIHandlerParsingTest, responsesIgnoresUnknownIncludeValues) {
    doc.Parse(R"({"model":"m","input":"test","include":["reasoning.encrypted_content"]})");
    ovms::OpenAIResponsesHandler withoutLogprobs(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(withoutLogprobs.parseRequest(100, 1, std::nullopt).ok());
    EXPECT_FALSE(withoutLogprobs.getRequest().logprobschat);

    doc.Parse(R"({"model":"m","input":"test","include":["reasoning.encrypted_content","message.output_text.logprobs"]})");
    ovms::OpenAIResponsesHandler withLogprobs(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(withLogprobs.parseRequest(100, 1, std::nullopt).ok());
    EXPECT_TRUE(withLogprobs.getRequest().logprobschat);
}

TEST_F(HttpOpenAIHandlerParsingTest, responsesLogprobsAppearInStreamAndUnary) {
    doc.Parse(R"({"model":"m","input":"test","stream":true,"include":["message.output_text.logprobs"]})");
    ovms::OpenAIResponsesHandler handler(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
    const auto tensor = tokenizer->encode("Hello", ov::genai::add_special_tokens(false)).input_ids;
    ASSERT_GT(tensor.get_size(), 0);
    const int64_t id = tensor.data<int64_t>()[0];
    const std::string text = tokenizer->decode(std::vector<int64_t>{id});
    const ovms::ContentDelta delta{text, {{id, -0.25f, 0, std::string("\xc3", 1)}}};

    const ovms::ContentDelta textlessDelta{"", {{id, -0.5f, 0}}};
    std::string chunks = handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE);
    chunks += "\n\ndata: " + handler.serializeStreamingChunk(textlessDelta, ov::genai::GenerationFinishReason::STOP);
    auto parseEvent = [&](const std::string& type) {
        rapidjson::Document result;
        const size_t match = chunks.find("\"type\":\"" + type + "\"");
        if (match == std::string::npos)
            return result;
        const size_t separator = chunks.rfind("\n\ndata: ", match);
        const size_t begin = separator == std::string::npos ? 0 : separator + 8;
        const size_t end = chunks.find("\n\ndata: ", match);
        result.Parse(chunks.substr(begin, end - begin).c_str());
        return result;
    };
    auto streamDelta = parseEvent("response.output_text.delta");
    ASSERT_TRUE(streamDelta.IsObject());
    EXPECT_FLOAT_EQ(streamDelta["logprobs"][0]["logprob"].GetFloat(), -0.25f);
    ASSERT_EQ(streamDelta["logprobs"][0]["bytes"].Size(), 1);
    EXPECT_EQ(streamDelta["logprobs"][0]["bytes"][0].GetUint(), 0xc3);
    auto done = parseEvent("response.output_text.done");
    ASSERT_TRUE(done.IsObject());
    ASSERT_EQ(done["logprobs"].Size(), 2);
    EXPECT_FLOAT_EQ(done["logprobs"][0]["logprob"].GetFloat(), -0.25f);
    EXPECT_FLOAT_EQ(done["logprobs"][1]["logprob"].GetFloat(), -0.5f);
    auto partDone = parseEvent("response.content_part.done");
    ASSERT_TRUE(partDone.IsObject());
    ASSERT_TRUE(partDone["part"].HasMember("logprobs"));
    EXPECT_TRUE(done["logprobs"] == partDone["part"]["logprobs"]);
    auto itemDone = parseEvent("response.output_item.done");
    ASSERT_TRUE(itemDone.IsObject());
    ASSERT_TRUE(itemDone["item"]["content"][0].HasMember("logprobs"));
    EXPECT_TRUE(done["logprobs"] == itemDone["item"]["content"][0]["logprobs"]);
    auto completed = parseEvent("response.completed");
    ASSERT_TRUE(completed.IsObject());
    ASSERT_TRUE(completed["response"]["output"][0]["content"][0].HasMember("logprobs"));
    EXPECT_TRUE(done["logprobs"] == completed["response"]["output"][0]["content"][0]["logprobs"]);

    // Unary output uses raw generation logprobs, not logprobs attached to deltas.
    const std::vector<std::vector<ovms::Delta>> choices{{ovms::ContentDelta{text}}};
    const std::vector<ov::genai::GenerationFinishReason> reasons{ov::genai::GenerationFinishReason::STOP};
    const std::vector<ovms::UnaryChoiceLogprobs> rawLogprobs{{{id}, {-0.25f}}};
    rapidjson::Document unary;
    unary.Parse(handler.serializeUnaryResponse(choices, reasons, rawLogprobs).c_str());
    ASSERT_FALSE(unary.HasParseError());
    EXPECT_FLOAT_EQ(unary["output"][0]["content"][0]["logprobs"][0]["logprob"].GetFloat(), -0.25f);

    rapidjson::Document chatRequest;
    chatRequest.Parse(R"({"model":"m","messages":[{"role":"user","content":"test"}],"stream":true,"logprobs":true})");
    ovms::OpenAIChatCompletionsHandler chatHandler(chatRequest, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(chatHandler.parseRequest(100, 1, std::nullopt).ok());
    rapidjson::Document chatChunk;
    chatChunk.Parse(chatHandler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::NONE).c_str());
    ASSERT_FALSE(chatChunk.HasParseError());
    EXPECT_TRUE(streamDelta["logprobs"] == chatChunk["choices"][0]["logprobs"]["content"]);
}

// ---- serializeUnaryResponse(deltas, finishReason) tests ----

static ovms::ContentDelta makeContentDelta(const std::string& text) {
    return ovms::ContentDelta{text};
}

static ovms::ReasoningDelta makeReasoningDelta(const std::string& text) {
    return ovms::ReasoningDelta{text};
}

// Mirrors OpenAIApiHandler::applyReasoningEffort's effort -> reasoning_strength mapping
// (Muse/Onyx templates only understand low/medium/high/xhigh).
static std::string expectedReasoningStrength(const std::string& effort) {
    static const std::map<std::string, std::string> effortToReasoningStrength{
        {"none", "low"}, {"minimal", "low"}, {"low", "low"}, {"medium", "medium"},
        {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}};
    return effortToReasoningStrength.at(effort);
}

static ovms::ToolCallDelta makeToolCallFirstDelta(const std::string& id, const std::string& name, int index = 0) {
    return ovms::ToolCallDelta{index, id, name, ""};
}

static ovms::ToolCallDelta makeToolCallArgsDelta(const std::string& args, int index = 0) {
    return ovms::ToolCallDelta{index, std::nullopt, std::nullopt, args};
}

static ovms::FinishDelta makeFinishChunk() {
    return ovms::FinishDelta{};
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseGenerationOutputReturnsToolCallsFinishReason) {
    std::string json = R"({
    "model": "llama",
    "stream": false,
    "messages": [{"role": "user", "content": "What is weather?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "example_tool",
        "parameters": {"type": "object"}
      }
    }]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, "hermes3");
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeToolCallFirstDelta("tc-001", "example_tool"));
    deltas.push_back(makeToolCallArgsDelta("{\"arg1\":\"value1\"}"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"finish_reason\":\"tool_calls\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"tool_calls\":[{"), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseDeltasContentConcatenation) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"Hi"}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());
    apiHandler->setPromptTokensUsage(10);
    apiHandler->setCompletionTokensUsage(5);
    apiHandler->setCachedPromptTokensUsage(4);

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Hello"));
    deltas.push_back(makeContentDelta(", "));
    deltas.push_back(makeContentDelta("world!"));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"object\":\"chat.completion\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"finish_reason\":\"stop\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"content\":\"Hello, world!\""), std::string::npos) << serialized;
    rapidjson::Document response;
    response.Parse(serialized.c_str());
    ASSERT_FALSE(response.HasParseError());
    EXPECT_EQ(response["usage"]["prompt_tokens_details"]["cached_tokens"].GetUint64(), 4);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 15);
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseTranscription) {
    std::string json = R"({"model":"qwen3-asr"})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAITranscriptionsHandler>(
        doc, ovms::Endpoint::TRANSCRIPTIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());
    apiHandler->setPromptTokensUsage(12);
    apiHandler->setCompletionTokensUsage(6);
    const auto& chatHistory = apiHandler->getChatHistory();
    EXPECT_TRUE(chatHistory.empty());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Transcribed speech."));
    const std::string serialized = apiHandler->serializeUnaryResponse(
        deltas, ov::genai::GenerationFinishReason::STOP);

    rapidjson::Document response;
    response.Parse(serialized.c_str());
    ASSERT_FALSE(response.HasParseError());
    ASSERT_TRUE(response.HasMember("text"));
    EXPECT_STREQ(response["text"].GetString(), "Transcribed speech.");
    ASSERT_TRUE(response.HasMember("usage"));
    EXPECT_STREQ(response["usage"]["type"].GetString(), "tokens");
    EXPECT_EQ(response["usage"]["input_tokens"].GetUint64(), 12);
    EXPECT_EQ(response["usage"]["output_tokens"].GetUint64(), 6);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 18);
    EXPECT_FALSE(response.HasMember("choices"));
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeContinuousBatchingTranscription) {
    std::string json = R"({"model":"qwen3-asr"})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAITranscriptionsHandler>(
        doc, ovms::Endpoint::TRANSCRIPTIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());
    apiHandler->setPromptTokensUsage(10);
    apiHandler->setCompletionTokensUsage(5);

    std::vector<std::vector<ovms::Delta>> allDeltas = {{makeContentDelta("Transcribed speech.")}};
    const std::string serialized = apiHandler->serializeUnaryResponse(
        allDeltas, {ov::genai::GenerationFinishReason::STOP}, {});

    rapidjson::Document response;
    response.Parse(serialized.c_str());
    ASSERT_FALSE(response.HasParseError());
    ASSERT_TRUE(response.HasMember("text"));
    EXPECT_STREQ(response["text"].GetString(), "Transcribed speech.");
    ASSERT_TRUE(response.HasMember("usage"));
    EXPECT_EQ(response["usage"]["input_tokens"].GetUint64(), 10);
    EXPECT_EQ(response["usage"]["output_tokens"].GetUint64(), 5);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 15);
    EXPECT_FALSE(response.HasMember("choices"));
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingTranscription) {
    std::string json = R"({"model":"qwen3-asr","stream":true})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAITranscriptionsHandler>(
        doc, ovms::Endpoint::TRANSCRIPTIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());
    EXPECT_TRUE(apiHandler->isStream());

    EXPECT_EQ(apiHandler->serializeStreamingChunk(ovms::ContentDelta{"Transcribed "}, ov::genai::GenerationFinishReason::NONE),
        R"({"type":"transcript.text.delta","delta":"Transcribed ","logprobs":[]})");
    EXPECT_EQ(apiHandler->serializeStreamingChunk(ovms::ContentDelta{"speech."}, ov::genai::GenerationFinishReason::NONE),
        R"({"type":"transcript.text.delta","delta":"speech.","logprobs":[]})");
    EXPECT_EQ(apiHandler->serializeStreamingChunk(ovms::FinishDelta{}, ov::genai::GenerationFinishReason::STOP),
        R"({"type":"transcript.text.done","text":"Transcribed speech.","logprobs":[]})");
    EXPECT_TRUE(apiHandler->serializeStreamingUsageChunk().empty());
    EXPECT_TRUE(apiHandler->serializeStreamingHandshakeChunk().empty());
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingTranscriptionWithUsage) {
    doc.Parse(R"({"model":"qwen3-asr","stream":true,"stream_options":{"include_usage":true}})");
    ASSERT_FALSE(doc.HasParseError());
    ovms::OpenAITranscriptionsHandler apiHandler(
        doc, ovms::Endpoint::TRANSCRIPTIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(apiHandler.parseRequest(100, 0, std::nullopt).ok());
    apiHandler.setPromptTokensUsage(12);
    apiHandler.setCompletionTokensUsage(6);
    apiHandler.serializeStreamingChunk(ovms::ContentDelta{"speech"}, ov::genai::GenerationFinishReason::NONE);

    const std::string serialized = apiHandler.serializeStreamingChunk(ovms::FinishDelta{}, ov::genai::GenerationFinishReason::STOP);
    rapidjson::Document response;
    response.Parse(serialized.c_str());
    ASSERT_FALSE(response.HasParseError());
    ASSERT_TRUE(response.HasMember("usage"));
    EXPECT_STREQ(response["type"].GetString(), "transcript.text.done");
    EXPECT_STREQ(response["usage"]["type"].GetString(), "tokens");
    EXPECT_EQ(response["usage"]["input_tokens"].GetUint64(), 12);
    EXPECT_EQ(response["usage"]["output_tokens"].GetUint64(), 6);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 18);
    EXPECT_FALSE(response["usage"].HasMember("input_token_details"));
    EXPECT_TRUE(apiHandler.serializeStreamingUsageChunk().empty());
}

TEST_F(HttpOpenAIHandlerParsingTest, transcriptionOutputParserSuppressesSplitQwenProtocolPrefix) {
    std::string json = R"({"model":"qwen3-asr","stream":true})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    ovms::OpenAITranscriptionsHandler apiHandler(
        doc, ovms::Endpoint::TRANSCRIPTIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(apiHandler.parseRequest(100, 0, std::nullopt).ok());
    apiHandler.initOutputParser(ovms::ModelGenerationContext{}, "qwen3asr");
    const auto& outputParser = apiHandler.getOutputParser();
    ASSERT_NE(outputParser, nullptr);
    EXPECT_FALSE(outputParser->isToolParserAvailable());
    EXPECT_FALSE(outputParser->isReasoningParserAvailable());
    for (const bool reset : {false, true}) {
        if (reset) {
            outputParser->resetStreamingState();
        }
        EXPECT_FALSE(outputParser->parseChunk("language English<asr_", {}, false, ov::genai::GenerationFinishReason::NONE).has_value());

        const auto delta = outputParser->parseChunk("text>Transcribed ", {}, false, ov::genai::GenerationFinishReason::NONE);
        ASSERT_TRUE(delta.has_value());
        const auto* contentDelta = std::get_if<ovms::ContentDelta>(&*delta);
        ASSERT_NE(contentDelta, nullptr);
        EXPECT_EQ(contentDelta->text, "Transcribed ");
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseIgnoresAudioDeltas) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"Hi"}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Hello"));
    deltas.push_back(ovms::AudioDelta{"aGVsbG8="});
    deltas.push_back(makeContentDelta(" world"));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"content\":\"Hello world\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"finish_reason\":\"stop\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseDeltasToolCallFragmentsAssembled) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "What is weather?"}],
    "tools": [{
      "type": "function",
      "function": {"name": "get_weather", "parameters": {"type": "object"}}
    }]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeToolCallFirstDelta("tc-001", "get_weather", 0));
    deltas.push_back(makeToolCallArgsDelta("{\"loc\":", 0));
    deltas.push_back(makeToolCallArgsDelta("\"Paris\"}", 0));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"finish_reason\":\"tool_calls\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"tool_calls\":[{"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"name\":\"get_weather\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"arguments\":\"{\\\"loc\\\":\\\"Paris\\\"}\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"id\":\"tc-001\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseDeltasReasoningContentPopulated) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"Think"}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("Let me think..."));
    deltas.push_back(makeReasoningDelta(" Done."));
    deltas.push_back(makeContentDelta("The answer is 42."));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"reasoning_content\":\"Let me think... Done.\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"content\":\"The answer is 42.\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"finish_reason\":\"stop\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseDeltasLengthFinishReason) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"Hi"}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(100, 0, std::nullopt), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Truncated"));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::LENGTH);

    ASSERT_NE(serialized.find("\"finish_reason\":\"length\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseDeltasForResponsesHandler) {
    std::string json = R"({"model":"llama","input":"What is OpenVINO?","max_output_tokens":5})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    apiHandler->setPromptTokensUsage(10);
    apiHandler->setCompletionTokensUsage(5);
    apiHandler->setCachedPromptTokensUsage(4);

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OpenVINO is a toolkit."));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"type\":\"output_text\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("OpenVINO is a toolkit."), std::string::npos) << serialized;
    rapidjson::Document response;
    response.Parse(serialized.c_str());
    ASSERT_FALSE(response.HasParseError());
    EXPECT_EQ(response["usage"]["input_tokens_details"]["cached_tokens"].GetUint64(), 4);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 15);
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesMultipleInputTextPartsPreservedAsContentArray) {
    // When a single Responses input item has multiple input_text content entries,
    // ChatHistorySink builds a content array with one {"type":"text"} entry per part.
    // TextContentNormalizationProcessor then joins them with '\n'.
    std::string json = R"({
    "model": "llama",
    "input": [{
      "role": "user",
      "content": [
        {"type": "input_text", "text": "First part."},
        {"type": "input_text", "text": "Second part."}
      ]
    }]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // After parsing, chatHistory content is a two-element array — both text parts are preserved.
    auto content = apiHandler->getChatHistory()[0]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 2u);
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "First part.");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["text"].as_string().value_or(""), "Second part.");
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesContainsOutputText) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "max_output_tokens": 5
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"output\":"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"type\":\"output_text\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"text\":"), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesTextFormat) {
    std::string json = R"({
        "model": "llama",
        "input": "Say hello world",
        "max_output_tokens": 10,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "IntBox",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "integer"
                        }
                    },
                    "required": ["value"]
                }
            }
        }
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("{\"value\":1}"));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"text\":{\"format\":{\"type\":\"json_schema\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"name\":\"IntBox\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"strict\":true"), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesContainsReasoningOutputItem) {
    std::string json = R"({
    "model": "llama",
    "input": "Think about this",
    "max_output_tokens": 100
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("Let me reason about this"));
    deltas.push_back(makeContentDelta("The answer is 42"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    // Reasoning output item should be present
    ASSERT_NE(serialized.find("\"type\":\"reasoning\""), std::string::npos) << "Reasoning output item missing: " << serialized;
    ASSERT_NE(serialized.find("\"type\":\"summary_text\""), std::string::npos) << "Summary text missing: " << serialized;
    // Reasoning item should NOT have status field (per OpenAI spec)
    auto reasoningPos = serialized.find("\"type\":\"reasoning\"");
    auto messagePos = serialized.find("\"type\":\"message\"");
    ASSERT_LT(reasoningPos, messagePos) << "Reasoning item should come before message item";
    // Reasoning item ID should start with rs-
    ASSERT_NE(serialized.find("\"id\":\"rs-"), std::string::npos) << serialized;
    // Message output item should still be present with content
    ASSERT_NE(serialized.find("\"type\":\"output_text\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesOmitsReasoningWhenAbsent) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "max_output_tokens": 5
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS is great"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    // No reasoning output item when model output has no <think> tags
    ASSERT_EQ(serialized.find("\"type\":\"reasoning\""), std::string::npos) << "Reasoning item should not be present: " << serialized;
    // Message item should still be present
    ASSERT_NE(serialized.find("\"type\":\"message\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"type\":\"output_text\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesOmitsEmptyMessageItemWhenOnlyToolCalls) {
    // When the model produces only tool calls (no text content), the
    // Responses output[] must NOT include an empty `message` item. Mirrors
    // vllm responses_parser.py's `if content:` guard: emitting an empty
    // message item makes clients (OpenAI SDK, BFCL) echo it back verbatim
    // into the next request's input[], polluting the chat history with
    // stale empty assistant turns that are tokenised by the chat template
    // and shift the model's sampling state.
    std::string json = R"({
    "model": "llama",
    "input": "What is weather?",
    "tools": [{
      "type": "function",
      "name": "example_tool",
      "parameters": {"type": "object"}
    }]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "hermes3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeToolCallFirstDelta("tc-001", "example_tool"));
    deltas.push_back(makeToolCallArgsDelta("{}"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    // The function_call output item must be present.
    ASSERT_NE(serialized.find("\"type\":\"function_call\""), std::string::npos) << serialized;
    // The empty message output item must NOT be present.
    ASSERT_EQ(serialized.find("\"type\":\"message\""), std::string::npos)
        << "Empty message item must not be emitted when only tool_calls are produced: " << serialized;
    ASSERT_EQ(serialized.find("\"type\":\"output_text\""), std::string::npos)
        << "Empty output_text must not be emitted when only tool_calls are produced: " << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterInjectsEnableThinking) {
    std::string json = R"({
    "model": "llama",
    "input": "Think about this",
    "reasoning": {"effort": "high", "summary": "auto"},
    "max_output_tokens": 100
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Verify that chat_template_kwargs was injected with reasoning_effort, reasoning_strength and enable_thinking
    auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(chatTemplateKwargsStatus.ok());
    const auto& kwargs = chatTemplateKwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    ASSERT_TRUE((*kwargs)["reasoning_effort"].as_string().has_value());
    EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), "high");
    ASSERT_TRUE((*kwargs)["reasoning_strength"].as_string().has_value());
    EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), "high");
    ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), true);
}

TEST_F(HttpOpenAIHandlerParsingTest, ExplicitThinkingTemplateArgumentOverridesReasoningEffort) {
    doc.Parse(R"({"model":"llama","input":"test","reasoning":{"effort":"high"},"chat_template_kwargs":{"enable_thinking":false}})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
    const auto& kwargs = conversation.chatHistory.get_extra_context();
    EXPECT_EQ(kwargs["reasoning_effort"].as_string().value_or(""), "high");
    EXPECT_EQ(kwargs["reasoning_strength"].as_string().value_or(""), "high");
    EXPECT_EQ(ovms::getChatTemplateEnableThinking(conversation.chatHistory), std::optional<bool>(false));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterAllEffortValuesWork) {
    for (const auto& effort : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        std::string json = R"({"model": "llama", "input": "test", "reasoning": {"effort": ")" + std::string(effort) + R"("}, "max_output_tokens": 10})";
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError()) << json;

        auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus()) << "Failed for effort: " << effort;

        auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
        ASSERT_TRUE(chatTemplateKwargsStatus.ok());
        const auto& kwargs = chatTemplateKwargsStatus.value();
        ASSERT_TRUE(kwargs.has_value()) << "chat_template_kwargs not injected for effort: " << effort;
        ASSERT_TRUE((*kwargs)["reasoning_effort"].as_string().has_value()) << "reasoning_effort not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), effort);
        ASSERT_TRUE((*kwargs)["reasoning_strength"].as_string().has_value()) << "reasoning_strength not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), expectedReasoningStrength(effort));
        ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value()) << "enable_thinking not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), std::string(effort) != "none") << "enable_thinking mismatch for effort: " << effort;
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterInvalidEffortRejected) {
    std::string json = R"({
    "model": "llama",
    "input": "test",
    "reasoning": {"effort": "invalid"},
    "max_output_tokens": 10
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    ASSERT_NE(status, absl::OkStatus());
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("reasoning.effort must be one of: none, minimal, low, medium, high, xhigh, max"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterDoesNotOverrideExplicitKwargs) {
    std::string json = R"({
    "model": "llama",
    "input": "test",
    "reasoning": {"effort": "high"},
    "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "custom", "reasoning_strength": "custom"},
    "max_output_tokens": 10
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // chat_template_kwargs should exist, but explicit keys must be preserved as-is
    auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(chatTemplateKwargsStatus.ok());
    const auto& kwargs = chatTemplateKwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), false);
    EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), "custom");
    EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), "custom");
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterWithNullChatTemplateKwargsInjectsKwargs) {
    std::string json = R"({
    "model": "llama",
    "input": "test",
    "reasoning": {"effort": "high"},
    "chat_template_kwargs": null,
    "max_output_tokens": 10
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // null chat_template_kwargs must be turned into an object in-place, not shadowed by a duplicate key
    auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(chatTemplateKwargsStatus.ok());
    const auto& kwargs = chatTemplateKwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), "high");
    EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), "high");
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), true);
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterWithNonObjectChatTemplateKwargsRejected) {
    std::string json = R"({
    "model": "llama",
    "input": "test",
    "reasoning": {"effort": "high"},
    "chat_template_kwargs": "not_an_object",
    "max_output_tokens": 10
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    ASSERT_NE(status, absl::OkStatus());
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("chat_template_kwargs must be an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseResponsesReasoningParameterNotAnObjectRejected) {
    std::string json = R"({
    "model": "llama",
    "input": "test",
    "reasoning": "high",
    "max_output_tokens": 10
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_NE(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortInjectsChatTemplateKwargs) {
    for (const auto& effort : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        std::string json = R"({"model": "llama", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": ")" + std::string(effort) + R"("})";
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError()) << json;

        auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus()) << "Failed for effort: " << effort;

        auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
        ASSERT_TRUE(chatTemplateKwargsStatus.ok());
        const auto& kwargs = chatTemplateKwargsStatus.value();
        ASSERT_TRUE(kwargs.has_value()) << "chat_template_kwargs not injected for effort: " << effort;
        ASSERT_TRUE((*kwargs)["reasoning_effort"].as_string().has_value()) << "reasoning_effort not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), effort);
        ASSERT_TRUE((*kwargs)["reasoning_strength"].as_string().has_value()) << "reasoning_strength not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), expectedReasoningStrength(effort));
        ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value()) << "enable_thinking not injected for effort: " << effort;
        EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), std::string(effort) != "none") << "enable_thinking mismatch for effort: " << effort;
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortInvalidValueRejected) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "invalid"
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    ASSERT_NE(status, absl::OkStatus());
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("reasoning_effort must be one of: none, minimal, low, medium, high, xhigh, max"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortNotAStringRejected) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": 1
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_NE(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortDoesNotOverrideExplicitKwargs) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "high",
    "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "custom", "reasoning_strength": "custom"}
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(chatTemplateKwargsStatus.ok());
    const auto& kwargs = chatTemplateKwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), false);
    EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), "custom");
    EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), "custom");
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortWithNullChatTemplateKwargsInjectsKwargs) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "high",
    "chat_template_kwargs": null
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // null chat_template_kwargs must be turned into an object in-place, not shadowed by a duplicate key
    auto chatTemplateKwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(chatTemplateKwargsStatus.ok());
    const auto& kwargs = chatTemplateKwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_EQ((*kwargs)["reasoning_effort"].as_string().value(), "high");
    EXPECT_EQ((*kwargs)["reasoning_strength"].as_string().value(), "high");
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), true);
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatCompletionsReasoningEffortWithNonObjectChatTemplateKwargsRejected) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "reasoning_effort": "high",
    "chat_template_kwargs": "not_an_object"
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    ASSERT_NE(status, absl::OkStatus());
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("chat_template_kwargs must be an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkForResponsesContainsRequiredEvents) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Phase 1: Created event emitted before scheduling
    std::string createdChunk = apiHandler->serializeStreamingCreatedEvent();
    ASSERT_NE(createdChunk.find("\"type\":\"response.created\""), std::string::npos) << createdChunk;
    ASSERT_EQ(createdChunk.find("\"type\":\"response.in_progress\""), std::string::npos) << "Only created event: " << createdChunk;

    // Phase 2: In-progress event emitted after scheduling
    std::string inProgressChunk = apiHandler->serializeStreamingInProgressEvent();
    ASSERT_NE(inProgressChunk.find("\"type\":\"response.in_progress\""), std::string::npos) << inProgressChunk;
    ASSERT_EQ(inProgressChunk.find("\"type\":\"response.created\""), std::string::npos) << "Only in_progress event: " << inProgressChunk;

    // Phase 3: Empty chunk should produce no output
    std::string secondChunk = serializeStreamingChunkFromText(*apiHandler, "", ov::genai::GenerationFinishReason::NONE);
    ASSERT_TRUE(secondChunk.empty()) << "Empty text should produce no output: " << secondChunk;

    // Phase 4: First text delta - should include output_item.added + content_part.added + delta
    std::string deltaChunk = serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(deltaChunk.find("\"type\":\"response.output_item.added\""), std::string::npos) << deltaChunk;
    ASSERT_NE(deltaChunk.find("\"type\":\"response.content_part.added\""), std::string::npos) << deltaChunk;
    ASSERT_NE(deltaChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos) << deltaChunk;
    ASSERT_NE(deltaChunk.find("\"delta\":\"Hello\""), std::string::npos) << deltaChunk;
    ASSERT_EQ(deltaChunk.find("\"type\":\"response.created\""), std::string::npos) << "No repeated init events: " << deltaChunk;

    // Verify correct event ordering: output_item.added < content_part.added < delta
    auto outputItemAddedPos = deltaChunk.find("\"type\":\"response.output_item.added\"");
    auto contentPartAddedPos = deltaChunk.find("\"type\":\"response.content_part.added\"");
    auto firstDeltaPos = deltaChunk.find("\"type\":\"response.output_text.delta\"");
    ASSERT_LT(outputItemAddedPos, contentPartAddedPos) << "output_item.added must come before content_part.added";
    ASSERT_LT(contentPartAddedPos, firstDeltaPos) << "content_part.added must come before delta";

    // Phase 5: Final chunk with finish reason
    std::string finalChunk = serializeStreamingChunkFromText(*apiHandler, " world", ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_text.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.content_part.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_item.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.completed\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"text\":\"Hello world\""), std::string::npos) << finalChunk;

    // Verify correct event ordering in final chunk: delta < output_text.done < content_part.done < output_item.done < completed
    auto deltaPos = finalChunk.find("\"type\":\"response.output_text.delta\"");
    auto textDonePos = finalChunk.find("\"type\":\"response.output_text.done\"");
    auto partDonePos = finalChunk.find("\"type\":\"response.content_part.done\"");
    auto itemDonePos = finalChunk.find("\"type\":\"response.output_item.done\"");
    auto completedPos = finalChunk.find("\"type\":\"response.completed\"");
    ASSERT_LT(deltaPos, textDonePos) << "delta must come before output_text.done";
    ASSERT_LT(textDonePos, partDonePos) << "output_text.done must come before content_part.done";
    ASSERT_LT(partDonePos, itemDonePos) << "content_part.done must come before output_item.done";
    ASSERT_LT(itemDonePos, completedPos) << "output_item.done must come before response.completed";
}

TEST_F(HttpOpenAIHandlerParsingTest, responsesStreamingEmptyOutputDoesNotEmitMessageEvents) {
    doc.Parse(R"({"model":"m","input":"test","stream":true,"include":["message.output_text.logprobs"]})");
    const int64_t eos = tokenizer->get_eos_token_id();
    ASSERT_GE(eos, 0);
    for (const bool skippedToken : {false, true}) {
        ovms::OpenAIResponsesHandler handler(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
        ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
        const ovms::Delta delta = skippedToken
                                      ? ovms::Delta{ovms::ContentDelta{"", {{eos, -0.5f, 0}}}}
                                      : ovms::Delta{ovms::FinishDelta{}};
        const std::string events = handler.serializeStreamingChunk(delta, ov::genai::GenerationFinishReason::STOP);
        EXPECT_NE(events.find("\"type\":\"response.completed\""), std::string::npos) << events;
        EXPECT_NE(events.find("\"output\":[]"), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.output_item.added\""), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.output_item.done\""), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.content_part.added\""), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.content_part.done\""), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.output_text.delta\""), std::string::npos) << events;
        EXPECT_EQ(events.find("\"type\":\"response.output_text.done\""), std::string::npos) << events;
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, responsesStreamingReasoningOnlyDoesNotEmitMessageEvents) {
    doc.Parse(R"({"model":"m","input":"test","stream":true})");
    ovms::OpenAIResponsesHandler handler(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(handler.parseRequest(100, 1, std::nullopt).ok());
    const std::string reasoning = handler.serializeStreamingChunk(ovms::ReasoningDelta{"thinking"}, ov::genai::GenerationFinishReason::NONE);
    const std::string finished = handler.serializeStreamingChunk(ovms::FinishDelta{}, ov::genai::GenerationFinishReason::STOP);
    EXPECT_NE(reasoning.find("\"type\":\"response.reasoning_summary_text.delta\""), std::string::npos) << reasoning;
    EXPECT_NE(finished.find("\"type\":\"response.reasoning_summary_text.done\""), std::string::npos) << finished;
    EXPECT_NE(finished.find("\"type\":\"response.output_item.done\""), std::string::npos) << finished;
    EXPECT_NE(finished.find("\"type\":\"response.completed\""), std::string::npos) << finished;
    EXPECT_EQ(finished.find("\"type\":\"response.content_part.added\""), std::string::npos) << finished;
    EXPECT_EQ(finished.find("\"type\":\"response.output_text.done\""), std::string::npos) << finished;
    EXPECT_EQ(finished.find("\"type\":\"message\""), std::string::npos) << finished;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkForResponsesWithReasoningEmitsReasoningEvents) {
    std::string json = R"({
    "model": "llama",
    "input": "Think about this",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});

    // Phase 1: Created event
    std::string createdChunk = apiHandler->serializeStreamingCreatedEvent();
    ASSERT_NE(createdChunk.find("\"type\":\"response.created\""), std::string::npos) << createdChunk;

    // Phase 2: In-progress event
    std::string inProgressChunk = apiHandler->serializeStreamingInProgressEvent();
    ASSERT_NE(inProgressChunk.find("\"type\":\"response.in_progress\""), std::string::npos) << inProgressChunk;
    // Output item events should be deferred to first chunk
    ASSERT_EQ(inProgressChunk.find("\"type\":\"response.output_item.added\""), std::string::npos) << "output_item.added should be deferred: " << inProgressChunk;

    // Phase 2: Reasoning chunk with <think> tag - should emit reasoning init + delta
    std::string reasoningChunk = serializeStreamingChunkFromText(*apiHandler, "<think>", ov::genai::GenerationFinishReason::NONE);
    // <think> tag itself should be consumed by parser, no events
    // (parser returns nullopt for tag tokens)

    // Phase 3: Reasoning content
    std::string reasoningContent = serializeStreamingChunkFromText(*apiHandler, "Let me think", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(reasoningContent.find("\"type\":\"response.output_item.added\""), std::string::npos) << "Should have reasoning output_item.added: " << reasoningContent;
    ASSERT_NE(reasoningContent.find("\"type\":\"reasoning\""), std::string::npos) << "Output item should be reasoning type: " << reasoningContent;
    ASSERT_NE(reasoningContent.find("\"type\":\"response.reasoning_summary_part.added\""), std::string::npos) << reasoningContent;
    ASSERT_NE(reasoningContent.find("\"type\":\"response.reasoning_summary_text.delta\""), std::string::npos) << reasoningContent;
    ASSERT_NE(reasoningContent.find("\"delta\":\"Let me think\""), std::string::npos) << reasoningContent;

    // Phase 4: More reasoning
    std::string moreReasoning = serializeStreamingChunkFromText(*apiHandler, " harder", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(moreReasoning.find("\"type\":\"response.reasoning_summary_text.delta\""), std::string::npos) << moreReasoning;
    ASSERT_NE(moreReasoning.find("\"delta\":\" harder\""), std::string::npos) << moreReasoning;
    // Should NOT have another output_item.added
    ASSERT_EQ(moreReasoning.find("\"type\":\"response.output_item.added\""), std::string::npos) << "No repeated init: " << moreReasoning;

    // Phase 5: End of reasoning with </think>
    std::string endThink = serializeStreamingChunkFromText(*apiHandler, "</think>", ov::genai::GenerationFinishReason::NONE);
    // </think> tag consumed by parser

    // Phase 6: Content chunk - should close reasoning and open message
    std::string contentChunk = serializeStreamingChunkFromText(*apiHandler, "The answer", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(contentChunk.find("\"type\":\"response.reasoning_summary_text.done\""), std::string::npos) << "Should close reasoning: " << contentChunk;
    ASSERT_NE(contentChunk.find("\"type\":\"response.reasoning_summary_part.done\""), std::string::npos) << contentChunk;
    // Message item should be at output_index 1
    ASSERT_NE(contentChunk.find("\"type\":\"response.output_item.added\""), std::string::npos) << "Should add message item: " << contentChunk;
    ASSERT_NE(contentChunk.find("\"type\":\"response.content_part.added\""), std::string::npos) << contentChunk;
    ASSERT_NE(contentChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos) << contentChunk;

    // Phase 7: Final chunk
    std::string finalChunk = serializeStreamingChunkFromText(*apiHandler, " is 42", ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_text.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.content_part.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_item.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.completed\""), std::string::npos) << finalChunk;
    // Completed event should contain reasoning in output
    ASSERT_NE(finalChunk.find("\"type\":\"reasoning\""), std::string::npos) << "Completed response should include reasoning: " << finalChunk;
}

// Regression test: the Responses streaming path may call serializeStreamingChunk("")
// before the first token is generated to flush lifecycle events
// (response.created / response.in_progress). That priming call must NOT feed
// the empty chunk to the output parser, otherwise the parser advances its
// processing phase from UNKNOWN to CONTENT on an empty buffer and subsequent
// reasoning-tag chunks (e.g. <think>...</think>) are misclassified as content.
TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkEmptyPrimingDoesNotPoisonReasoningParser) {
    std::string json = R"({
    "model": "llama",
    "input": "Think about this",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});

    // Empty priming call: should emit only lifecycle events, never output_text.delta,
    // and must not move the parser past the reasoning start tag.
    std::string primingChunk = apiHandler->serializeStreamingChunk(ovms::FinishDelta{}, ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(primingChunk.find("\"type\":\"response.created\""), std::string::npos) << primingChunk;
    ASSERT_NE(primingChunk.find("\"type\":\"response.in_progress\""), std::string::npos) << primingChunk;
    ASSERT_EQ(primingChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos)
        << "Empty priming chunk must not produce content delta: " << primingChunk;
    ASSERT_EQ(primingChunk.find("\"type\":\"response.output_item.added\""), std::string::npos)
        << "Empty priming chunk must not open an output item: " << primingChunk;

    // Now the parser must still recognise the reasoning start tag and route the
    // following text to reasoning, not content.
    serializeStreamingChunkFromText(*apiHandler, "<think>", ov::genai::GenerationFinishReason::NONE);
    std::string reasoningChunk = serializeStreamingChunkFromText(*apiHandler, "hello", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(reasoningChunk.find("\"type\":\"response.reasoning_summary_text.delta\""), std::string::npos)
        << "Reasoning text must be routed to reasoning_summary_text.delta: " << reasoningChunk;
    ASSERT_EQ(reasoningChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos)
        << "Reasoning text must NOT be emitted as output_text.delta: " << reasoningChunk;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkForResponsesWithoutReasoningWorksNormally) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer, "", "qwen3");
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    apiHandler->initOutputParser({});

    // Created and in-progress events
    std::string createdChunk = apiHandler->serializeStreamingCreatedEvent();
    ASSERT_NE(createdChunk.find("\"type\":\"response.created\""), std::string::npos) << createdChunk;
    std::string inProgressChunk = apiHandler->serializeStreamingInProgressEvent();
    ASSERT_NE(inProgressChunk.find("\"type\":\"response.in_progress\""), std::string::npos) << inProgressChunk;
    // Output item events should be deferred to first chunk
    ASSERT_EQ(inProgressChunk.find("\"type\":\"response.output_item.added\""), std::string::npos) << "Should be deferred: " << inProgressChunk;

    // Content without reasoning - should emit message init events on first content
    std::string contentChunk = serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::NONE);
    ASSERT_NE(contentChunk.find("\"type\":\"response.output_item.added\""), std::string::npos) << "Should init message: " << contentChunk;
    ASSERT_NE(contentChunk.find("\"type\":\"response.content_part.added\""), std::string::npos) << contentChunk;
    ASSERT_NE(contentChunk.find("\"type\":\"response.output_text.delta\""), std::string::npos) << contentChunk;
    // Should NOT have any reasoning events
    ASSERT_EQ(contentChunk.find("\"type\":\"reasoning\""), std::string::npos) << "No reasoning: " << contentChunk;
    ASSERT_EQ(contentChunk.find("\"type\":\"response.reasoning_summary"), std::string::npos) << "No reasoning: " << contentChunk;

    // Final chunk
    std::string finalChunk = serializeStreamingChunkFromText(*apiHandler, " world", ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(finalChunk.find("\"type\":\"response.completed\""), std::string::npos) << finalChunk;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingUsageChunkForResponsesIsEmpty) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    ASSERT_EQ(apiHandler->serializeStreamingUsageChunk(), "");
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkForResponsesEmitsIncompleteOnLengthFinish) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Init events
    apiHandler->serializeStreamingCreatedEvent();
    apiHandler->serializeStreamingInProgressEvent();
    // Delta
    serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::NONE);

    // Final chunk with LENGTH finish reason
    std::string finalChunk = serializeStreamingChunkFromText(*apiHandler, "", ov::genai::GenerationFinishReason::LENGTH);

    // Should emit response.incomplete instead of response.completed
    ASSERT_NE(finalChunk.find("\"type\":\"response.incomplete\""), std::string::npos) << finalChunk;
    ASSERT_EQ(finalChunk.find("\"type\":\"response.completed\""), std::string::npos) << "Should not contain response.completed: " << finalChunk;

    // Should contain incomplete_details with max_tokens reason
    ASSERT_NE(finalChunk.find("\"incomplete_details\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"reason\":\"max_tokens\""), std::string::npos) << finalChunk;

    // Response status should be "incomplete"
    ASSERT_NE(finalChunk.find("\"status\":\"incomplete\""), std::string::npos) << finalChunk;

    // Should NOT contain completed_at
    // Find the response.incomplete event section and check it doesn't have completed_at
    auto incompletePos = finalChunk.find("\"type\":\"response.incomplete\"");
    auto responseSection = finalChunk.substr(incompletePos);
    ASSERT_EQ(responseSection.find("\"completed_at\""), std::string::npos) << "Incomplete response should not have completed_at: " << responseSection;

    // output_item.done should have status "incomplete"
    auto itemDonePos = finalChunk.find("\"type\":\"response.output_item.done\"");
    ASSERT_NE(itemDonePos, std::string::npos) << finalChunk;
    auto itemSection = finalChunk.substr(itemDonePos);
    ASSERT_NE(itemSection.find("\"status\":\"incomplete\""), std::string::npos) << "output_item.done should have incomplete status: " << itemSection;

    // Still should have the other finalization events
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_text.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.content_part.done\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"type\":\"response.output_item.done\""), std::string::npos) << finalChunk;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkForResponsesEmitsCompletedOnStopFinish) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Init events
    apiHandler->serializeStreamingCreatedEvent();
    apiHandler->serializeStreamingInProgressEvent();
    // Delta + finish with STOP
    std::string finalChunk = serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::STOP);

    // Should emit response.completed, NOT response.incomplete
    ASSERT_NE(finalChunk.find("\"type\":\"response.completed\""), std::string::npos) << finalChunk;
    ASSERT_EQ(finalChunk.find("\"type\":\"response.incomplete\""), std::string::npos) << "Should not contain response.incomplete: " << finalChunk;
    ASSERT_EQ(finalChunk.find("\"incomplete_details\""), std::string::npos) << "Should not contain incomplete_details: " << finalChunk;

    // Response status should be "completed"
    ASSERT_NE(finalChunk.find("\"status\":\"completed\""), std::string::npos) << finalChunk;

    // Should contain spec-aligned fields
    ASSERT_NE(finalChunk.find("\"error\":null"), std::string::npos) << "Should contain error:null: " << finalChunk;
    ASSERT_NE(finalChunk.find("\"store\":true"), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"truncation\":\"disabled\""), std::string::npos) << finalChunk;
    ASSERT_NE(finalChunk.find("\"metadata\":{}"), std::string::npos) << finalChunk;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeFailedEventContainsCorrectStructure) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::string failedEvent = apiHandler->serializeStreamingError("Something went wrong");

    // Should contain response.failed event type
    ASSERT_NE(failedEvent.find("\"type\":\"response.failed\""), std::string::npos) << failedEvent;
    // Should NOT contain response.completed or response.incomplete
    ASSERT_EQ(failedEvent.find("\"type\":\"response.completed\""), std::string::npos) << failedEvent;
    ASSERT_EQ(failedEvent.find("\"type\":\"response.incomplete\""), std::string::npos) << failedEvent;

    // Should contain error object with code and message
    ASSERT_NE(failedEvent.find("\"error\":{"), std::string::npos) << "Should contain error object: " << failedEvent;
    ASSERT_NE(failedEvent.find("\"code\":\"server_error\""), std::string::npos) << failedEvent;
    ASSERT_NE(failedEvent.find("\"message\":\"Something went wrong\""), std::string::npos) << failedEvent;

    // Response status should be "failed"
    ASSERT_NE(failedEvent.find("\"status\":\"failed\""), std::string::npos) << failedEvent;

    // Should include init events since they were not emitted before
    ASSERT_NE(failedEvent.find("\"type\":\"response.created\""), std::string::npos) << failedEvent;

    // Should contain sequence_number
    ASSERT_NE(failedEvent.find("\"sequence_number\""), std::string::npos) << failedEvent;

    // Should NOT contain completed_at
    auto failedPos = failedEvent.find("\"type\":\"response.failed\"");
    auto responseSection = failedEvent.substr(failedPos);
    ASSERT_EQ(responseSection.find("\"completed_at\""), std::string::npos) << "Failed response should not have completed_at: " << responseSection;
}

TEST_F(HttpOpenAIHandlerParsingTest, chatAndCompletionsFailedEventsAreEscapedOpenAiErrors) {
    const std::string errorMessage = "quote: \" slash: \\ newline:\n";
    const std::vector<std::pair<ovms::Endpoint, std::string>> requests{
        {ovms::Endpoint::CHAT_COMPLETIONS, R"({"model":"llama","stream":true,"messages":[{"role":"user","content":"hello"}]})"},
        {ovms::Endpoint::COMPLETIONS, R"({"model":"llama","stream":true,"prompt":"hello"})"}};

    for (const auto& [endpoint, request] : requests) {
        doc.Parse(request.c_str());
        ASSERT_FALSE(doc.HasParseError());
        auto apiHandler = createHandler(endpoint);
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

        rapidjson::Document error;
        const std::string serialized = apiHandler->serializeStreamingError(errorMessage);
        error.Parse(serialized.c_str());
        ASSERT_FALSE(error.HasParseError()) << serialized;
        ASSERT_TRUE(error.IsObject()) << serialized;
        ASSERT_TRUE(error.HasMember("error")) << serialized;
        const rapidjson::Value& errorObject = error["error"];
        ASSERT_TRUE(errorObject.IsObject()) << serialized;
        ASSERT_TRUE(errorObject.HasMember("type")) << serialized;
        ASSERT_TRUE(errorObject["type"].IsString()) << serialized;
        EXPECT_STREQ(errorObject["type"].GetString(), "server_error");
        ASSERT_TRUE(errorObject.HasMember("code")) << serialized;
        ASSERT_TRUE(errorObject["code"].IsInt()) << serialized;
        EXPECT_EQ(errorObject["code"].GetInt(), 500);
        ASSERT_TRUE(errorObject.HasMember("message")) << serialized;
        ASSERT_TRUE(errorObject["message"].IsString()) << serialized;
        EXPECT_EQ(std::string(errorObject["message"].GetString(), errorObject["message"].GetStringLength()), errorMessage);
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeFailedEventWithCustomErrorCode) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::string failedEvent = apiHandler->serializeFailedEvent("Invalid prompt content", ovms::ResponsesErrorCode::INVALID_PROMPT);

    ASSERT_NE(failedEvent.find("\"code\":\"invalid_prompt\""), std::string::npos) << failedEvent;
    ASSERT_NE(failedEvent.find("\"message\":\"Invalid prompt content\""), std::string::npos) << failedEvent;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeFailedEventAfterPartialStreaming) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "stream": true
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Emit init events and some deltas first
    apiHandler->serializeStreamingCreatedEvent();
    apiHandler->serializeStreamingInProgressEvent();
    serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::NONE);

    // Then fail
    std::string failedEvent = apiHandler->serializeFailedEvent("Generation aborted");

    // Should contain response.failed but NOT init events (already sent)
    ASSERT_NE(failedEvent.find("\"type\":\"response.failed\""), std::string::npos) << failedEvent;
    ASSERT_EQ(failedEvent.find("\"type\":\"response.created\""), std::string::npos) << "Should not re-emit init events: " << failedEvent;

    // Error should be present
    ASSERT_NE(failedEvent.find("\"error\":{"), std::string::npos) << failedEvent;
    ASSERT_NE(failedEvent.find("\"code\":\"server_error\""), std::string::npos) << failedEvent;
    ASSERT_NE(failedEvent.find("\"message\":\"Generation aborted\""), std::string::npos) << failedEvent;

    // Should NOT contain usage (failed responses don't include usage)
    ASSERT_EQ(failedEvent.find("\"usage\""), std::string::npos) << "Failed response should not include usage: " << failedEvent;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesIncompleteOnLength) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "max_output_tokens": 5
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::LENGTH);

    // Should have status "incomplete"
    ASSERT_NE(serialized.find("\"status\":\"incomplete\""), std::string::npos) << serialized;
    // Should have incomplete_details with reason
    ASSERT_NE(serialized.find("\"incomplete_details\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"reason\":\"max_tokens\""), std::string::npos) << serialized;
    // Should NOT have completed_at
    ASSERT_EQ(serialized.find("\"completed_at\""), std::string::npos) << serialized;
    // Should NOT have status "completed"
    ASSERT_EQ(serialized.find("\"status\":\"completed\""), std::string::npos) << serialized;

    // Should contain spec-aligned fields
    ASSERT_NE(serialized.find("\"store\":true"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"truncation\":\"disabled\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"metadata\":{}"), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseForResponsesCompletedOnStop) {
    std::string json = R"({
    "model": "llama",
    "input": "What is OpenVINO?",
    "max_output_tokens": 5
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    // Should have status "completed"
    ASSERT_NE(serialized.find("\"status\":\"completed\""), std::string::npos) << serialized;
    // Should have completed_at
    ASSERT_NE(serialized.find("\"completed_at\""), std::string::npos) << serialized;
    // Should NOT have incomplete_details
    ASSERT_EQ(serialized.find("\"incomplete_details\""), std::string::npos) << serialized;

    // Should contain spec-aligned fields
    ASSERT_NE(serialized.find("\"store\":true"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"truncation\":\"disabled\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"metadata\":{}"), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseCompletionsIncludesVerbosePayloadWhenEnabled) {
    std::string json = R"({
    "model": "llama",
    "stream": false,
    "prompt": "What is OpenVINO?"
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    apiHandler->setCachedPromptTokensUsage(4);
    apiHandler->enableVerboseResponse("templated prompt");
    apiHandler->appendVerboseRawText("OVMS");

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS"));
    deltas.push_back(makeFinishChunk());
    rapidjson::Document parsed;
    parsed.Parse(apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP).c_str());
    ASSERT_FALSE(parsed.HasParseError());
    ASSERT_TRUE(parsed.HasMember("usage"));
    EXPECT_FALSE(parsed["usage"].HasMember("prompt_tokens_details"));
    ASSERT_TRUE(parsed.HasMember("__verbose"));
    ASSERT_TRUE(parsed["__verbose"].IsObject());
    ASSERT_STREQ(parsed["__verbose"]["prompt"].GetString(), "templated prompt");
    ASSERT_STREQ(parsed["__verbose"]["content"].GetString(), "OVMS");
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeUnaryResponseCompletionsGenerationOutputIncludesVerbosePayloadWhenEnabled) {
    std::string json = R"({
    "model": "llama",
    "stream": false,
    "prompt": "What is OpenVINO?"
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    apiHandler->enableVerboseResponse("templated prompt");
    apiHandler->appendVerboseRawText("OVMS");

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("OVMS"));
    deltas.push_back(makeFinishChunk());
    rapidjson::Document parsed;
    parsed.Parse(apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP).c_str());
    ASSERT_FALSE(parsed.HasParseError());
    ASSERT_TRUE(parsed.HasMember("__verbose"));
    ASSERT_TRUE(parsed["__verbose"].IsObject());
    ASSERT_STREQ(parsed["__verbose"]["prompt"].GetString(), "templated prompt");
    ASSERT_STREQ(parsed["__verbose"]["content"].GetString(), "OVMS");
}

TEST_F(HttpOpenAIHandlerParsingTest, serializeStreamingChunkCompletionsIncludesVerbosePayloadOnlyOnFinalChunk) {
    std::string json = R"({
    "model": "llama",
    "stream": true,
    "prompt": "What is OpenVINO?"
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    uint32_t maxTokensLimit = 100;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    apiHandler->enableVerboseResponse("templated prompt");

    rapidjson::Document intermediate;
    intermediate.Parse(serializeStreamingChunkFromText(*apiHandler, "Hello", ov::genai::GenerationFinishReason::NONE).c_str());
    ASSERT_FALSE(intermediate.HasParseError());
    ASSERT_FALSE(intermediate.HasMember("__verbose"));

    apiHandler->setVerboseRawText("Hello world");

    rapidjson::Document finalChunk;
    finalChunk.Parse(serializeStreamingChunkFromText(*apiHandler, " world", ov::genai::GenerationFinishReason::STOP).c_str());
    ASSERT_FALSE(finalChunk.HasParseError());
    ASSERT_TRUE(finalChunk.HasMember("__verbose"));
    ASSERT_TRUE(finalChunk["__verbose"].IsObject());
    ASSERT_STREQ(finalChunk["__verbose"]["prompt"].GetString(), "templated prompt");
    ASSERT_STREQ(finalChunk["__verbose"]["content"].GetString(), "Hello world");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMultipleMessagesSucceeds) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "What is in this image?"
          },
          {
            "type": "image_url",
            "image_url": {
              "url":  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="
            }
          }
        ]
      },
      {
        "role": "assistant",
        "content": [
          {
            "type": "text",
            "text": "No idea my friend."
          }
        ]
      },
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "What about this one?"
          },
          {
            "type": "image_url",
            "image_url": {
              "url":  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="
            }
          }
        ]
      },
      {
        "role": "assistant",
        "content": [
          {
            "type": "text",
            "text": "Same thing. I'm not very good with images."
          }
        ]
      },
      {
        "role": "user",
        "content": "You were not trained with images, were you?"
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());
    // After Phase 6: images are preserved as JsonContainer arrays; imageHistory no longer populated.
    // Messages 0 and 2 (user + image) have array content preserved.
    EXPECT_TRUE(apiHandler->getChatHistory()[0]["content"].is_array());
    EXPECT_EQ(apiHandler->getChatHistory()[0]["content"][1]["type"].as_string().value_or(""), "image_url");
    EXPECT_TRUE(apiHandler->getChatHistory()[2]["content"].is_array());
    EXPECT_EQ(apiHandler->getChatHistory()[2]["content"][1]["type"].as_string().value_or(""), "image_url");
    // Messages 1 and 3 (assistant, text-only array) are preserved as arrays;
    // TextContentNormalizationProcessor flattens them downstream.
    EXPECT_TRUE(apiHandler->getChatHistory()[1]["content"].is_array());
    EXPECT_EQ(apiHandler->getChatHistory()[1]["content"][0]["text"].as_string().value_or(""), "No idea my friend.");
    EXPECT_TRUE(apiHandler->getChatHistory()[3]["content"].is_array());
    EXPECT_EQ(apiHandler->getChatHistory()[3]["content"][0]["text"].as_string().value_or(""), "Same thing. I'm not very good with images.");
    // processedJson is no longer consumed by production code; omit brittle format assertions.
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMessagesWithInvalidContentTypeFails) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "What is in this image?"
          },
          {
            "type": "INVALID"
          }
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseMessages(), absl::InvalidArgumentError("Unsupported content type"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMessagesEmptyContentArrayPreservesArray) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": []
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    // Empty content arrays are accepted and preserved as-is. The
    // EmptyContentArrayNormalizationProcessor converts them to null downstream.
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1u);
    auto content = chatHistory[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content.size(), 0u);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMessagesWithNoContentFieldAddsEmptyStringToChatHistory) {
    // Assistant turns that carry only tool_calls legitimately omit the "content" field.
    // parseMessages injects an empty-string content entry so chat templates always see
    // the field.  Verifies the JsonContainer proxy write-through: lastMessage["content"] = ""
    // on the value returned by chatHistory.last() DOES persist in chatHistory.
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
      },
      {"role": "tool", "tool_call_id": "c1", "content": "result"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler =
        std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 2u);
    // The assistant turn had no "content" key — parseMessages must have injected "".
    EXPECT_TRUE(chatHistory[0].contains("content"));
    EXPECT_EQ(chatHistory[0]["content"].as_string().value_or("MISSING"), "");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMessagesMultipleTextItemsPreservesContentArray) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "First part."
          },
          {
            "type": "text",
            "text": "Second part."
          }
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());
    // Content arrays are preserved; flattening is done by TextContentNormalizationProcessor downstream.
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    auto content = chatHistory[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "First part.");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["text"].as_string().value_or(""), "Second part.");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingMessagesTextAndImageMixedContentPreservesArray) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Before image."
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="
            }
          },
          {
            "type": "text",
            "text": "After image."
          }
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());
    // Content array with images is preserved as JsonContainer for ImageDecodingProcessor.
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    auto content = chatHistory[0]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "Before image.");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "image_url");
    EXPECT_EQ(content[2]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[2]["text"].as_string().value_or(""), "After image.");
    // imageHistory is no longer populated at parse time; decoding deferred.
}

TEST_F(HttpOpenAIHandlerParsingTest, maxTokensValueDefaultToMaxTokensLimit) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "valid prompt"
          }
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    uint32_t maxTokensLimit = 10;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getMaxTokens().has_value());
    EXPECT_EQ(apiHandler->getMaxTokens().value(), maxTokensLimit);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingRequestWithNullParametersChat) {
    std::vector<std::string> chatParamsThatAcceptNull = {"stream", "stream_options", "ignore_eos", "frequency_penalty", "presence_penalty", "repetition_penalty",
        "length_penalty", "temperature", "top_p", "top_k", "seed", "stop", "include_stop_str_in_output", "best_of", "n", "num_assistant_tokens", "assistant_confidence_threshold",
        "branching_factor", "tree_depth",
        "logprobs", "max_tokens", "max_completion_tokens", "tools", "tool_choice"};
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    for (auto param : chatParamsThatAcceptNull) {
        std::string json = R"({
      "model": "llama",
      ")" + param + R"(": null,
      "messages": [
        {
          "role": "user",
          "content": [
            {
              "type": "text",
              "text": "valid prompt"
            }
          ]
        }
      ]
    })";
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError());
        std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingRequestWithNullParametersCompletions) {
    std::vector<std::string> chatParamsThatAcceptNull = {"stream", "stream_options", "ignore_eos", "frequency_penalty", "presence_penalty", "repetition_penalty",
        "length_penalty", "temperature", "top_p", "top_k", "seed", "stop", "include_stop_str_in_output", "best_of", "n", "num_assistant_tokens", "assistant_confidence_threshold",
        "branching_factor", "tree_depth",
        "logprobs", "max_tokens", "echo"};
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    for (auto param : chatParamsThatAcceptNull) {
        std::string json = R"({
      "model": "llama",
      ")" + param + R"(": null,
      "prompt": "valid prompt"
    })";
        doc.Parse(json.c_str());
        ASSERT_FALSE(doc.HasParseError());
        std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingBranchingFactorAndTreeDepthParsedCorrectly) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "branching_factor": 4,
    "tree_depth": 3
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    ASSERT_TRUE(apiHandler->getRequest().branchingFactor.has_value());
    EXPECT_EQ(apiHandler->getRequest().branchingFactor.value(), 4u);
    ASSERT_TRUE(apiHandler->getRequest().treeDepth.has_value());
    EXPECT_EQ(apiHandler->getRequest().treeDepth.value(), 3u);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingBranchingFactorNonUintReturnsError) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "branching_factor": -1
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_NE(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingTreeDepthNonUintReturnsError) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "tree_depth": -1
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_NE(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAssistedDecodingParametersWithWrongTypeReturnsError) {
    const std::vector<std::pair<std::string, std::string>> invalidParameters = {
        {"num_assistant_tokens", R"("abc")"},
        {"num_assistant_tokens", "-5"},
        {"num_assistant_tokens", "2.5"},
        {"num_assistant_tokens", "true"},
        {"assistant_confidence_threshold", R"("high")"},
        {"assistant_confidence_threshold", "true"},
        {"max_ngram_size", R"("x")"},
        {"max_ngram_size", "-1"},
        {"max_ngram_size", "2.5"},
        {"max_ngram_size", "true"},
    };
    for (const auto& [param, value] : invalidParameters) {
        SCOPED_TRACE(param + ": " + value);
        std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    ")" + param + R"(": )" +
                           value + R"(
  })";
        rapidjson::Document localDoc;
        localDoc.Parse(json.c_str());
        ASSERT_FALSE(localDoc.HasParseError());
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(localDoc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
        auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
        EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
        EXPECT_NE(std::string(status.message()).find(param), std::string::npos) << status.message();
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAssistedDecodingParametersParsedCorrectly) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "num_assistant_tokens": 5,
    "assistant_confidence_threshold": 1,
    "max_ngram_size": 3
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    ASSERT_TRUE(apiHandler->getRequest().numAssistantTokens.has_value());
    EXPECT_EQ(apiHandler->getRequest().numAssistantTokens.value(), 5);
    ASSERT_TRUE(apiHandler->getRequest().assistantConfidenceThreshold.has_value());
    EXPECT_FLOAT_EQ(apiHandler->getRequest().assistantConfidenceThreshold.value(), 1.0f);
    ASSERT_TRUE(apiHandler->getRequest().maxNgramSize.has_value());
    EXPECT_EQ(apiHandler->getRequest().maxNgramSize.value(), 3);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAssistedDecodingParametersSetToNullAreLeftUnset) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hi"}],
    "num_assistant_tokens": null,
    "assistant_confidence_threshold": null,
    "max_ngram_size": null
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_FALSE(apiHandler->getRequest().numAssistantTokens.has_value());
    EXPECT_FALSE(apiHandler->getRequest().assistantConfidenceThreshold.has_value());
    EXPECT_FALSE(apiHandler->getRequest().maxNgramSize.has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesMaxOutputTokensSetsLimit) {
    std::string json = R"({
    "model": "llama",
    "input": "valid prompt",
    "max_output_tokens": 42
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getMaxTokens().has_value());
    EXPECT_EQ(apiHandler->getMaxTokens().value(), 42);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesMaxCompletionTokensIsIgnored) {
    std::string json = R"({
    "model": "llama",
    "input": "valid prompt",
    "max_completion_tokens": 50
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    // max_completion_tokens should be ignored for RESPONSES endpoint, so maxTokens should not be 50
    EXPECT_FALSE(apiHandler->getMaxTokens().has_value() && apiHandler->getMaxTokens().value() == 50);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesMaxTokensIsIgnored) {
    std::string json = R"({
    "model": "llama",
    "input": "valid prompt",
    "max_tokens": 50
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    // max_tokens should be ignored for RESPONSES endpoint, so maxTokens should not be 50
    EXPECT_FALSE(apiHandler->getMaxTokens().has_value() && apiHandler->getMaxTokens().value() == 50);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesNStreamingIsRejected) {
    std::string json = R"({
    "model": "llama",
    "input": "valid prompt",
    "stream": true,
    "n": 2
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("n greater than 1 is not supported for Responses API streaming"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesNUnaryIsAccepted) {
    std::string json = R"({
    "model": "llama",
    "input": "valid prompt",
    "best_of": 3,
    "n": 2
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 100;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesTextFormatJsonSchemaSetsResponseFormat) {
    std::string json = R"({
        "model": "llama",
        "input": "valid prompt",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "IntBox",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "integer"
                        }
                    },
                    "required": ["value"]
                }
            }
        }
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    ASSERT_TRUE(apiHandler->getResponseFormat().has_value());

    std::string expectedResponseFormat = R"({"type":"structural_tag","format":{"type":"json_schema","json_schema":{"name":"IntBox","strict":true,"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]}}})";
    rapidjson::Document expectedDoc;
    expectedDoc.Parse(expectedResponseFormat.c_str());
    ASSERT_FALSE(expectedDoc.HasParseError());

    rapidjson::Document actualDoc;
    actualDoc.Parse(apiHandler->getResponseFormat().value().c_str());
    ASSERT_FALSE(actualDoc.HasParseError());
    EXPECT_TRUE(expectedDoc == actualDoc);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesTextFormatAndResponseFormatConflictFails) {
    std::string json = R"({
        "model": "llama",
        "input": "valid prompt",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "string"
                        }
                    },
                    "required": ["a"]
                }
            }
        },
        "text": {
            "format": {
                "type": "json_schema",
                "name": "IntBox",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {
                            "type": "integer"
                        }
                    },
                    "required": ["value"]
                }
            }
        }
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("Provide only one of response_format or text.format"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesFlatFunctionToolsSucceeds) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": "auto",
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {
              "type": "string",
              "description": "The city and state, e.g. San Francisco, CA"
            },
            "unit": {
              "type": "string",
              "enum": ["celsius", "fahrenheit"]
            }
          },
          "required": ["location", "unit"]
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "auto");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesToolChoiceFunctionObjectSucceeds) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": {
      "type": "function",
      "name": "get_current_weather"
    },
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      },
      {
        "type": "function",
        "name": "unused_tool",
        "parameters": {
          "type": "object",
          "properties": {
            "arg": {"type": "string"}
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "get_current_weather");
}

TEST_F(HttpOpenAIHandlerParsingTest, SerializeResponsesUnaryResponseContainsFunctionTools) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": "auto",
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Sunny"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"object\":\"response\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"tools\":[{"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"type\":\"function\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"name\":\"get_current_weather\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, SerializeResponsesUnaryResponseContainsFunctionToolChoiceObject) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": {
      "type": "function",
      "name": "get_current_weather"
    },
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("Sunny"));
    deltas.push_back(makeFinishChunk());
    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);
    ASSERT_NE(serialized.find("\"tool_choice\":{"), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"type\":\"function\""), std::string::npos) << serialized;
    ASSERT_NE(serialized.find("\"name\":\"get_current_weather\""), std::string::npos) << serialized;
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesToolChoiceFunctionObjectMissingNameFails) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": {
      "type": "function"
    },
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("tool_choice.name is not a valid string"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesToolChoiceFunctionObjectNameNotStringFails) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": {
      "type": "function",
      "name": 7
    },
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("tool_choice.name is not a valid string"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputImageUrlObjectSucceeds) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "what is in this image?"},
          {"type": "input_image", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg=="}}
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    // Image URL is preserved as JsonContainer in chatHistory for ImageDecodingProcessor.
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_TRUE(chatHistory[0]["content"].is_array());
    EXPECT_EQ(chatHistory[0]["content"][1]["type"].as_string().value_or(""), "image_url");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputImageWithoutImageUrlFails) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "what is in this image?"},
          {"type": "input_image"}
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("input_image requires image_url field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputImageUrlInvalidTypeFails) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "what is in this image?"},
          {"type": "input_image", "image_url": 123}
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("input_image.image_url must be a string or object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesUnsupportedContentTypeFails) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {
        "role": "user",
        "content": [
          {"type": "input_text", "text": "hi"},
          {"type": "input_unsupported", "audio": "abc"}
        ]
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("unsupported input content item type: input_unsupported"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesMissingContentFails) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {"role": "user"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("input item is missing required content field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesEmptyContentArrayFails) {
    std::string json = R"({
    "model": "llama",
    "input": [
      {"role": "user", "content": []}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler =
        std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("input item content array must not be empty"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesUnsupportedToolTypeFails) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": "auto",
    "tools": [
      {
        "type": "web_search_preview"
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::InvalidArgumentError("Only function tools are supported"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesToolChoiceNoneRemovesTools) {
    std::string json = R"({
    "model": "llama",
    "input": "What is the weather like in Boston today?",
    "tool_choice": "none",
    "tools": [
      {
        "type": "function",
        "name": "get_current_weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIResponsesHandler> apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_FALSE(apiHandler->areToolsAvailable());
    EXPECT_EQ(apiHandler->getToolChoice(), "none");
}

// Provide get_weather2 but take none
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided1_ChoiceNone) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"("none")";
    assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{});
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_ParsesToolsJsonContainerOnDemand) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "What is the weather?"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler =
        std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);

    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto toolParsingResult = apiHandler->parseToolsToJsonContainer();
    ASSERT_TRUE(toolParsingResult.ok());
    const auto& tools = toolParsingResult.value();
    ASSERT_TRUE(tools.has_value());
    EXPECT_TRUE(tools->is_array());
    ASSERT_EQ(tools->size(), 1);
    ASSERT_TRUE((*tools)[0]["function"]["name"].as_string().has_value());
    EXPECT_EQ((*tools)[0]["function"]["name"].as_string().value(), "get_weather");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesPreservesStringReasoningContentInChatHistory) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "reasoning_content": "thinking about greeting", "content": "Hi there!"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler =
        std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 2);
    EXPECT_EQ(chatHistory[1]["role"], "assistant");
    EXPECT_EQ(chatHistory[1]["content"], "Hi there!");
    ASSERT_TRUE(chatHistory[1].contains("reasoning_content"));
    EXPECT_EQ(chatHistory[1]["reasoning_content"], "thinking about greeting");
}

TEST_F(HttpOpenAIHandlerParsingTest, OutputParserInitializationDependsOnParserNames) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "hello"
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    auto withoutParserNames = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    withoutParserNames->initOutputParser({});
    EXPECT_EQ(withoutParserNames->getOutputParser(), nullptr);

    auto withParserNames = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, "llama3", "");
    ASSERT_EQ(withParserNames->parseRequest(/*maxTokensLimit=*/std::nullopt, /*bestOfLimit=*/0, /*maxModelLength=*/std::nullopt), absl::OkStatus());
    EXPECT_EQ(withParserNames->getOutputParser(), nullptr);
    withParserNames->initOutputParser({});
    EXPECT_NE(withParserNames->getOutputParser(), nullptr);
}

TEST_F(HttpOpenAIHandlerParsingTest, SerializeUnaryResponseVLMDecodedResultsWithToolParser) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "hello"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());

    uint32_t maxTokensLimit = 64;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer, "hermes3", "");

    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeContentDelta("I will call a tool."));
    deltas.push_back(makeToolCallFirstDelta("tc-001", "get_weather"));
    deltas.push_back(makeToolCallArgsDelta("{\"location\":\"Paris\"}"));
    deltas.push_back(makeFinishChunk());

    std::string serialized = apiHandler->serializeUnaryResponse(deltas, ov::genai::GenerationFinishReason::STOP);

    rapidjson::Document responseDoc;
    responseDoc.Parse(serialized.c_str());
    ASSERT_FALSE(responseDoc.HasParseError());
    ASSERT_TRUE(responseDoc.IsObject());

    ASSERT_TRUE(responseDoc.HasMember("choices"));
    ASSERT_TRUE(responseDoc["choices"].IsArray());
    ASSERT_EQ(responseDoc["choices"].Size(), 1);

    const auto& choice = responseDoc["choices"][0];
    ASSERT_TRUE(choice.IsObject());
    ASSERT_TRUE(choice.HasMember("finish_reason"));
    ASSERT_TRUE(choice["finish_reason"].IsString());
    EXPECT_STREQ(choice["finish_reason"].GetString(), "tool_calls");

    ASSERT_TRUE(choice.HasMember("message"));
    ASSERT_TRUE(choice["message"].IsObject());
    const auto& message = choice["message"];

    ASSERT_TRUE(message.HasMember("content"));
    ASSERT_TRUE(message["content"].IsString());
    EXPECT_STREQ(message["content"].GetString(), "I will call a tool.");

    ASSERT_TRUE(message.HasMember("tool_calls"));
    ASSERT_TRUE(message["tool_calls"].IsArray());
    ASSERT_EQ(message["tool_calls"].Size(), 1);

    const auto& toolCall = message["tool_calls"][0];
    ASSERT_TRUE(toolCall.IsObject());
    ASSERT_TRUE(toolCall.HasMember("id"));
    ASSERT_TRUE(toolCall["id"].IsString());
    EXPECT_GT(std::string(toolCall["id"].GetString()).size(), 0);
    ASSERT_TRUE(toolCall.HasMember("function"));
    ASSERT_TRUE(toolCall["function"].IsObject());
    ASSERT_TRUE(toolCall["function"].HasMember("name"));
    EXPECT_STREQ(toolCall["function"]["name"].GetString(), "get_weather");
    ASSERT_TRUE(toolCall["function"].HasMember("arguments"));
    EXPECT_STREQ(toolCall["function"]["arguments"].GetString(), "{\"location\":\"Paris\"}");

    ASSERT_TRUE(responseDoc.HasMember("object"));
    EXPECT_STREQ(responseDoc["object"].GetString(), "chat.completion");
    ASSERT_TRUE(responseDoc.HasMember("model"));
    EXPECT_STREQ(responseDoc["model"].GetString(), "llama");

    ASSERT_TRUE(responseDoc.HasMember("usage"));
    ASSERT_TRUE(responseDoc["usage"].IsObject());
    ASSERT_TRUE(responseDoc["usage"].HasMember("completion_tokens"));
    // Not checking exact values as results are mocked, just ensuring they are present and of correct type
    EXPECT_TRUE(responseDoc["usage"]["completion_tokens"].IsUint());
}

// Provide get_weather1, get_weather2, get_weather3 but take only first one - get_weather1
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceFirst) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function", "function": {"name": "get_weather1"}})";
    assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{"get_weather1"});
}

// Provide get_weather1, get_weather2, get_weather3 but take only second one - get_weather2
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceMiddle) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function", "function": {"name": "get_weather2"}})";
    assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{"get_weather2"});
}

// Provide get_weather1, get_weather2, get_weather3 but take only second one - get_weather2
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceLast) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function", "function": {"name": "get_weather3"}})";
    assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{"get_weather3"});
}

// Provide get_weather1, get_weather2, get_weather3 but take one - get_weather4 which does not exist
// Reject a named choice that does not match any provided tool.
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceNotInProvidedList) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function", "function": {"name": "get_weather4"}})";
    assertRequestWithTools(providedTools, toolsChoice, absl::StatusCode::kInvalidArgument);
}

// Provide get_weather1, get_weather2, get_weather3 but tool_choice is not of type function
// Expect that tool is picked anyway
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceIsNotOfTypeFunction) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "INVALID_TYPE", "function": {"name": "get_weather3"}})";
    assertRequestWithTools(providedTools, toolsChoice, std::vector<std::string>{"get_weather3"});
}

// Provide get_weather1, get_weather2, get_weather3 but tool_choice is not an object, string but a number
// Expect error
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceIsANumber) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = "2";
    assertRequestWithTools(providedTools, toolsChoice, absl::StatusCode::kInvalidArgument);
}

// Provide get_weather1, get_weather2, get_weather3 but tool_choice is not an object, but a string selecting first tool
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceIsAString) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = "\"get_weather1\"";
    assertRequestWithTools(providedTools, toolsChoice, absl::StatusCode::kInvalidArgument);
}

// Provide get_weather1, get_weather2, get_weather3 but tool_choice object has name which is not string
// Expect error
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceObjectNameIsNotString) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function", "function": {"name": 4}})";
    assertRequestWithTools(providedTools, toolsChoice, absl::StatusCode::kInvalidArgument);
}

// Provide get_weather1, get_weather2, get_weather3 but tool_choice object has no function field
// Expect error
TEST_F(HttpOpenAIHandlerParsingTest, ParseRequestWithTools_Provided3_ChoiceObjectMissingFunctionField) {
    std::string providedTools = R"(
       {"type": "function", "function": {"name": "get_weather1", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather2", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}},
       {"type": "function", "function": {"name": "get_weather3", "description": "Get current temperature for a given location.", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City and country e.g. Bogot\u00e1, Colombia"}}, "required": ["location"], "additionalProperties": false}, "strict": true}}
)";
    std::string toolsChoice = R"({"type": "function"})";
    assertRequestWithTools(providedTools, toolsChoice, absl::StatusCode::kInvalidArgument);
}

TEST_F(HttpOpenAIHandlerTest, V3ApiWithNonLLMCalculator) {
    handler.reset();
    server.setShutdownRequest(1);
    t->join();
    server.setShutdownRequest(0);
    SetUpServer(getGenericFullPathForSrcTest("/ovms/src/test/mediapipe/config_mediapipe_dummy_kfs.json").c_str());
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    std::string requestBody = R"(
        {
            "model": "mediapipeDummyKFS",
            "stream": false,
            "messages": []
        }
    )";

    EXPECT_CALL(*writer, PartialReplyEnd()).Times(0);
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(0);
    EXPECT_CALL(*writer, IsDisconnected()).Times(0);

    auto status = handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_GRAPH_ADD_PACKET_INPUT_STREAM);
}

TEST_F(HttpOpenAIHandlerTest, DefaultContentTypeJSON) {
    std::string requestBody = "";
    endpoint = "/v1/chat/completions";
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    ASSERT_NE(  // Not equal because we do not expect for the workload to be processed
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    ASSERT_EQ(responseComponents.contentType, ovms::ContentType::JSON);
}

TEST_F(HttpOpenAIHandlerTest, MetricsEndpointContentTypePlainText) {
    std::string requestBody = "";
    endpoint = "/metrics";
    ASSERT_EQ(handler->parseRequestComponents(comp, "GET", endpoint, headers), ovms::StatusCode::OK);
    ASSERT_NE(  // Not equal because we do not expect for the workload to be processed
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    ASSERT_EQ(responseComponents.contentType, ovms::ContentType::PLAIN_TEXT);
}

TEST_F(HttpOpenAIHandlerParsingTest, responseFormatValid) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "prompt"
      }
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "schema": {
          "type": "object",
          "properties": {
            "text": {
              "type": "string"
            }
          },
          "required": ["text"]
        }
      }
    }
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    // Response format is converted from OpenAI compatible to XGrammar compatible
    std::string expectedResponseFormat = R"({"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}})";
    uint32_t bestOfLimit = 0;
    uint32_t maxTokensLimit = 30;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getResponseFormat().has_value());

    // Compare JSONs
    rapidjson::Document expectedDoc;
    expectedDoc.Parse(expectedResponseFormat.c_str());
    ASSERT_FALSE(expectedDoc.HasParseError());

    rapidjson::Document actualDoc;
    actualDoc.Parse(apiHandler->getResponseFormat().value().c_str());
    ASSERT_FALSE(actualDoc.HasParseError());

    EXPECT_TRUE(expectedDoc == actualDoc);
}

TEST_F(HttpOpenAIHandlerParsingTest, responseFormatMissingSchema) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "prompt"
      }
    ],  
    "response_format": {
      "type": "json_schema",
      "json_schema": "invalid_schema"
      }
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    uint32_t bestOfLimit = 0;
    uint32_t maxTokensLimit = 10;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    // Response format content is not validated by OVMS. Any error would be raised by XGrammar during generation config validation which happens after request parsing.
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
}

TEST_F(HttpOpenAIHandlerParsingTest, responseFormatNullValue) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {
        "role": "user",
        "content": "prompt"
      }
    ],
    "response_format": null
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    uint32_t bestOfLimit = 0;
    uint32_t maxTokensLimit = 10;
    std::optional<uint32_t> maxModelLength;
    std::shared_ptr<ovms::OpenAIChatCompletionsHandler> apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    EXPECT_FALSE(apiHandler->getResponseFormat().has_value());
}

// ==================== HttpOpenAIHandlerWithQueueTest ====================
// Same as HttpOpenAIHandlerTest but uses config with graph_queue_size=1
// to verify the graph pool (GraphQueue) path works correctly.
class HttpOpenAIHandlerWithQueueTest : public ::testing::Test {
protected:
    EnvGuard envGuard;
    ovms::Server& server = ovms::Server::instance();
    std::unique_ptr<ovms::HttpRestApiHandler> handler;

    std::unique_ptr<std::thread> t;
    std::string port = "9173";

    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    std::string endpoint = "/v1/chat/completions";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    ovms::HttpResponseComponents responseComponents;

    void SetUpServer(const char* configPath) {
        ::SetUpServer(this->t, this->server, this->port, configPath);
        EnsureServerStartedWithTimeout(this->server, 5);
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5);
    }

    void SetUp() {
        envGuard.set("OVMS_GRAPH_QUEUE_OFF", "0");
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        SetUpServer(getGenericFullPathForSrcTest("/ovms/src/test/mediapipe/config_mediapipe_openai_chat_completions_mock_with_queue.json").c_str());
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    void TearDown() {
        handler.reset();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
    }
};

TEST_F(HttpOpenAIHandlerWithQueueTest, UnaryWithQueue) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    )";

    const std::string URI = "/v1/something";
    ASSERT_EQ(
        handler->dispatchToProcessor(URI, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);

    std::string expectedResponse = R"(URI: /v1/something
Key: content-type; Value: application/json
Body:

        {
            "model": "gpt",
            "stream": false,
            "messages": []
        }
    
JSON Parser:
{"model":"gpt","stream":false,"messages":[]}012345678)";
    ASSERT_EQ(response, expectedResponse);
}

TEST_F(HttpOpenAIHandlerWithQueueTest, StreamWithQueue) {
    std::string requestBody = R"(
        {
            "model": "gpt",
            "stream": true,
            "messages": []
        }
    )";

    EXPECT_CALL(*writer, PartialReplyBegin(::testing::_)).WillOnce(testing::Invoke([](std::function<void()> fn) { fn(); }));
    EXPECT_CALL(*writer, PartialReplyEnd()).Times(1);
    // The calculator produces 9 packets (timestamps 0-8) via loopback,
    // each containing the accumulated body + timestamp. The '8' in the body stops the loop.
    EXPECT_CALL(*writer, PartialReply(::testing::_)).Times(9);
    EXPECT_CALL(*writer, IsDisconnected()).Times(9);

    ASSERT_EQ(
        handler->dispatchToProcessor("/v1/completions", requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::PARTIAL_END);

    // For streaming, the response body stays empty (content goes through PartialReply callbacks)
    ASSERT_EQ(response, "");
}
TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsWithBooleanValue) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {"enable_thinking": true}
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    const auto& kwargs = kwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_TRUE(kwargs->is_object());
    ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), true);
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsWithMultipleValues) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {"enable_thinking": false, "custom_param": "value"}
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    const auto& kwargs = kwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_TRUE(kwargs->is_object());
    ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), false);
    ASSERT_TRUE((*kwargs)["custom_param"].as_string().has_value());
    EXPECT_EQ((*kwargs)["custom_param"].as_string().value(), "value");
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsEmptyObject) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {}
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    const auto& kwargs = kwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_TRUE(kwargs->is_object());
    EXPECT_EQ(kwargs->size(), 0);
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsNull) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": null
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    EXPECT_FALSE(kwargsStatus.value().has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsAbsent) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    EXPECT_FALSE(kwargsStatus.value().has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsInvalidString) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": "not_an_object"
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_FALSE(kwargsStatus.ok());
    EXPECT_EQ(kwargsStatus.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(kwargsStatus.status().message()), ::testing::HasSubstr("chat_template_kwargs must be an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsInvalidArray) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": [1, 2, 3]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_FALSE(kwargsStatus.ok());
    EXPECT_EQ(kwargsStatus.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(kwargsStatus.status().message()), ::testing::HasSubstr("chat_template_kwargs must be an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsInvalidNumber) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": 42
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_FALSE(kwargsStatus.ok());
    EXPECT_EQ(kwargsStatus.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(kwargsStatus.status().message()), ::testing::HasSubstr("chat_template_kwargs must be an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, parseChatTemplateKwargsWithNestedObject) {
    std::string json = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {"documents": [{"title": "doc1", "text": "content1"}], "enable_thinking": true}
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    const auto& kwargs = kwargsStatus.value();
    ASSERT_TRUE(kwargs.has_value());
    EXPECT_TRUE(kwargs->is_object());
    ASSERT_TRUE((*kwargs)["enable_thinking"].as_bool().has_value());
    EXPECT_EQ((*kwargs)["enable_thinking"].as_bool().value(), true);
    EXPECT_TRUE((*kwargs)["documents"].is_array());
    EXPECT_EQ((*kwargs)["documents"].size(), 1);
}

// Integration test: verifies that chat_template_kwargs extracted from request
// are actually consumed by GenAI tokenizer.apply_chat_template as extra_context.
// This mirrors the non-Python (#else) path in GenAiServable::prepareInputs.
TEST_F(HttpOpenAIHandlerParsingTest, chatTemplateKwargsConsumedByApplyChatTemplate) {
    // Set a custom chat template that branches on enable_thinking kwarg
    std::string chatTemplate = R"({% if enable_thinking is defined and enable_thinking %}<think>{% endif %}{% for message in messages %}{{ message['content'] }}{% endfor %}{% if enable_thinking is defined and enable_thinking %}</think>{% endif %})";
    tokenizer->set_chat_template(chatTemplate);

    // Parse request with enable_thinking = true
    std::string jsonTrue = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {"enable_thinking": true}
  })";
    doc.Parse(jsonTrue.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());

    // Extract kwargs and chat history - same as servable code does
    auto kwargsStatus = apiHandler->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsStatus.ok());
    const auto& chatTemplateKwargs = kwargsStatus.value();
    ov::genai::ChatHistory& chatHistory = apiHandler->getChatHistory();

    // Call apply_chat_template with extra_context, exactly as the servable does
    constexpr bool addGenerationPrompt = true;
    std::string result = tokenizer->apply_chat_template(chatHistory, addGenerationPrompt, {}, std::nullopt, chatTemplateKwargs);
    EXPECT_EQ(result, "<think>hello</think>");

    // Now test with enable_thinking = false
    rapidjson::Document docFalse;
    std::string jsonFalse = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}],
    "chat_template_kwargs": {"enable_thinking": false}
  })";
    docFalse.Parse(jsonFalse.c_str());
    ASSERT_FALSE(docFalse.HasParseError());
    auto apiHandlerFalse = std::make_shared<ovms::OpenAIChatCompletionsHandler>(docFalse, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandlerFalse->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsFalseStatus = apiHandlerFalse->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsFalseStatus.ok());
    std::string resultFalse = tokenizer->apply_chat_template(apiHandlerFalse->getChatHistory(), addGenerationPrompt, {}, std::nullopt, kwargsFalseStatus.value());
    EXPECT_EQ(resultFalse, "hello");

    // And with no kwargs at all
    rapidjson::Document docNone;
    std::string jsonNone = R"({
    "model": "llama",
    "messages": [{"role": "user", "content": "hello"}]
  })";
    docNone.Parse(jsonNone.c_str());
    ASSERT_FALSE(docNone.HasParseError());
    auto apiHandlerNone = std::make_shared<ovms::OpenAIChatCompletionsHandler>(docNone, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandlerNone->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength), absl::OkStatus());
    auto kwargsNoneStatus = apiHandlerNone->parseChatTemplateKwargsToJsonContainer();
    ASSERT_TRUE(kwargsNoneStatus.ok());
    std::string resultNone = tokenizer->apply_chat_template(apiHandlerNone->getChatHistory(), addGenerationPrompt, {}, std::nullopt, kwargsNoneStatus.value());
    EXPECT_EQ(resultNone, "hello");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesToolCallsStoredInChatHistory) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "user", "content": "What is the weather like in Paris today?"},
      {"role": "assistant", "content": null, "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Paris\"}"}}]},
      {"role": "tool", "tool_call_id": "call_123", "name": "get_weather", "content": "15 degrees Celsius"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    ov::genai::ChatHistory& history = apiHandler->getChatHistory();
    ASSERT_EQ(history.size(), 3);

    // Message 0: user message with role and content
    auto msg0 = history[0];
    ASSERT_TRUE(msg0.contains("role"));
    EXPECT_EQ(msg0["role"].get_string(), "user");
    ASSERT_TRUE(msg0.contains("content"));
    EXPECT_EQ(msg0["content"].get_string(), "What is the weather like in Paris today?");

    // Message 1: assistant message with tool_calls array
    // Note: null content in JSON gets replaced with empty string by parseMessages
    auto msg1 = history[1];
    ASSERT_TRUE(msg1.contains("role"));
    EXPECT_EQ(msg1["role"].get_string(), "assistant");
    ASSERT_TRUE(msg1.contains("content"));
    EXPECT_EQ(msg1["content"].get_string(), "");
    ASSERT_TRUE(msg1.contains("tool_calls"));
    EXPECT_TRUE(msg1["tool_calls"].is_array());
    ASSERT_EQ(msg1["tool_calls"].size(), 1);
    EXPECT_EQ(msg1["tool_calls"][0]["id"].get_string(), "call_123");
    EXPECT_EQ(msg1["tool_calls"][0]["type"].get_string(), "function");
    EXPECT_EQ(msg1["tool_calls"][0]["function"]["name"].get_string(), "get_weather");
    EXPECT_EQ(msg1["tool_calls"][0]["function"]["arguments"].get_string(), "{\"location\": \"Paris\"}");

    // Message 2: tool message with tool_call_id, name, and content
    auto msg2 = history[2];
    ASSERT_TRUE(msg2.contains("role"));
    EXPECT_EQ(msg2["role"].get_string(), "tool");
    ASSERT_TRUE(msg2.contains("tool_call_id"));
    EXPECT_EQ(msg2["tool_call_id"].get_string(), "call_123");
    ASSERT_TRUE(msg2.contains("name"));
    EXPECT_EQ(msg2["name"].get_string(), "get_weather");
    ASSERT_TRUE(msg2.contains("content"));
    EXPECT_EQ(msg2["content"].get_string(), "15 degrees Celsius");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesMultipleToolCallsStoredInChatHistory) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "user", "content": "Compare weather in Paris and London"},
      {"role": "assistant", "content": null, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Paris\"}"}},
        {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"London\"}"}}
      ]},
      {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "15C"},
      {"role": "tool", "tool_call_id": "call_2", "name": "get_weather", "content": "12C"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    ov::genai::ChatHistory& history = apiHandler->getChatHistory();
    ASSERT_EQ(history.size(), 4);

    // Assistant message should have 2 tool calls
    auto msg1 = history[1];
    ASSERT_TRUE(msg1.contains("tool_calls"));
    ASSERT_EQ(msg1["tool_calls"].size(), 2);
    EXPECT_EQ(msg1["tool_calls"][0]["id"].get_string(), "call_1");
    EXPECT_EQ(msg1["tool_calls"][1]["id"].get_string(), "call_2");

    // Both tool response messages should have tool_call_id
    EXPECT_EQ(history[2]["tool_call_id"].get_string(), "call_1");
    EXPECT_EQ(history[3]["tool_call_id"].get_string(), "call_2");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesAssistantWithNullContentAndNoToolCalls) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "user", "content": "hello"},
      {"role": "assistant", "content": null}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    ov::genai::ChatHistory& history = apiHandler->getChatHistory();
    ASSERT_EQ(history.size(), 2);

    // Null content gets replaced with empty string by parseMessages fallback logic
    auto msg1 = history[1];
    ASSERT_TRUE(msg1.contains("content"));
    EXPECT_EQ(msg1["content"].get_string(), "");
    EXPECT_FALSE(msg1.contains("tool_calls"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesToolCallsWithMissingArgumentsGetsDefault) {
    // Verify that ensureArgumentsInToolCalls still works after tool_calls are stored in chat history
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "user", "content": "hello"},
      {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "no_args_tool"}}]}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    ov::genai::ChatHistory& history = apiHandler->getChatHistory();
    ASSERT_EQ(history.size(), 2);

    // tool_calls should be present in chat history
    auto msg1 = history[1];
    ASSERT_TRUE(msg1.contains("tool_calls"));
    EXPECT_EQ(msg1["tool_calls"].size(), 1);
    EXPECT_EQ(msg1["tool_calls"][0]["function"]["name"].get_string(), "no_args_tool");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParseMessagesRegularMessageHasNoToolFields) {
    std::string json = R"({
    "model": "llama",
    "messages": [
      {"role": "system", "content": "You are helpful."},
      {"role": "user", "content": "hello"}
    ]
  })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(doc, ovms::Endpoint::CHAT_COMPLETIONS, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_EQ(apiHandler->parseMessages(), absl::OkStatus());

    ov::genai::ChatHistory& history = apiHandler->getChatHistory();
    ASSERT_EQ(history.size(), 2);

    // Regular messages should not have tool-related fields
    EXPECT_FALSE(history[0].contains("tool_calls"));
    EXPECT_FALSE(history[0].contains("tool_call_id"));
    EXPECT_FALSE(history[0].contains("name"));
    EXPECT_FALSE(history[1].contains("tool_calls"));
    EXPECT_FALSE(history[1].contains("tool_call_id"));
    EXPECT_FALSE(history[1].contains("name"));
}

namespace {
std::shared_ptr<ovms::OpenAIResponsesHandler> parseResponses(rapidjson::Document& doc, ov::genai::Tokenizer& tokenizer, const std::string& json) {
    doc.Parse(json.c_str());
    if (doc.HasParseError()) {
        ADD_FAILURE() << "Failed to parse JSON: " << json;
        return nullptr;
    }
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), tokenizer);
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    if (!status.ok()) {
        ADD_FAILURE() << "parseRequest failed: " << status << " for JSON: " << json;
        return nullptr;
    }
    return apiHandler;
}

// Variant for negative tests: returns the parseRequest status without asserting
// it is OK, so the caller can verify the failure mode.
absl::Status tryParseResponses(rapidjson::Document& doc, ov::genai::Tokenizer& tokenizer, const std::string& json) {
    doc.Parse(json.c_str());
    if (doc.HasParseError())
        return absl::InvalidArgumentError("Failed to parse JSON: " + json);
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), tokenizer);
    return apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
}

// Assert that parsing the given Responses API request produces a chat history
// equivalent to the expected chat/completions request.
//
// The expected JSON is a chat/completions REQUEST body — an object with a
// "messages" array and optionally a "tools" array. This makes each test read as
// "given this Responses input, OVMS should produce this chat/completions
// request" — which is exactly the contract of the Responses-to-chat/completions
// translator.
//
// Comparison is structural via rapidjson Value::operator== (member order inside
// objects is irrelevant).
//
// The chat-history path (used by the C++ ChatTemplateProcessor) is checked.
void expectResponsesEquivalentToChatCompletions(rapidjson::Document& doc, ov::genai::Tokenizer& tokenizer,
    const std::string& responsesRequest, const std::string& expectedChatCompletions) {
    auto handler = parseResponses(doc, tokenizer, responsesRequest);
    ASSERT_NE(handler, nullptr);

    rapidjson::Document expectedDoc;
    expectedDoc.Parse(expectedChatCompletions.c_str());
    ASSERT_FALSE(expectedDoc.HasParseError())
        << "could not parse expected chat/completions: " << expectedChatCompletions;
    ASSERT_TRUE(expectedDoc.HasMember("messages"))
        << "expected chat/completions JSON must contain a 'messages' array";

    // --- ChatHistory path (C++ / non-Python build) ---
    const std::string actualHistoryJson = handler->getChatHistory().get_messages().to_json_string();
    rapidjson::Document actualHistoryDoc;
    actualHistoryDoc.Parse(actualHistoryJson.c_str());
    ASSERT_FALSE(actualHistoryDoc.HasParseError()) << actualHistoryJson;
    EXPECT_TRUE(actualHistoryDoc == expectedDoc["messages"])
        << "ChatHistory messages mismatch.\n  actual:   " << actualHistoryJson
        << "\n  expected: " << expectedChatCompletions;
    // Tools on the C++ path are exposed via parseToolsToJsonContainer() — that
    // is exactly what the non-Python servable forwards to GenAI. Compare its
    // serialised JSON against the expected chat/completions tools.
    if (expectedDoc.HasMember("tools")) {
        auto toolsStatus = handler->parseToolsToJsonContainer();
        ASSERT_TRUE(toolsStatus.ok()) << "parseToolsToJsonContainer failed: " << toolsStatus.status().message();
        ASSERT_TRUE(toolsStatus.value().has_value()) << "parseToolsToJsonContainer returned nullopt";
        const std::string actualToolsJson = toolsStatus.value()->to_json_string();
        rapidjson::Document actualToolsDoc;
        actualToolsDoc.Parse(actualToolsJson.c_str());
        ASSERT_FALSE(actualToolsDoc.HasParseError()) << actualToolsJson;
        EXPECT_TRUE(actualToolsDoc == expectedDoc["tools"])
            << "parseToolsToJsonContainer mismatch.\n  actual:   " << actualToolsJson
            << "\n  expected: " << expectedChatCompletions;
    }
}
}  // namespace

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFlatToolsNormaliseToChatCompletions) {
    // Responses-flat tools shape ({type, name, parameters}) must be rewritten
    // to chat/completions nested shape ({type, function:{...}}) before the
    // request is forwarded to the chat template. Input is given as an array so
    // ChatHistorySink populates the messages array.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [{"role":"user","content":[{"type":"input_text","text":"hello"}]}],
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
            }]
        })",
        R"({
            "messages": [{"role":"user","content":[{"type":"text","text":"hello"}]}],
            "tools": [{
                "type":"function",
                "function":{
                    "name":"get_weather",
                    "description":"Get current weather",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
                }
            }]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesAlreadyNestedToolsAreLeftIntact) {
    // Tools already in chat/completions nested shape must pass through without
    // double-wrapping. This is asserted directly on the (in-place mutated)
    // request document because the equivalence helper would not detect a
    // spurious unwrap+rewrap that nets to the same shape.
    std::string json = R"({
        "model": "llama",
        "input": "hello",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
            }
        }]
    })";
    auto apiHandler = parseResponses(doc, *tokenizer, json);
    ASSERT_NE(apiHandler, nullptr);
    EXPECT_TRUE(apiHandler->areToolsAvailable());
    ASSERT_TRUE(doc["tools"][0].HasMember("function"));
    EXPECT_STREQ(doc["tools"][0]["function"]["name"].GetString(), "get_weather");
    EXPECT_FALSE(doc["tools"][0]["function"].HasMember("function"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesReasoningBufferedOntoNextAssistantMessage) {
    // A bare reasoning item, then an assistant message: the reasoning text
    // rides on the next assistant message as reasoning_content and does NOT
    // produce its own message.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"think first"}]},
                {"role": "assistant", "content": [{"type":"output_text","text":"hello"}]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"hi"}]},
                {"role":"assistant","content":[{"type":"text","text":"hello"}],"reasoning_content":"think first"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesStandaloneReasoningWithoutAssistantIsEmitted) {
    // Reasoning followed by a non-assistant/non-function_call item is flushed
    // as a standalone assistant turn carrying ONLY reasoning_content (no
    // `content`, no `tool_calls`). This preserves the chain-of-thought across
    // turns even when the prior turn produced no visible output.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"orphan"}]},
                {"role": "user", "content": [{"type":"input_text","text":"again"}]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"hi"}]},
                {"role":"assistant","content":"","reasoning_content":"orphan"},
                {"role":"user","content":[{"type":"text","text":"again"}]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesTrailingStandaloneReasoningIsEmitted) {
    // Input ending with a reasoning item — the buffered reasoning is flushed
    // as a trailing standalone assistant turn rather than silently lost.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"trailing"}]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"hi"}]},
                {"role":"assistant","content":"","reasoning_content":"trailing"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallMergedIntoAssistantToolCalls) {
    // function_call followed by function_call_output should produce:
    //   user -> assistant(content="", tool_calls=[...]) -> tool(tool_call_id=...)
    // The synthesised assistant message MUST own a tool_calls field; otherwise
    // gpt-oss raises "Message has tool role, but there was no previous
    // assistant message with a tool call!".
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1",
                 "output": "{\"temp_c\":17}"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\":17}"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputAsTextArrayPassesThrough) {
    // function_call_output.output given as an array of input_text/output_text
    // parts is preserved as a text-typed chat/completions content array. The
    // downstream TextContentNormalizationProcessor is responsible for
    // flattening it into a single string; this translator no longer does that
    // eagerly.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [
                    {"type": "input_text", "text": "part1"},
                    {"type": "output_text", "text": "part2"}
                ]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":[
                    {"type":"text","text":"part1"},
                    {"type":"text","text":"part2"}
                ]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputArrayPreservesToolMessageContent) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "id": "call_1", "call_id": "call_1",
             "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": [
                {"type": "input_text", "text": "part1"},
                {"type": "output_text", "text": "part2"}
            ]}
        ]
    })";

    auto apiHandler = parseResponses(doc, *tokenizer, json);
    ASSERT_NE(apiHandler, nullptr);

    const auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 3u);
    EXPECT_EQ(chatHistory[2]["role"].as_string().value_or(""), "tool");
    EXPECT_EQ(chatHistory[2]["tool_call_id"].as_string().value_or(""), "call_1");

    auto content = chatHistory[2]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 2u);
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "part1");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["text"].as_string().value_or(""), "part2");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputMissingOutputRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1"}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status, absl::InvalidArgumentError("function_call_output item is missing required output field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputInvalidOutputTypeRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": 123}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status, absl::InvalidArgumentError("function_call_output.output must be a string or array"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputEmptyArrayAccepted) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": []}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":[]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputInvalidOutputArrayShapeRejected) {
    {
        std::string json = R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": ["part1"]}
            ]
        })";
        auto status = tryParseResponses(doc, *tokenizer, json);
        EXPECT_EQ(status, absl::InvalidArgumentError("function_call_output.output items must be objects"));
    }
    {
        std::string json = R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [{"text":"part1"}]}
            ]
        })";
        auto status = tryParseResponses(doc, *tokenizer, json);
        EXPECT_EQ(status, absl::InvalidArgumentError("function_call_output.output item type is missing or invalid"));
    }
    {
        std::string json = R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [{"type":"input_image","text":"part1"}]}
            ]
        })";
        auto status = tryParseResponses(doc, *tokenizer, json);
        EXPECT_EQ(status, absl::InvalidArgumentError("unsupported function_call_output.output item type: input_image"));
    }
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesReasoningPlusFunctionCallRidesOnAssistant) {
    // reasoning + function_call should both attach to the synthesised assistant
    // turn that owns the tool_calls.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"need to call get_weather"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","reasoning_content":"need to call get_weather","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"ok"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesMultipleFunctionCallsMergedInOneAssistant) {
    // Two function_calls back-to-back must produce a single assistant message
    // with two entries in tool_calls, not two assistant turns.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call", "id": "call_2", "call_id": "call_2",
                 "name": "get_weather", "arguments": "{\"city\":\"London\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "15C"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},
                    {"id":"call_2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"London\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"15C"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesTrailingFunctionCallFlushedAsAssistant) {
    // Input ending with a function_call (no matching output) — the trailing
    // function_call must still be flushed as an assistant turn rather than
    // silently lost.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesAssistantMessageAbsorbsBufferedFunctionCall) {
    // If an assistant role item follows a function_call, its text content
    // should ride on the same merged message (assistant-with-tool_calls), not
    // produce a second assistant turn.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"role": "assistant", "content": "calling tool"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"calling tool","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesReasoningContentArrayShapeAccepted) {
    // The newer reasoning shape: content[].text instead of summary[].text.
    // OVMS accepts both and produces the same chat/completions output.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
                {"type": "reasoning", "content": [{"type":"reasoning_text","text":"new shape"}]},
                {"role": "assistant", "content": "ok"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"hi"}]},
                {"role":"assistant","content":"ok","reasoning_content":"new shape"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOutputWithoutCallIdAccepted) {
    // function_call_output without call_id: the resulting tool message has no
    // tool_call_id field rather than failing parsing or carrying an empty id.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "output": "ok"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{}"}}
                ]},
                {"role":"tool","content":"ok"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallPrefersCallIdOverId) {
    // When id and call_id differ, the assistant.tool_calls[].id must use
    // call_id so it matches the subsequent tool message's tool_call_id (which
    // is built from function_call_output.call_id). Otherwise chat templates
    // see a tool result with no matching call (e.g. gpt-oss raises "Message
    // has tool role, but there was no previous assistant message with a tool
    // call!").
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "id": "fc_abc", "call_id": "call_xyz",
                 "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_xyz", "output": "ok"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_xyz","type":"function","function":{"name":"get_weather","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"call_xyz","content":"ok"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallOnlyCallIdSupplied) {
    // call_id alone (no "id") is accepted; it is used as the tool_calls[].id.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
                {"type": "function_call", "call_id": "call_xyz",
                 "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_xyz", "output": "ok"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather?"}]},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"call_xyz","type":"function","function":{"name":"get_weather","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"call_xyz","content":"ok"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallMissingIdRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "name": "get_weather", "arguments": "{}"}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status, absl::InvalidArgumentError("function_call item is missing required call_id (or id) field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallMissingNameRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "call_id": "call_1", "arguments": "{}"}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status, absl::InvalidArgumentError("function_call item is missing required name field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallMissingArgumentsRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"weather?"}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather"}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status, absl::InvalidArgumentError("function_call item is missing required arguments field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesImageChatHistoryIndexMatchesAfterFunctionCallMerge) {
    // Regression test: when a function_call item is buffered and merged into the next
    // assistant message, the image-bearing user item must land at chatHistory[2] (not
    // the input-array index 3, which would be out-of-bounds). After Phase 6, verify
    // the image URL is preserved in the correct chatHistory slot.
    const std::string base64Image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
            {"type": "function_call", "call_id": "call_1", "name": "x", "arguments": "{}"},
            {"role": "assistant", "content": [{"type":"output_text","text":"calling tool"}]},
            {"role": "user", "content": [
                {"type":"input_text","text":"and now?"},
                {"type":"input_image","image_url":")" +
                       base64Image + R"("}
            ]}
        ]
    })";
    auto apiHandler = parseResponses(doc, *tokenizer, json);
    ASSERT_NE(apiHandler, nullptr);

    // Input has 4 items but item [1] (function_call) is buffered and merged
    // into item [2] (assistant) — chatHistory ends up with 3 entries:
    //   [0] user "hi"
    //   [1] assistant "calling tool" with tool_calls
    //   [2] user "and now?" (image-bearing)
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 3u);

    // After Phase 6: imageHistory is empty; image URL is preserved in chatHistory[2]["content"].
    // Verify the image landed at the correct chatHistory slot (not out-of-bounds).
    auto content = chatHistory[2]["content"];
    EXPECT_TRUE(content.is_array());
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "image_url");
}

// --- Tools normalisation edge cases ---

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFlatToolWithoutParametersIsNormalised) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [{"role":"user","content":[{"type":"input_text","text":"hello"}]}],
            "tools": [{"type": "function", "name": "ping", "description": "no args"}]
        })",
        R"({
            "messages": [{"role":"user","content":[{"type":"text","text":"hello"}]}],
            "tools": [{"type":"function","function":{"name":"ping","description":"no args","parameters":{"type":"object","properties":{},"additionalProperties":false}}}]
        })");
}

// --- Error paths ---

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesInputItemMissingRoleIsRejected) {
    // An input item with no recognised `type` and no `role` cannot be
    // classified — the chat-history sink must surface this as an
    // InvalidArgumentError rather than silently dropping the turn.
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text","text":"hi"}]},
            {"content": [{"type":"output_text","text":"orphaned"}]}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("role"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesInputContentNotStringOrArrayIsRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": 42}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("content"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesInputContentItemMissingTypeIsRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"text":"no type field"}]}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("type"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesInputTextMissingTextFieldIsRejected) {
    std::string json = R"({
        "model": "llama",
        "input": [
            {"role": "user", "content": [{"type":"input_text"}]}
        ]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("text"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesInputArrayItemNotObjectIsRejected) {
    std::string json = R"({
        "model": "llama",
        "input": ["not an object"]
    })";
    auto status = tryParseResponses(doc, *tokenizer, json);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("must be objects"));
}

// --- Multi-turn composite ---

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesMultiTurnReasoningFunctionCallAndFollowupAssistant) {
    // End-to-end: user -> reasoning + function_call (merged on synthesised
    // assistant) -> function_call_output -> reasoning + assistant final answer.
    // Validates that buffering state is correctly reset between turns.
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": [{"type":"input_text","text":"weather in Paris?"}]},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"need to call get_weather"}]},
                {"type": "function_call", "id": "call_1", "call_id": "call_1",
                 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny, 22C"},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"format the answer"}]},
                {"role": "assistant", "content": [{"type":"output_text","text":"It is sunny and 22C in Paris."}]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":[{"type":"text","text":"weather in Paris?"}]},
                {"role":"assistant","content":"","reasoning_content":"need to call get_weather","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"sunny, 22C"},
                {"role":"assistant","content":[{"type":"text","text":"It is sunny and 22C in Paris."}],"reasoning_content":"format the answer"}
            ]
        })");
}

// Real BFCL replay shape: between every function_call and its function_call_output
// the OpenAI SDK echoes back the empty assistant message that ovms returned in
// `output[]`. With multiple turns this looks like:
//   user -> fc1 -> {id:msg-0,role:assistant,type:message,content:[{type:output_text,text:""}]}
//        -> fco1 -> fc2 -> msg-0 -> fco2 -> ...
// The 4th request OVMS sees while running BFCL multi_turn_base_0 reports 128
// MORE input_tokens on /responses than the equivalent /chat/completions call,
// even though the message lists are structurally equivalent. This test
// reproduces the exact shape so chatHistory can be compared head-to-head.
TEST_F(HttpOpenAIHandlerParsingTest, ResponsesBfclReplayShapeWithEchoedAssistantMessages) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": "do work"},
                {"type": "function_call", "id": "fc1", "call_id": "fc1",
                 "name": "mkdir", "arguments": "{\"dir_name\":\"temp\"}",
                 "namespace": null, "status": "completed"},
                {"id": "msg-0", "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": "", "annotations": [], "logprobs": null}],
                 "phase": null},
                {"type": "function_call_output", "call_id": "fc1", "output": "None"},
                {"type": "function_call", "id": "fc2", "call_id": "fc2",
                 "name": "mv", "arguments": "{\"source\":\"a\",\"destination\":\"temp\"}",
                 "namespace": null, "status": "completed"},
                {"id": "msg-0", "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": "", "annotations": [], "logprobs": null}],
                 "phase": null},
                {"type": "function_call_output", "call_id": "fc2", "output": "{\"error\":\"no\"}"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":"do work"},
                {"role":"assistant","content":[{"type":"text","text":""}],"tool_calls":[
                    {"id":"fc1","type":"function","function":{"name":"mkdir","arguments":"{\"dir_name\":\"temp\"}"}}
                ]},
                {"role":"tool","tool_call_id":"fc1","content":"None"},
                {"role":"assistant","content":[{"type":"text","text":""}],"tool_calls":[
                    {"id":"fc2","type":"function","function":{"name":"mv","arguments":"{\"source\":\"a\",\"destination\":\"temp\"}"}}
                ]},
                {"role":"tool","tool_call_id":"fc2","content":"{\"error\":\"no\"}"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesAssistantPreambleBeforeFunctionCallSharesTurn) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": "weather?"},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"need weather"}]},
                {"role": "assistant", "content": [{"type":"output_text","text":"Checking the weather."}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
                {"role": "assistant", "content": [{"type":"output_text","text":"It is sunny."}]}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":"weather?"},
                {"role":"assistant","content":[{"type":"text","text":"Checking the weather."}],"reasoning_content":"need weather","tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"sunny"},
                {"role":"assistant","content":[{"type":"text","text":"It is sunny."}]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesAssistantPreambleWithMultipleFunctionCallsAndTrailingCall) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": "do work"},
                {"role": "assistant", "content": "Starting."},
                {"type": "function_call", "call_id": "fc1", "name": "a", "arguments": "{}"},
                {"type": "function_call", "call_id": "fc2", "name": "b", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "fc1", "output": "1"},
                {"type": "function_call_output", "call_id": "fc2", "output": "2"},
                {"role": "assistant", "content": "Next."},
                {"type": "function_call", "call_id": "fc3", "name": "c", "arguments": "{}"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":"do work"},
                {"role":"assistant","content":"Starting.","tool_calls":[
                    {"id":"fc1","type":"function","function":{"name":"a","arguments":"{}"}},
                    {"id":"fc2","type":"function","function":{"name":"b","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"fc1","content":"1"},
                {"role":"tool","tool_call_id":"fc2","content":"2"},
                {"role":"assistant","content":"Next.","tool_calls":[
                    {"id":"fc3","type":"function","function":{"name":"c","arguments":"{}"}}
                ]}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerParsingTest, ResponsesFunctionCallAfterUserOrReasoningIsNotAttachedToEarlierAssistant) {
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({
            "model": "llama",
            "input": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"type": "reasoning", "summary": [{"type":"summary_text","text":"call a tool"}]},
                {"type": "function_call", "call_id": "fc1", "name": "a", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "fc1", "output": "1"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "more"},
                {"type": "function_call", "call_id": "fc2", "name": "b", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "fc2", "output": "2"}
            ]
        })",
        R"({
            "messages": [
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"hello"},
                {"role":"assistant","content":"","reasoning_content":"call a tool","tool_calls":[
                    {"id":"fc1","type":"function","function":{"name":"a","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"fc1","content":"1"},
                {"role":"assistant","content":"done"},
                {"role":"user","content":"more"},
                {"role":"assistant","content":"","tool_calls":[
                    {"id":"fc2","type":"function","function":{"name":"b","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"fc2","content":"2"}
            ]
        })");
}

struct ResponsesStreamItemEvent {
    std::string eventType;
    uint64_t outputIndex;
    std::string itemType;
};

static std::vector<ResponsesStreamItemEvent> collectOutputItemEvents(const std::string& serialized, std::vector<std::string>* completedOutputTypes = nullptr,
    std::string* completedOutputJson = nullptr) {
    std::vector<ResponsesStreamItemEvent> events;
    size_t start = 0;
    while (start < serialized.size()) {
        size_t end = serialized.find("\n\ndata: ", start);
        std::string event = serialized.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (event.rfind("data: ", 0) == 0)
            event = event.substr(6);
        rapidjson::Document parsed;
        parsed.Parse(event.c_str());
        EXPECT_FALSE(parsed.HasParseError()) << event;
        if (!parsed.HasParseError() && parsed.HasMember("type")) {
            const std::string type = parsed["type"].GetString();
            if (type == "response.output_item.added" || type == "response.output_item.done") {
                events.push_back({type, parsed["output_index"].GetUint64(), parsed["item"]["type"].GetString()});
            } else if (type == "response.completed" && completedOutputTypes != nullptr) {
                for (const auto& item : parsed["response"]["output"].GetArray())
                    completedOutputTypes->push_back(item["type"].GetString());
                if (completedOutputJson != nullptr) {
                    rapidjson::StringBuffer buffer;
                    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
                    parsed["response"]["output"].Accept(writer);
                    *completedOutputJson = buffer.GetString();
                }
            }
        }
        if (end == std::string::npos)
            break;
        start = end + 8;
    }
    return events;
}

class HttpOpenAIHandlerResponsesStreamingIndexTest : public HttpOpenAIHandlerParsingTest {
protected:
    std::shared_ptr<ovms::OpenAIResponsesHandler> createStreamingHandler() {
        std::string json = R"({"model":"llama","input":"go","stream":true})";
        doc.Parse(json.c_str());
        EXPECT_FALSE(doc.HasParseError());
        auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
        EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
        return apiHandler;
    }

    std::vector<ResponsesStreamItemEvent> stream(std::vector<ovms::Delta> deltas, std::vector<std::string>* completedOutputTypes,
        std::string* completedOutputJson = nullptr) {
        auto apiHandler = createStreamingHandler();
        std::string all;
        for (size_t i = 0; i < deltas.size(); ++i) {
            const auto finish = (i + 1 == deltas.size()) ? ov::genai::GenerationFinishReason::STOP : ov::genai::GenerationFinishReason::NONE;
            const std::string chunk = apiHandler->serializeStreamingChunk(std::move(deltas[i]), finish);
            if (!chunk.empty())
                all += (all.empty() ? "" : "\n\ndata: ") + chunk;
        }
        return collectOutputItemEvents(all, completedOutputTypes, completedOutputJson);
    }

    static void expectEachItemHasOneStableIndex(const std::vector<ResponsesStreamItemEvent>& events) {
        std::map<uint64_t, std::string> addedByIndex;
        for (const auto& event : events) {
            if (event.eventType == "response.output_item.added") {
                EXPECT_TRUE(addedByIndex.emplace(event.outputIndex, event.itemType).second)
                    << "output_index " << event.outputIndex << " reused by " << event.itemType;
            } else {
                ASSERT_TRUE(addedByIndex.count(event.outputIndex)) << "done for unopened index " << event.outputIndex;
                EXPECT_EQ(addedByIndex[event.outputIndex], event.itemType) << "index " << event.outputIndex;
            }
        }
    }

    static void expectCompletedOutputFollowsIndices(const std::vector<ResponsesStreamItemEvent>& events,
        const std::vector<std::string>& completedOutput) {
        std::map<uint64_t, std::string> addedByIndex;
        for (const auto& event : events)
            if (event.eventType == "response.output_item.added")
                addedByIndex.emplace(event.outputIndex, event.itemType);
        std::vector<std::string> streamedOrder;
        for (uint64_t i = 0; i < addedByIndex.size(); ++i) {
            ASSERT_TRUE(addedByIndex.count(i)) << "output_index " << i << " was never opened";
            streamedOrder.push_back(addedByIndex[i]);
        }
        EXPECT_EQ(completedOutput, streamedOrder);
    }
};

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, InterleavedToolCallTextToolCallKeepsCompletedOrder) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeToolCallFirstDelta("call_1", "a", 0));
    deltas.push_back(makeToolCallArgsDelta("{}", 0));
    deltas.push_back(makeContentDelta("between"));
    deltas.push_back(makeToolCallFirstDelta("call_2", "b", 1));
    deltas.push_back(makeToolCallArgsDelta("{}", 1));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    std::string completedOutputJson;
    auto events = stream(std::move(deltas), &completedOutput, &completedOutputJson);
    expectEachItemHasOneStableIndex(events);
    expectCompletedOutputFollowsIndices(events, completedOutput);
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"function_call", "message", "function_call"}));

    ASSERT_GT(completedOutputJson.size(), 2u);
    const std::string replayedItems = completedOutputJson.substr(1, completedOutputJson.size() - 2);
    expectResponsesEquivalentToChatCompletions(doc, *tokenizer,
        R"({"model":"llama","input":[{"role":"user","content":"go"},)" + replayedItems +
            R"(,{"type":"function_call_output","call_id":"call_1","output":"1"},
               {"type":"function_call_output","call_id":"call_2","output":"2"}]})",
        R"({
            "messages": [
                {"role":"user","content":"go"},
                {"role":"assistant","content":[{"type":"text","text":"between"}],"tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"a","arguments":"{}"}},
                    {"id":"call_2","type":"function","function":{"name":"b","arguments":"{}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"1"},
                {"role":"tool","tool_call_id":"call_2","content":"2"}
            ]
        })");
}

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, PreambleBeforeTwoToolCallsUsesDistinctIndices) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("plan"));
    deltas.push_back(makeContentDelta("Calling two tools."));
    deltas.push_back(makeToolCallFirstDelta("call_1", "a", 0));
    deltas.push_back(makeToolCallArgsDelta("{}", 0));
    deltas.push_back(makeToolCallFirstDelta("call_2", "b", 1));
    deltas.push_back(makeToolCallArgsDelta("{}", 1));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    auto events = stream(std::move(deltas), &completedOutput);
    expectEachItemHasOneStableIndex(events);
    expectCompletedOutputFollowsIndices(events, completedOutput);
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"reasoning", "message", "function_call", "function_call"}));
}

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, PreambleBeforeToolCallUsesDistinctIndices) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("plan"));
    deltas.push_back(makeContentDelta("Running the benchmark."));
    deltas.push_back(makeToolCallFirstDelta("call_1", "run_benchmark"));
    deltas.push_back(makeToolCallArgsDelta("{}"));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    auto events = stream(std::move(deltas), &completedOutput);
    expectEachItemHasOneStableIndex(events);
    std::map<std::string, uint64_t> addedIndex;
    for (const auto& event : events)
        if (event.eventType == "response.output_item.added")
            addedIndex[event.itemType] = event.outputIndex;
    EXPECT_EQ(addedIndex["reasoning"], 0u);
    EXPECT_EQ(addedIndex["message"], 1u);
    EXPECT_EQ(addedIndex["function_call"], 2u);
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"reasoning", "message", "function_call"}));
}

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, ToolCallsWithoutTextKeepExistingIndices) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("plan"));
    deltas.push_back(makeToolCallFirstDelta("call_1", "a", 0));
    deltas.push_back(makeToolCallArgsDelta("{}", 0));
    deltas.push_back(makeToolCallFirstDelta("call_2", "b", 1));
    deltas.push_back(makeToolCallArgsDelta("{}", 1));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    auto events = stream(std::move(deltas), &completedOutput);
    expectEachItemHasOneStableIndex(events);
    std::vector<std::pair<uint64_t, std::string>> added;
    for (const auto& event : events)
        if (event.eventType == "response.output_item.added")
            added.emplace_back(event.outputIndex, event.itemType);
    EXPECT_EQ(added, (std::vector<std::pair<uint64_t, std::string>>{{0, "reasoning"}, {1, "function_call"}, {2, "function_call"}}));
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"reasoning", "function_call", "function_call"}));
}

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, TextAfterToolCallUsesNextIndex) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeToolCallFirstDelta("call_1", "a"));
    deltas.push_back(makeToolCallArgsDelta("{}"));
    deltas.push_back(makeContentDelta("after"));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    auto events = stream(std::move(deltas), &completedOutput);
    expectEachItemHasOneStableIndex(events);
    std::vector<std::pair<uint64_t, std::string>> added;
    for (const auto& event : events)
        if (event.eventType == "response.output_item.added")
            added.emplace_back(event.outputIndex, event.itemType);
    EXPECT_EQ(added, (std::vector<std::pair<uint64_t, std::string>>{{0, "function_call"}, {1, "message"}}));
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"function_call", "message"}));
}

TEST_F(HttpOpenAIHandlerResponsesStreamingIndexTest, TextOnlyKeepsExistingIndices) {
    std::vector<ovms::Delta> deltas;
    deltas.push_back(makeReasoningDelta("plan"));
    deltas.push_back(makeContentDelta("answer"));
    deltas.push_back(makeFinishChunk());
    std::vector<std::string> completedOutput;
    auto events = stream(std::move(deltas), &completedOutput);
    expectEachItemHasOneStableIndex(events);
    std::vector<std::pair<uint64_t, std::string>> added;
    for (const auto& event : events)
        if (event.eventType == "response.output_item.added")
            added.emplace_back(event.outputIndex, event.itemType);
    EXPECT_EQ(added, (std::vector<std::pair<uint64_t, std::string>>{{0, "reasoning"}, {1, "message"}}));
    EXPECT_EQ(completedOutput, (std::vector<std::string>{"reasoning", "message"}));
}

// ---------------------------------------------------------------------------
// Responses-only input_image shape coverage. The OpenAI Responses API accepts
// `image_url` either as a flat string or as an object `{"url": "..."}`. Both
// shapes must produce identical behavior.
// ---------------------------------------------------------------------------

enum class ResponsesImageUrlShape {
    FlatString,
    ObjectWithUrl,
};

class HttpOpenAIHandlerResponsesImageUrlShapeTest : public HttpOpenAIHandlerParsingTest,
                                                    public ::testing::WithParamInterface<ResponsesImageUrlShape> {
protected:
    // Formats one input_image content item with the parametrized image_url shape.
    std::string formatInputImageItem(const std::string& url) const {
        if (GetParam() == ResponsesImageUrlShape::FlatString) {
            return std::string("{\"type\":\"input_image\",\"image_url\":\"") + url + "\"}";
        }
        return std::string("{\"type\":\"input_image\",\"image_url\":{\"url\":\"") + url + "\"}}";
    }

    std::string createResponsesRequest(const std::vector<std::string>& userTurnsContent) const {
        std::string input = "[";
        for (size_t i = 0; i < userTurnsContent.size(); ++i) {
            if (i > 0)
                input += ",";
            input += std::string("{\"role\":\"user\",\"content\":") + userTurnsContent[i] + "}";
        }
        input += "]";
        return std::string("{\"model\":\"llama\",\"input\":") + input + "}";
    }

    std::shared_ptr<ovms::OpenAIResponsesHandler> parseResponses(const std::string& json) {
        doc.Parse(json.c_str());
        if (doc.HasParseError()) {
            ADD_FAILURE() << "Failed to parse JSON: " << json;
            return nullptr;
        }
        std::optional<uint32_t> maxTokensLimit;
        uint32_t bestOfLimit = 0;
        std::optional<uint32_t> maxModelLength;
        auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
            doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
        auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
        if (!status.ok()) {
            ADD_FAILURE() << "parseRequest failed: " << status << " for JSON: " << json;
            return nullptr;
        }
        return apiHandler;
    }
};

TEST_P(HttpOpenAIHandlerResponsesImageUrlShapeTest, ValidBase64ImageSucceeds) {
    // Image decoding is deferred to ImageDecodingProcessor; imageHistory is no longer populated.
    const std::string base64Image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";
    std::string content = "[" + formatInputImageItem(base64Image) + "]";
    std::string json = createResponsesRequest({content});
    auto apiHandler = parseResponses(json);
    ASSERT_NE(apiHandler, nullptr);
    // The image_url is preserved in chatHistory for ImageDecodingProcessor.
    const auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1u);
    auto msgContent = chatHistory[0]["content"];
    EXPECT_TRUE(msgContent.is_array());
    EXPECT_EQ(msgContent[0]["type"].as_string().value_or(""), "image_url");
}

TEST_P(HttpOpenAIHandlerResponsesImageUrlShapeTest, MultipleImagesAcrossTurnsHaveCorrectChatHistoryContent) {
    // Image decoding is deferred; imageHistory is no longer populated.
    // Verify instead that both image-bearing turns have array content with image_url entries.
    const std::string base64Image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";
    // Turn 0 (user): image + text
    // Turn 1 (assistant) - skipped by the helper; we'll inline-build
    // Turn 2 (user): another image
    std::string json = std::string(R"({"model":"llama","input":[)") +
                       R"({"role":"user","content":[)" + formatInputImageItem(base64Image) + R"(,{"type":"input_text","text":"first"}]},)" +
                       R"({"role":"assistant","content":[{"type":"output_text","text":"ok"}]},)" +
                       R"({"role":"user","content":[)" + formatInputImageItem(base64Image) + R"(]})" +
                       R"(]})";
    auto apiHandler = parseResponses(json);
    ASSERT_NE(apiHandler, nullptr);
    const auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 3u);  // user, assistant, user
    auto content0 = chatHistory[0]["content"];
    EXPECT_TRUE(content0.is_array());
    EXPECT_EQ(content0[0]["type"].as_string().value_or(""), "image_url");
    auto content2 = chatHistory[2]["content"];
    EXPECT_TRUE(content2.is_array());
    EXPECT_EQ(content2[0]["type"].as_string().value_or(""), "image_url");
}

INSTANTIATE_TEST_SUITE_P(
    ResponsesImageUrlShapes,
    HttpOpenAIHandlerResponsesImageUrlShapeTest,
    ::testing::Values(ResponsesImageUrlShape::FlatString, ResponsesImageUrlShape::ObjectWithUrl),
    [](const testing::TestParamInfo<ResponsesImageUrlShape>& info) {
        return info.param == ResponsesImageUrlShape::FlatString ? "FlatString" : "ObjectWithUrl";
    });

// ---------------------------------------------------------------------------
// Responses-only structural / negative cases not covered by the parametrized
// chat+responses fixture.
// ---------------------------------------------------------------------------

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputImageObjectMissingUrlFieldFails) {
    std::string json = R"({
        "model": "llama",
        "input": [
          {"role": "user", "content": [{"type": "input_image", "image_url": {}}]}
        ]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError("input_image.image_url.url is missing or invalid"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputImageObjectUrlNotStringFails) {
    std::string json = R"({
        "model": "llama",
        "input": [
          {"role": "user", "content": [{"type": "input_image", "image_url": {"url": 123}}]}
        ]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError("input_image.image_url.url is missing or invalid"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesInputFileTypeRejected) {
    // The Responses API may carry input_file items (e.g. PDFs) - OVMS does not yet
    // support them and must reject with a clear "unsupported" error.
    std::string json = R"({
        "model": "llama",
        "input": [
          {"role": "user", "content": [
            {"type": "input_text", "text": "summarize"},
            {"type": "input_file", "file_id": "file-abc"}
          ]}
        ]
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    EXPECT_EQ(apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength),
        absl::InvalidArgumentError("unsupported input content item type: input_file"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingResponsesStreamOptionsRejected) {
    // Responses streams always include usage in the response.completed event, so
    // stream_options is intentionally rejected to avoid silently ignoring the field.
    std::string json = R"({
        "model": "llama",
        "stream": true,
        "input": "hi",
        "stream_options": {"include_usage": true}
    })";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    std::optional<uint32_t> maxTokensLimit;
    uint32_t bestOfLimit = 0;
    std::optional<uint32_t> maxModelLength;
    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        doc, ovms::Endpoint::RESPONSES, std::chrono::system_clock::now(), *tokenizer);
    auto status = apiHandler->parseRequest(maxTokensLimit, bestOfLimit, maxModelLength);
    EXPECT_EQ(status,
        absl::InvalidArgumentError("stream_options is not supported in Responses API."));
}

// Stub client that is never disconnected, used by the LM legacy servable tests below.
namespace {
struct NeverDisconnectedClient : public ovms::ClientConnection {
    bool isDisconnected() const override { return false; }
    void registerDisconnectionCallback(std::function<void()>) override {}
};
}  // namespace

static std::shared_ptr<ovms::OVMSTextStreamer> makeNoopTextStreamer(const ov::genai::Tokenizer& tokenizer) {
    return std::make_shared<ovms::OVMSTextStreamer>(
        tokenizer,
        nullptr,
        false,
        [](ovms::Delta, bool) { return ov::genai::StreamingStatus::RUNNING; },
        ov::AnyMap{});
}

static std::shared_ptr<ovms::LegacyServableExecutionContext> makeLegacyResponsesContext(
    const std::shared_ptr<ov::genai::Tokenizer>& tok,
    size_t numInputTokens, size_t numGeneratedTokens,
    ov::genai::GenerationFinishReason finishReason = ov::genai::GenerationFinishReason::STOP) {
    auto ctx = std::make_shared<ovms::LegacyServableExecutionContext>();

    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(R"({"model":"llama","input":"test","stream":true})");
    ctx->endpoint = ovms::Endpoint::RESPONSES;

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        *ctx->payload.parsedJson, ovms::Endpoint::RESPONSES,
        std::chrono::system_clock::now(), *tok);
    std::optional<uint32_t> maxTokensLimit;
    const absl::Status parseStatus = apiHandler->parseRequest(maxTokensLimit, 0, std::nullopt);
    EXPECT_TRUE(parseStatus.ok()) << parseStatus;
    if (!parseStatus.ok()) {
        return nullptr;
    }
    ctx->apiHandler = apiHandler;

    ctx->results.finish_reasons.push_back(finishReason);
    ctx->results.perf_metrics.num_input_tokens = numInputTokens;
    ctx->results.perf_metrics.num_generated_tokens = numGeneratedTokens;
    ctx->success = true;
    // Signal that generation is done so preparePartialResponse goes straight to
    // the "finish generation" branch without waiting.
    ctx->readySignal.set_value();
    ctx->deltaChannel.signalComplete();

    ctx->textStreamer = makeNoopTextStreamer(*tok);

    return ctx;
}

static std::shared_ptr<ovms::LegacyServableExecutionContext> makeMetricsBackedResponsesContext(
    const std::shared_ptr<ov::genai::Tokenizer>& tok) {
    auto ctx = makeLegacyResponsesContext(tok, /*numInputTokens=*/1, /*numGeneratedTokens=*/0);
    if (!ctx) {
        return nullptr;
    }
    ctx->generationOutputs.resize(1);
    ctx->generationOutputs[0].finish_reason = ov::genai::GenerationFinishReason::STOP;
    ctx->perfMetrics = std::make_unique<ov::genai::PerfMetrics>();
    ctx->perfMetrics->num_input_tokens = 10;
    ctx->perfMetrics->num_generated_tokens = 5;
    ctx->perfMetrics->num_prefix_cache_hit_tokens = 4;
    return ctx;
}

TEST_F(HttpOpenAIHandlerParsingTest, perfMetricsInContextSetResponsesUsageBeforeFinalStreamingEvent) {
    auto ctx = makeMetricsBackedResponsesContext(tokenizer);
    ASSERT_NE(ctx, nullptr);
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::LegacyServable servable;
    ASSERT_EQ(servable.GenAiServable::preparePartialResponse(ctxBase), absl::OkStatus());

    const std::string& response = ctxBase->response;
    ASSERT_NE(response.find("\"type\":\"response.completed\""), std::string::npos) << response;
    EXPECT_NE(response.find("\"input_tokens\":10"), std::string::npos) << response;
    EXPECT_NE(response.find("\"output_tokens\":5"), std::string::npos) << response;
    EXPECT_NE(response.find("\"input_tokens_details\":{\"cached_tokens\":4}"), std::string::npos) << response;
    EXPECT_NE(response.find("\"total_tokens\":15"), std::string::npos) << response;
}

TEST_F(HttpOpenAIHandlerParsingTest, perfMetricsInContextSetResponsesUnaryUsage) {
    auto ctx = makeMetricsBackedResponsesContext(tokenizer);
    ASSERT_NE(ctx, nullptr);
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::LegacyServable servable;
    ASSERT_EQ(servable.GenAiServable::prepareCompleteResponse(ctxBase), absl::OkStatus());

    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError());
    EXPECT_EQ(response["usage"]["input_tokens"].GetUint64(), 10);
    EXPECT_EQ(response["usage"]["output_tokens"].GetUint64(), 5);
    EXPECT_EQ(response["usage"]["input_tokens_details"]["cached_tokens"].GetUint64(), 4);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 15);
}

TEST_F(HttpOpenAIHandlerParsingTest, perfMetricsInContextPreserveDeliveredTokenUsageForBeamSearch) {
    auto ctx = makeMetricsBackedResponsesContext(tokenizer);
    ASSERT_NE(ctx, nullptr);
    ctx->pipelineInput.generationConfig.num_beams = 2;
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::LegacyServable servable;
    ASSERT_EQ(servable.GenAiServable::prepareCompleteResponse(ctxBase), absl::OkStatus());

    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError());
    EXPECT_EQ(response["usage"]["input_tokens"].GetUint64(), 10);
    EXPECT_EQ(response["usage"]["output_tokens"].GetUint64(), 0);
    EXPECT_EQ(response["usage"]["input_tokens_details"]["cached_tokens"].GetUint64(), 4);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 10);
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyServablePreparePartialResponseResponsesEndpointHasCorrectUsageInCompletedEvent) {
    auto ctx = makeLegacyResponsesContext(tokenizer, /*numInputTokens=*/10, /*numGeneratedTokens=*/5);
    ctx->results.perf_metrics.num_prefix_cache_hit_tokens = 4;
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::LegacyServable servable;
    ASSERT_EQ(servable.preparePartialResponse(ctxBase), absl::OkStatus());

    const std::string& response = ctxBase->response;
    ASSERT_NE(response.find("\"type\":\"response.completed\""), std::string::npos)
        << "response.completed event must be present: " << response;
    ASSERT_NE(response.find("\"output_tokens\":5"), std::string::npos)
        << "output_tokens must equal num_generated_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"input_tokens\":10"), std::string::npos)
        << "input_tokens must equal num_input_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"total_tokens\":15"), std::string::npos)
        << "total_tokens must be input+output: " << response;
    ASSERT_NE(response.find("\"input_tokens_details\":{\"cached_tokens\":4}"), std::string::npos) << response;
    ASSERT_FALSE(ctxBase->sendLoopbackSignal);
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyServablePreparePartialResponseResponsesEndpointHasCorrectUsageOnLength) {
    auto ctx = makeLegacyResponsesContext(tokenizer, /*numInputTokens=*/8, /*numGeneratedTokens=*/3,
        ov::genai::GenerationFinishReason::LENGTH);
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::LegacyServable servable;
    ASSERT_EQ(servable.preparePartialResponse(ctxBase), absl::OkStatus());

    const std::string& response = ctxBase->response;
    ASSERT_NE(response.find("\"type\":\"response.incomplete\""), std::string::npos)
        << "response.incomplete event must be present for LENGTH finish reason: " << response;
    ASSERT_NE(response.find("\"output_tokens\":3"), std::string::npos)
        << "output_tokens must equal num_generated_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"input_tokens\":8"), std::string::npos)
        << "input_tokens must equal num_input_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"input_tokens_details\":{\"cached_tokens\":0}"), std::string::npos) << response;
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyServableParserExceptionCancelsGenerationAndReportsFailure) {
    ovms::ToolsSchemas_t emptyToolsSchema{};
    auto outputParser = std::make_shared<ovms::OutputParser>(*tokenizer, "mistral", "", emptyToolsSchema, ovms::ModelGenerationContext{});

    int finalCallbackCount = 0;
    auto callback = [&](ovms::Delta /*delta*/, bool isLast) -> ov::genai::StreamingStatus {
        if (isLast) {
            finalCallbackCount++;
        }
        return ov::genai::StreamingStatus::RUNNING;
    };
    auto streamer = std::make_shared<ovms::OVMSTextStreamer>(*tokenizer, outputParser, /*tools_available=*/true, callback, ov::AnyMap{});

    // "arguments" appears before "name" is known - MistralToolParser::parseChunk throws for this shape.
    const std::string malformedToolCall = "[{\"arguments\": {\"x\": 1}, \"name\": \"foo\"}]";
    auto inputIds = tokenizer->encode(malformedToolCall, ov::genai::add_special_tokens(false)).input_ids;
    std::vector<int64_t> tokens(inputIds.data<int64_t>(), inputIds.data<int64_t>() + inputIds.get_size());
    ASSERT_FALSE(tokens.empty());

    ov::genai::StreamingStatus status = ov::genai::StreamingStatus::RUNNING;
    ASSERT_NO_THROW(status = streamer->write(tokens));
    if (status == ov::genai::StreamingStatus::RUNNING) {
        // Offending text may still be sitting in the delay buffer - end() flushes it.
        ASSERT_NO_THROW(streamer->end());
    }
    ASSERT_TRUE(streamer->hadParserError());
    ASSERT_FALSE(streamer->parserErrorMessage().empty());
    EXPECT_EQ(finalCallbackCount, 1);

    // Mirrors what LegacyExecutor::processRequest does with the streamer after pipe->generate() returns.
    auto ctx = makeLegacyResponsesContext(tokenizer, /*numInputTokens=*/10, /*numGeneratedTokens=*/5);
    ASSERT_NE(ctx, nullptr);
    ctx->textStreamer = streamer;
    ctx->success = !streamer->hadParserError();

    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    ovms::LegacyServable servable;
    EXPECT_EQ(servable.preparePartialResponse(ctxBase),
        absl::InvalidArgumentError("Request processing failed, check its correctness."));
}

TEST_F(HttpOpenAIHandlerParsingTest, vlmLegacyServablePreparePartialResponseResponsesEndpointHasCorrectUsageInCompletedEvent) {
    auto ctx = std::make_shared<ovms::VisualLanguageModelLegacyServableExecutionContext>();

    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(R"({"model":"llama","input":"test","stream":true})");
    ctx->endpoint = ovms::Endpoint::RESPONSES;

    auto apiHandler = std::make_shared<ovms::OpenAIResponsesHandler>(
        *ctx->payload.parsedJson, ovms::Endpoint::RESPONSES,
        std::chrono::system_clock::now(), *tokenizer);
    std::optional<uint32_t> maxTokensLimit;
    const absl::Status parseStatus = apiHandler->parseRequest(maxTokensLimit, 0, std::nullopt);
    ASSERT_TRUE(parseStatus.ok()) << parseStatus;
    ctx->apiHandler = apiHandler;

    ctx->results.finish_reasons.push_back(ov::genai::GenerationFinishReason::STOP);
    ctx->results.perf_metrics.num_input_tokens = 12;
    ctx->results.perf_metrics.num_generated_tokens = 6;
    ctx->results.perf_metrics.num_prefix_cache_hit_tokens = 7;
    ctx->success = true;
    ctx->readySignal.set_value();
    ctx->deltaChannel.signalComplete();
    ctx->textStreamer = makeNoopTextStreamer(*tokenizer);

    ovms::VisualLanguageModelLegacyServable servable;
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    ASSERT_EQ(servable.preparePartialResponse(ctxBase), absl::OkStatus());

    const std::string& response = ctxBase->response;
    ASSERT_NE(response.find("\"type\":\"response.completed\""), std::string::npos)
        << "response.completed event must be present: " << response;
    ASSERT_NE(response.find("\"output_tokens\":6"), std::string::npos)
        << "output_tokens must equal num_generated_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"input_tokens\":12"), std::string::npos)
        << "input_tokens must equal num_input_tokens from perf_metrics: " << response;
    ASSERT_NE(response.find("\"total_tokens\":18"), std::string::npos)
        << "total_tokens must be input+output: " << response;
    ASSERT_NE(response.find("\"input_tokens_details\":{\"cached_tokens\":7}"), std::string::npos) << response;
    ASSERT_FALSE(ctxBase->sendLoopbackSignal);
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyTranscriptionStreamingEndsWithDoneMarker) {
    auto ctx = std::make_shared<ovms::LegacyServableExecutionContext>();
    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(R"({"model":"qwen3-asr","stream":true})");
    ctx->endpoint = ovms::Endpoint::TRANSCRIPTIONS;
    auto apiHandler = std::make_shared<ovms::OpenAITranscriptionsHandler>(
        *ctx->payload.parsedJson, ctx->endpoint, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(apiHandler->parseRequest(100, 0, std::nullopt).ok());
    ctx->apiHandler = apiHandler;
    ctx->results.finish_reasons.push_back(ov::genai::GenerationFinishReason::STOP);
    ctx->deltaChannel.push(ovms::ContentDelta{"speech"});
    ctx->readySignal.set_value();
    ctx->deltaChannel.signalComplete();

    std::shared_ptr<ovms::GenAiServableExecutionContext> baseContext = ctx;
    ASSERT_TRUE(ovms::prepareLegacyPartialResponse(baseContext).ok());
    const std::string& response = baseContext->response;
    const auto terminalEvent = response.find("\"type\":\"transcript.text.done\"");
    const auto doneMarker = response.find("data: [DONE]\n\n");
    ASSERT_NE(terminalEvent, std::string::npos) << response;
    ASSERT_NE(doneMarker, std::string::npos) << response;
    EXPECT_LT(terminalEvent, doneMarker);
    EXPECT_EQ(doneMarker + std::string("data: [DONE]\n\n").size(), response.size());
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyTranscriptionStreamingIncludesUsageInDoneEvent) {
    auto ctx = std::make_shared<ovms::LegacyServableExecutionContext>();
    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(R"({"model":"qwen3-asr","stream":true,"stream_options":{"include_usage":true}})");
    ctx->endpoint = ovms::Endpoint::TRANSCRIPTIONS;
    auto apiHandler = std::make_shared<ovms::OpenAITranscriptionsHandler>(
        *ctx->payload.parsedJson, ctx->endpoint, std::chrono::system_clock::now(), *tokenizer);
    ASSERT_TRUE(apiHandler->parseRequest(100, 0, std::nullopt).ok());
    ctx->apiHandler = apiHandler;
    ctx->results.perf_metrics.num_input_tokens = 12;
    ctx->results.perf_metrics.num_generated_tokens = 6;
    ctx->results.finish_reasons.push_back(ov::genai::GenerationFinishReason::STOP);
    ctx->deltaChannel.push(ovms::ContentDelta{"speech"});
    ctx->readySignal.set_value();
    ctx->deltaChannel.signalComplete();

    std::shared_ptr<ovms::GenAiServableExecutionContext> baseContext = ctx;
    ASSERT_TRUE(ovms::prepareLegacyPartialResponse(baseContext).ok());
    const std::string& response = baseContext->response;
    const auto terminalEvent = response.find("\"type\":\"transcript.text.done\"");
    const auto usage = response.find("\"usage\":{\"type\":\"tokens\",\"input_tokens\":12,\"output_tokens\":6,\"total_tokens\":18}");
    const auto doneMarker = response.find("data: [DONE]\n\n");
    ASSERT_NE(terminalEvent, std::string::npos) << response;
    ASSERT_NE(usage, std::string::npos) << response;
    ASSERT_NE(doneMarker, std::string::npos) << response;
    EXPECT_LT(terminalEvent, usage);
    EXPECT_LT(usage, doneMarker);
}

TEST_F(HttpOpenAIHandlerParsingTest, legacyServablePreparePartialResponseChatCompletionsStreamingHasCorrectUsageChunk) {
    auto ctx = std::make_shared<ovms::LegacyServableExecutionContext>();

    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(
        R"({"model":"llama","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]})");
    ctx->endpoint = ovms::Endpoint::CHAT_COMPLETIONS;

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        *ctx->payload.parsedJson, ovms::Endpoint::CHAT_COMPLETIONS,
        std::chrono::system_clock::now(), *tokenizer);
    uint32_t maxTokensLimit = 100;
    const absl::Status parseStatus = apiHandler->parseRequest(maxTokensLimit, 0, std::nullopt);
    ASSERT_TRUE(parseStatus.ok()) << parseStatus;
    ctx->apiHandler = apiHandler;

    ctx->results.finish_reasons.push_back(ov::genai::GenerationFinishReason::STOP);
    ctx->results.perf_metrics.num_input_tokens = 10;
    ctx->results.perf_metrics.num_generated_tokens = 5;
    ctx->results.perf_metrics.num_prefix_cache_hit_tokens = 4;
    ctx->success = true;
    ctx->readySignal.set_value();
    ctx->deltaChannel.signalComplete();
    ctx->textStreamer = makeNoopTextStreamer(*tokenizer);

    ovms::LegacyServable servable;
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    ASSERT_EQ(servable.preparePartialResponse(ctxBase), absl::OkStatus());

    // For chat_completions, usage is in the separate SSE usage chunk (not in the
    // final delta chunk), so it should be present even though set*Usage was called
    // before serializeStreamingChunk in the fixed code.
    const std::string& response = ctxBase->response;
    ASSERT_NE(response.find("\"completion_tokens\":5"), std::string::npos)
        << "completion_tokens must be in usage chunk: " << response;
    ASSERT_NE(response.find("\"prompt_tokens\":10"), std::string::npos)
        << "prompt_tokens must be in usage chunk: " << response;
    ASSERT_NE(response.find("\"total_tokens\":15"), std::string::npos)
        << "total_tokens must be in usage chunk: " << response;
    ASSERT_NE(response.find("\"prompt_tokens_details\":{\"cached_tokens\":4}"), std::string::npos) << response;
    ASSERT_NE(response.find("[DONE]"), std::string::npos)
        << "[DONE] must be present: " << response;
    ASSERT_FALSE(ctxBase->sendLoopbackSignal);
}

static std::shared_ptr<ovms::OmniModelLegacyServableExecutionContext> makeOmniChatContext(
    const std::shared_ptr<ov::genai::Tokenizer>& tok, const std::string& requestJson,
    std::string toolParserName = "", std::string reasoningParserName = "") {
    auto ctx = std::make_shared<ovms::OmniModelLegacyServableExecutionContext>();
    ctx->payload.client = std::make_shared<NeverDisconnectedClient>();
    ctx->payload.parsedJson = std::make_shared<rapidjson::Document>();
    ctx->payload.parsedJson->Parse(requestJson.c_str());
    ctx->endpoint = ovms::Endpoint::CHAT_COMPLETIONS;

    auto apiHandler = std::make_shared<ovms::OpenAIChatCompletionsHandler>(
        *ctx->payload.parsedJson, ovms::Endpoint::CHAT_COMPLETIONS,
        std::chrono::system_clock::now(), *tok, toolParserName, reasoningParserName);
    if (!apiHandler->parseRequest(100, 0, std::nullopt).ok()) {
        return nullptr;
    }
    ctx->apiHandler = apiHandler;
    auto requestResult = apiHandler->extractRequest();
    if (!requestResult.ok()) {
        return nullptr;
    }
    auto* conversationRequest = std::get_if<ovms::ConversationRequest>(&*requestResult);
    if (conversationRequest == nullptr) {
        return nullptr;
    }
    ctx->request.emplace(std::move(*conversationRequest));

    ctx->results.finish_reasons.push_back(ov::genai::GenerationFinishReason::STOP);
    ctx->results.perf_metrics.num_input_tokens = 10;
    ctx->results.perf_metrics.num_generated_tokens = 5;
    ctx->results.perf_metrics.num_prefix_cache_hit_tokens = 4;
    ctx->success = true;
    ctx->readySignal.set_value();
    return ctx;
}

class TestableOmniModelLegacyServable : public ovms::OmniModelLegacyServable {
public:
    using ovms::OmniModelLegacyServable::initializeTextStreamer;
};

TEST_F(HttpOpenAIHandlerParsingTest, OmniUnaryStreamerSeparatesReasoningAndPreservesAudioTranscript) {
    auto ctx = makeOmniChatContext(tokenizer,
        R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"modalities":["text","audio"],"audio":{"format":"pcm16"}})", "", "qwen3");
    ASSERT_NE(ctx, nullptr);
    const auto reasoningContext = ovms::determineModelGenerationContext(
        ovms::getDefaultReasoningParsingConfig("qwen3"), "<think>\n");
    ctx->apiHandler->initOutputParser(reasoningContext);
    ASSERT_TRUE(ctx->getOutputOptions().audio.has_value());
    EXPECT_EQ(ctx->getOutputOptions().audio->format, ovms::AudioOutputFormat::PCM16);
    ov::Tensor waveform(ov::element::f32, {2});
    waveform.data<float>()[0] = 0.0f;
    waveform.data<float>()[1] = 0.0f;
    ctx->results.speech_result.waveforms.push_back(waveform);
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    TestableOmniModelLegacyServable servable;
    servable.getProperties()->tokenizer = *tokenizer;
    servable.initializeTextStreamer(ctxBase);
    const auto encoded = tokenizer->encode(R"(analysis</think>{"answer":"yes"})", ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> tokens(encoded.data<int64_t>(), encoded.data<int64_t>() + encoded.get_size());
    ctx->textStreamer->write(tokens);
    ctx->textStreamer->end();
    ASSERT_EQ(servable.prepareCompleteResponse(ctxBase), absl::OkStatus());
    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError());
    const auto& message = response["choices"][0]["message"];
    EXPECT_STREQ(message["reasoning_content"].GetString(), "analysis");
    EXPECT_STREQ(message["content"].GetString(), R"({"answer":"yes"})");
    EXPECT_STREQ(message["audio"]["transcript"].GetString(), R"({"answer":"yes"})");
}

TEST_F(HttpOpenAIHandlerParsingTest, OmniUnaryWavOutputPreservesFloat32Format) {
    auto ctx = makeOmniChatContext(tokenizer,
        R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["audio"],"audio":{"voice":"m02","format":"wav"}})");
    ASSERT_NE(ctx, nullptr);
    ASSERT_TRUE(ctx->getOutputOptions().audio.has_value());
    EXPECT_EQ(ctx->getOutputOptions().audio->format, ovms::AudioOutputFormat::WAV);
    ov::Tensor waveform(ov::element::f32, {2});
    waveform.data<float>()[0] = 0.25f;
    waveform.data<float>()[1] = -0.25f;
    ctx->results.speech_result.waveforms.push_back(waveform);
    ctx->deltaChannel.signalComplete();

    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    ovms::OmniModelLegacyServable servable;
    ASSERT_EQ(servable.prepareCompleteResponse(ctxBase), absl::OkStatus());

    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError());
    const auto& audio = response["choices"][0]["message"]["audio"]["data"];
    ASSERT_TRUE(audio.IsString());
    std::string wav;
    ASSERT_TRUE(absl::Base64Unescape(audio.GetString(), &wav));
    ASSERT_GE(wav.size(), 44u);
    uint16_t format = 0;
    uint16_t bitsPerSample = 0;
    std::memcpy(&format, wav.data() + 20, sizeof(format));
    std::memcpy(&bitsPerSample, wav.data() + 34, sizeof(bitsPerSample));
    EXPECT_EQ(format, 3);
    EXPECT_EQ(bitsPerSample, 32);
}

TEST_F(HttpOpenAIHandlerParsingTest, OmniUnaryStreamerParsesToolCalls) {
    auto ctx = makeOmniChatContext(tokenizer,
        R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"weather"}}],"tool_choice":"required"})", "hermes3", "");
    ASSERT_NE(ctx, nullptr);
    ctx->apiHandler->initOutputParser({});
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;
    TestableOmniModelLegacyServable servable;
    servable.getProperties()->tokenizer = *tokenizer;
    servable.initializeTextStreamer(ctxBase);
    const auto encoded = tokenizer->encode(R"(<tool_call>{"name":"weather","arguments":{}}</tool_call>)", ov::genai::add_special_tokens(false)).input_ids;
    const std::vector<int64_t> tokens(encoded.data<int64_t>(), encoded.data<int64_t>() + encoded.get_size());
    ctx->textStreamer->write(tokens);
    ctx->textStreamer->end();
    ASSERT_EQ(servable.prepareCompleteResponse(ctxBase), absl::OkStatus());
    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError());
    const auto& calls = response["choices"][0]["message"]["tool_calls"];
    ASSERT_EQ(calls.Size(), 1);
    EXPECT_STREQ(calls[0]["function"]["name"].GetString(), "weather");
    EXPECT_STREQ(calls[0]["function"]["arguments"].GetString(), "{}");
}

TEST_F(HttpOpenAIHandlerParsingTest, omniLegacyServablePrepareCompleteResponseChatCompletionsHasCachedTokens) {
    auto ctx = makeOmniChatContext(tokenizer, R"({"model":"llama","messages":[{"role":"user","content":"hi"}]})");
    ASSERT_NE(ctx, nullptr);
    ctx->deltaChannel.push(makeContentDelta("Hello"));
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::OmniModelLegacyServable servable;
    ASSERT_EQ(servable.prepareCompleteResponse(ctxBase), absl::OkStatus());

    rapidjson::Document response;
    response.Parse(ctxBase->response.c_str());
    ASSERT_FALSE(response.HasParseError()) << ctxBase->response;
    EXPECT_EQ(response["usage"]["prompt_tokens"].GetUint64(), 10);
    EXPECT_EQ(response["usage"]["completion_tokens"].GetUint64(), 5);
    EXPECT_EQ(response["usage"]["total_tokens"].GetUint64(), 15);
    EXPECT_EQ(response["usage"]["prompt_tokens_details"]["cached_tokens"].GetUint64(), 4);
}

TEST_F(HttpOpenAIHandlerParsingTest, omniLegacyServablePreparePartialResponseChatCompletionsUsageChunkHasCachedTokens) {
    auto ctx = makeOmniChatContext(tokenizer,
        R"({"model":"llama","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]})");
    ASSERT_NE(ctx, nullptr);
    ctx->deltaChannel.signalComplete();
    std::shared_ptr<ovms::GenAiServableExecutionContext> ctxBase = ctx;

    ovms::OmniModelLegacyServable servable;
    ASSERT_EQ(servable.preparePartialResponse(ctxBase), absl::OkStatus());

    const std::string& response = ctxBase->response;
    EXPECT_NE(response.find("\"prompt_tokens\":10"), std::string::npos) << response;
    EXPECT_NE(response.find("\"completion_tokens\":5"), std::string::npos) << response;
    EXPECT_NE(response.find("\"total_tokens\":15"), std::string::npos) << response;
    EXPECT_NE(response.find("\"prompt_tokens_details\":{\"cached_tokens\":4}"), std::string::npos) << response;
}

// === Audio/Modalities Parsing Tests (Omni pipeline support) ===

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesWithAudioSetsAudioOutputRequested) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["text","audio"],"audio":{"voice":"m02","format":"wav"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getRequest().audioOutputRequested);
    EXPECT_TRUE(apiHandler->getRequest().textOutputRequested);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesAudioOnlySuppressesText) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["audio"],"audio":{"voice":"m02","format":"pcm16"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getRequest().audioOutputRequested);
    EXPECT_FALSE(apiHandler->getRequest().textOutputRequested);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesTextOnlyKeepsDefaults) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["text"]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_FALSE(apiHandler->getRequest().audioOutputRequested);
    EXPECT_TRUE(apiHandler->getRequest().textOutputRequested);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesNotAnArrayFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":"audio"})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("modalities is not an array"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesNonStringElementFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":[123]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("modalities array must contain strings"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioVoiceAndFormatWav) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["audio"],"audio":{"voice":"f04","format":"wav"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_EQ(apiHandler->getRequest().audioVoice, "f04");
    EXPECT_EQ(apiHandler->getRequest().audioFormat, ovms::OpenAIRequest::AudioFormat::WAV);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioFormatPcm16) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":{"voice":"m31","format":"pcm16"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_EQ(apiHandler->getRequest().audioVoice, "m31");
    EXPECT_EQ(apiHandler->getRequest().audioFormat, ovms::OpenAIRequest::AudioFormat::PCM16);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioInvalidFormatFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":{"voice":"m02","format":"mp3"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("audio.format must be \"wav\" or \"pcm16\""));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioNotAnObjectFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":"invalid"})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("audio is not an object"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioChunkFrames) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"chunk_frames":8})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_EQ(apiHandler->getRequest().audioChunkFrames, 8u);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioChunkFramesDefaultIsFour) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":{"voice":"m02","format":"wav"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_EQ(apiHandler->getRequest().audioChunkFrames, 4u);
}

TEST(OutputOptionsTest, DefaultsToNoRequestedModalities) {
    const ovms::OutputOptions options;
    EXPECT_FALSE(options.text.has_value());
    EXPECT_FALSE(options.audio.has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, ExtractsCompletionRequest) {
    doc.Parse(R"({"model":"llama","prompt":"hello","max_tokens":8})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::CompletionRequest>(*requestResult));
    const auto& completion = std::get<ovms::CompletionRequest>(*requestResult);
    EXPECT_EQ(completion.prompt, "hello");
    EXPECT_EQ(completion.options.generation.stopping.maxTokens, 8);
}

TEST_F(HttpOpenAIHandlerParsingTest, ExtractsResponsesStringAsConversation) {
    doc.Parse(R"({"model":"llama","input":"hello"})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
    ASSERT_EQ(conversation.chatHistory.size(), 1u);
    EXPECT_EQ(conversation.chatHistory[0]["content"].as_string().value_or(""), "hello");
    EXPECT_TRUE(conversation.options.output.text.has_value());
    EXPECT_FALSE(conversation.options.output.audio.has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, ExtractsTextAndAudioOutputs) {
    doc.Parse(R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["text","audio"]})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& outputOptions = std::get<ovms::ConversationRequest>(*requestResult).options.output;
    EXPECT_TRUE(outputOptions.text.has_value());
    ASSERT_TRUE(outputOptions.audio.has_value());
    EXPECT_EQ(outputOptions.audio->format, ovms::AudioOutputFormat::WAV);
    EXPECT_EQ(outputOptions.audio->chunkFrames, ovms::AudioOutputOptions::DEFAULT_CHUNK_FRAMES);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParserToolAvailabilityMatchesExtractedHistory) {
    doc.Parse(R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}]})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
    const auto tools = ovms::PreparedToolInputs::fromChatHistory(conversation.chatHistory, conversation.options.toolCalling);
    ASSERT_EQ(tools.schemas.size(), 1u);

    apiHandler->initOutputParser({});
    EXPECT_TRUE(apiHandler->areToolsAvailable());
}

TEST_F(HttpOpenAIHandlerParsingTest, AudioSettingsWithoutAudioOutputRemainTextOnly) {
    doc.Parse(R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":{"voice":"f04","format":"pcm16"},"chunk_frames":8})");
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& outputOptions = std::get<ovms::ConversationRequest>(*requestResult).options.output;
    EXPECT_TRUE(outputOptions.text.has_value());
    EXPECT_FALSE(outputOptions.audio.has_value());
}

TEST_F(HttpOpenAIHandlerParsingTest, ExtractingTaskRequestTransfersAudioOutputOptions) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":["audio"],"audio":{"voice":"f04","format":"pcm16"},"chunk_frames":8,"skip_special_tokens":false})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());

    auto requestResult = apiHandler->extractRequest();
    ASSERT_TRUE(requestResult.ok()) << requestResult.status();
    ASSERT_TRUE(std::holds_alternative<ovms::ConversationRequest>(*requestResult));
    const auto& conversation = std::get<ovms::ConversationRequest>(*requestResult);
    EXPECT_FALSE(conversation.options.generation.skipSpecialTokens);
    EXPECT_FALSE(conversation.options.output.text.has_value());
    ASSERT_TRUE(conversation.options.output.audio.has_value());
    EXPECT_EQ(conversation.options.output.audio->voice, "f04");
    EXPECT_EQ(conversation.options.output.audio->format, ovms::AudioOutputFormat::PCM16);
    EXPECT_EQ(conversation.options.output.audio->chunkFrames, 8u);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesNullIsIgnored) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"modalities":null})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_FALSE(apiHandler->getRequest().audioOutputRequested);
    EXPECT_TRUE(apiHandler->getRequest().textOutputRequested);
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingAudioNullIsIgnored) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":"hi"}],"audio":null})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_EQ(apiHandler->getRequest().audioFormat, ovms::OpenAIRequest::AudioFormat::WAV);  // default
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioContentPartInChatCompletions) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"text","text":"describe this"},{"type":"input_audio","input_audio":{"data":"dGVzdA==","format":"wav"}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    // Content array is preserved for AudioDecodingProcessor
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_TRUE(chatHistory[0]["content"].is_array());
    EXPECT_EQ(chatHistory[0]["content"][1]["type"].as_string().value_or(""), "input_audio");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioMissingObjectInChatCompletionsFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"input_audio"}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("Invalid message structure - input_audio object missing"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioMissingDataFieldInChatCompletionsFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("Invalid message structure - input_audio does not have a valid data field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingVideoUrlEmptyFrameArrayInChatCompletionsFails) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":[]}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("Invalid message structure - video_url url array cannot be empty"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingVideoUrlEncodedSourceInChatCompletions) {
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://media.example.com/video.mp4"}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    const auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_EQ(chatHistory[0]["content"][0]["video_url"]["url"].as_string().value_or(""),
        "https://media.example.com/video.mp4");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingVideoUrlOversizedFrameArrayInChatCompletionsFails) {
    constexpr uint32_t MAX_FRAMES = 2;
    std::string frames;
    for (uint32_t i = 0; i < MAX_FRAMES + 1; i++) {
        frames += (i ? ",\"x\"" : "\"x\"");
    }
    std::string json = R"({"model":"llama","messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":[)" + frames + R"(]}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::CHAT_COMPLETIONS);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt, std::nullopt, std::nullopt, MAX_FRAMES),
        absl::InvalidArgumentError("Invalid message structure - video_url url array exceeds the allowed maximum of " + std::to_string(MAX_FRAMES) + " frames"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioInResponsesAPI) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_audio","input_audio":{"data":"dGVzdA==","format":"wav"}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_TRUE(chatHistory[0]["content"].is_array());
    EXPECT_EQ(chatHistory[0]["content"][1]["type"].as_string().value_or(""), "input_audio");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioMissingObjectInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_audio"}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_audio requires input_audio object field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputAudioMissingDataInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_audio.data is missing or invalid"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoEncodedSourceStringInResponsesAPI) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_video","video_url":"https://media.example.com/video.mp4"}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_EQ(chatHistory[0]["content"][1]["type"].as_string().value_or(""), "video_url");
    EXPECT_EQ(chatHistory[0]["content"][1]["video_url"]["url"].as_string().value_or(""),
        "https://media.example.com/video.mp4");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoFrameArrayObjectInResponsesAPI) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":{"url":["a.jpg","b.jpg"]}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    auto& chatHistory = apiHandler->getChatHistory();
    ASSERT_EQ(chatHistory.size(), 1);
    EXPECT_EQ(chatHistory[0]["content"][0]["type"].as_string().value_or(""), "video_url");
    ASSERT_TRUE(chatHistory[0]["content"][0]["video_url"]["url"].is_array());
    EXPECT_EQ(chatHistory[0]["content"][0]["video_url"]["url"].size(), 2);
    EXPECT_EQ(chatHistory[0]["content"][0]["video_url"]["url"][1].as_string().value_or(""), "b.jpg");
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoMissingVideoUrlInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video"}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video requires video_url field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoEmptyFrameArrayInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":[]}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video.video_url array cannot be empty"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoNonStringFrameInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":{"url":["a.jpg",1]}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video.video_url array must contain only strings"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoEmptyStringInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":""}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video.video_url string cannot be empty"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoObjectWithoutUrlInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":{}}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video.video_url.url is missing"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoInvalidTypeInResponsesFails) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":42}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt),
        absl::InvalidArgumentError("input_video.video_url must be a string, an array of strings or an object with url field"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingInputVideoOversizedFrameArrayInResponsesFails) {
    constexpr uint32_t MAX_FRAMES = 2;
    std::string frames;
    for (uint32_t i = 0; i < MAX_FRAMES + 1; i++) {
        frames += (i ? ",\"x\"" : "\"x\"");
    }
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_video","video_url":[)" + frames + R"(]}]}]})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    EXPECT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt, std::nullopt, std::nullopt, MAX_FRAMES),
        absl::InvalidArgumentError("input_video.video_url array exceeds the allowed maximum of " + std::to_string(MAX_FRAMES) + " frames"));
}

TEST_F(HttpOpenAIHandlerParsingTest, ParsingModalitiesWorksForResponsesEndpoint) {
    std::string json = R"({"model":"llama","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}],"modalities":["text","audio"],"audio":{"voice":"f245","format":"pcm16"}})";
    doc.Parse(json.c_str());
    ASSERT_FALSE(doc.HasParseError());
    auto apiHandler = createHandler(ovms::Endpoint::RESPONSES);
    ASSERT_EQ(apiHandler->parseRequest(std::nullopt, 0, std::nullopt), absl::OkStatus());
    EXPECT_TRUE(apiHandler->getRequest().audioOutputRequested);
    EXPECT_TRUE(apiHandler->getRequest().textOutputRequested);
    EXPECT_EQ(apiHandler->getRequest().audioVoice, "f245");
    EXPECT_EQ(apiHandler->getRequest().audioFormat, ovms::OpenAIRequest::AudioFormat::PCM16);
}
