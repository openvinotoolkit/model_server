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
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "../embeddings/embeddings_node_initializer_utils.hpp"
#include "../http_rest_api_handler.hpp"
#include "../mediapipe_internal/mediapipefactory.hpp"
#include "src/servable_management/servablemanagermodule.hpp"
#include "../server.hpp"
#include "rapidjson/document.h"
#include "test_http_utils.hpp"
#include "test_file_utils.hpp"
#include "test_utils.hpp"
#include "platform_utils.hpp"

using namespace ovms;

namespace {

struct EmbeddingsPoolingCase {
    std::string testName;
    std::string configContent;
    mediapipe::EmbeddingsCalculatorOVOptions_Pooling expectedPooling;
    mediapipe::EmbeddingsCalculatorOVOptions_Pooling overridePooling;
};

struct UnsupportedEmbeddingsPoolingCase {
    std::string testName;
    std::string configContent;
};

std::string getPoolingCaseName(const testing::TestParamInfo<EmbeddingsPoolingCase>& info) {
    return info.param.testName;
}

std::string getUnsupportedPoolingCaseName(const testing::TestParamInfo<UnsupportedEmbeddingsPoolingCase>& info) {
    return info.param.testName;
}

}  // namespace

class EmbeddingsPoolingConfigTest : public ::testing::TestWithParam<EmbeddingsPoolingCase> {
protected:
    TempDir tempDir;

    std::filesystem::path writePoolingConfig(const std::string& content) {
        const auto poolingDir = tempDir.dir / "1_Pooling";
        mkdirs(poolingDir);
        writeFile(poolingDir, "config.json", content);
        return tempDir.dir;
    }
};

TEST_P(EmbeddingsPoolingConfigTest, detectsPoolingFromConfig) {
    const auto& testCase = GetParam();
    const auto modelDir = writePoolingConfig(testCase.configContent);
    const auto poolingConfigPath = modelDir / "1_Pooling" / "config.json";

    const auto pooling = detectEmbeddingsPoolingFromConfig(poolingConfigPath);

    ASSERT_TRUE(pooling.has_value());
    EXPECT_EQ(*pooling, testCase.expectedPooling);
}

TEST_P(EmbeddingsPoolingConfigTest, returnsConfigPoolingWhenGraphDoesNotSpecifyIt) {
    const auto& testCase = GetParam();
    const auto modelDir = writePoolingConfig(testCase.configContent);

    const auto pooling = resolveEmbeddingsPooling(
        modelDir,
        std::nullopt);

    EXPECT_EQ(pooling, testCase.expectedPooling);
}

TEST_P(EmbeddingsPoolingConfigTest, graphPoolingOverridesConfigPooling) {
    const auto& testCase = GetParam();
    const auto modelDir = writePoolingConfig(testCase.configContent);

    const auto pooling = resolveEmbeddingsPooling(
        modelDir,
        std::make_optional(testCase.overridePooling));

    EXPECT_EQ(pooling, testCase.overridePooling);
}

INSTANTIATE_TEST_SUITE_P(
    EmbeddingsPoolingModes,
    EmbeddingsPoolingConfigTest,
    ::testing::Values(
        EmbeddingsPoolingCase{
            "Cls",
            R"({
                "pooling_mode_cls_token": true,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_lasttoken": false
            })",
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_CLS,
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_LAST,
        },
        EmbeddingsPoolingCase{
            "Mean",
            R"({
                "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": true,
                "pooling_mode_lasttoken": false
            })",
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_MEAN,
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_CLS,
        },
        EmbeddingsPoolingCase{
            "Last",
            R"({
                "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_lasttoken": true
            })",
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_LAST,
            mediapipe::EmbeddingsCalculatorOVOptions_Pooling_MEAN,
        }),
    getPoolingCaseName);

class UnsupportedEmbeddingsPoolingConfigTest : public ::testing::TestWithParam<UnsupportedEmbeddingsPoolingCase> {
protected:
    TempDir tempDir;

    std::filesystem::path writePoolingConfig(const std::string& content) {
        const auto poolingDir = tempDir.dir / "1_Pooling";
        mkdirs(poolingDir);
        writeFile(poolingDir, "config.json", content);
        return tempDir.dir;
    }
};

TEST_P(UnsupportedEmbeddingsPoolingConfigTest, returnsNulloptForUnsupportedPoolingMode) {
    const auto& testCase = GetParam();
    const auto modelDir = writePoolingConfig(testCase.configContent);
    const auto poolingConfigPath = modelDir / "1_Pooling" / "config.json";

    const auto pooling = detectEmbeddingsPoolingFromConfig(poolingConfigPath);

    EXPECT_FALSE(pooling.has_value());
}

TEST_P(UnsupportedEmbeddingsPoolingConfigTest, fallsBackToGraphDefaultWhenUnsupportedPoolingModeIsConfigured) {
    const auto& testCase = GetParam();
    const auto modelDir = writePoolingConfig(testCase.configContent);

    const auto pooling = resolveEmbeddingsPooling(
        modelDir,
        std::nullopt);

    EXPECT_EQ(pooling, mediapipe::EmbeddingsCalculatorOVOptions_Pooling_CLS);
}

INSTANTIATE_TEST_SUITE_P(
    UnsupportedEmbeddingsPoolingModes,
    UnsupportedEmbeddingsPoolingConfigTest,
    ::testing::Values(
        UnsupportedEmbeddingsPoolingCase{
            "Max",
            R"({
                "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_lasttoken": false,
                "pooling_mode_max_tokens": true
            })",
        },
        UnsupportedEmbeddingsPoolingCase{
            "MeanSqrtLen",
            R"({
                "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_lasttoken": false,
                "pooling_mode_mean_sqrt_len_tokens": true
            })",
        },
        UnsupportedEmbeddingsPoolingCase{
            "WeightedMean",
            R"({
                "pooling_mode_cls_token": false,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_lasttoken": false,
                "pooling_mode_weightedmean_tokens": true
            })",
        }),
    getUnsupportedPoolingCaseName);

class EmbeddingsHttpTest : public V3HttpTest, public ::testing::WithParamInterface<std::string> {
protected:
    std::string endpoint = "/v1/embeddings";
    static std::unique_ptr<std::thread> t;

public:
    static void SetUpTestSuite() {
        std::string port = "9173";
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/embeddings/config_embeddings.json");
        SetUpSuite(port, configPath, t);
    }

    void SetUp() {
        V3HttpTest::SetUp();
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
        TearDownSuite(t);
    }
};
std::unique_ptr<std::thread> EmbeddingsHttpTest::t;

const int EMBEDDING_OUTPUT_SIZE = 768;
const int NON_NORMALIZED_EMBEDDING_L2_NORM = 15;

TEST_P(EmbeddingsHttpTest, simplePositive) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "dummyInput"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_TRUE(d.HasMember("usage"));
    ASSERT_TRUE(d["usage"].IsObject());
    ASSERT_TRUE(d["usage"].HasMember("prompt_tokens"));
    ASSERT_TRUE(d["usage"]["prompt_tokens"].IsInt());
    ASSERT_TRUE(d["usage"].HasMember("total_tokens"));
    ASSERT_TRUE(d["usage"]["total_tokens"].IsInt());
    double sum = 0;
    for (auto& value : d["data"][0]["embedding"].GetArray()) {
        sum += value.GetDouble() * value.GetDouble();
    }
    double norm = std::max(std::sqrt(sum), double(1e-12));
    ASSERT_NEAR(norm, 1.0, 1e-6);
    ASSERT_EQ(d["data"][0]["index"], 0);
}

TEST_P(EmbeddingsHttpTest, simplePositiveNoNorm) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(_no_norm",
            "input": "dummyInput"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_TRUE(d.HasMember("usage"));
    ASSERT_TRUE(d["usage"].IsObject());
    ASSERT_TRUE(d["usage"].HasMember("prompt_tokens"));
    ASSERT_TRUE(d["usage"]["prompt_tokens"].IsInt());
    ASSERT_TRUE(d["usage"].HasMember("total_tokens"));
    ASSERT_TRUE(d["usage"]["total_tokens"].IsInt());
    double sum = 0;
    for (auto& value : d["data"][0]["embedding"].GetArray()) {
        sum += value.GetDouble() * value.GetDouble();
    }
    double norm = std::max(std::sqrt(sum), double(1e-12));
    ASSERT_NEAR(norm, NON_NORMALIZED_EMBEDDING_L2_NORM, 1);
    ASSERT_EQ(d["data"][0]["index"], 0);
}

TEST_P(EmbeddingsHttpTest, simplePositiveBase64) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": "dummyInput",
            "encoding_format": "base64"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsString());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), ((4 * (EMBEDDING_OUTPUT_SIZE * sizeof(float)) / 3) + 3) & ~3);  // In base64 each symbol represents 3/4 of a byte rounded up
    ASSERT_EQ(d["data"][0]["index"], 0);
    ASSERT_TRUE(d.HasMember("usage"));
    ASSERT_TRUE(d["usage"].IsObject());
    ASSERT_TRUE(d["usage"].HasMember("prompt_tokens"));
    ASSERT_TRUE(d["usage"]["prompt_tokens"].IsInt());
    ASSERT_TRUE(d["usage"].HasMember("total_tokens"));
    ASSERT_TRUE(d["usage"]["total_tokens"].IsInt());
}

TEST_P(EmbeddingsHttpTest, simplePositiveInt) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": [111, 222, 121]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_P(EmbeddingsHttpTest, simplePositiveMultipleInts) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": [[111, 222, 121], [123, 221, 311]]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 2);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_EQ(d["data"][1]["object"], "embedding");
    ASSERT_TRUE(d["data"][1]["embedding"].IsArray());
    ASSERT_EQ(d["data"][1]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_P(EmbeddingsHttpTest, simplePositiveMultipleIntLengths) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": [[1, 2, 3, 4, 5, 6], [4, 5, 6, 7], [7, 8]]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 3);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_EQ(d["data"][1]["object"], "embedding");
    ASSERT_TRUE(d["data"][1]["embedding"].IsArray());
    ASSERT_EQ(d["data"][1]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_TRUE(d["data"][2]["embedding"].IsArray());
    ASSERT_EQ(d["data"][2]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_P(EmbeddingsHttpTest, simplePositiveMultipleStrings) {
    auto modelName = GetParam();
    std::string requestBody = R"(
        {
            "model": ")" + modelName +
                              R"(",
            "input": ["one", "two"]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 2);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_EQ(d["data"][1]["object"], "embedding");
    ASSERT_TRUE(d["data"][1]["embedding"].IsArray());
    ASSERT_EQ(d["data"][1]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_P(EmbeddingsHttpTest, positiveLongInput) {
    auto modelName = GetParam();
    std::string words;
    for (int i = 0; i < 500; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"" + modelName + "\", \"input\": \"" + words + " \"}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    std::cout << response << std::endl;
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_TRUE(d["usage"]["prompt_tokens"].IsInt());
    ASSERT_EQ(d["usage"]["prompt_tokens"], 502);  // 500 words + 2 special tokens
}

TEST_P(EmbeddingsHttpTest, negativeTooLongInput) {
    auto modelName = GetParam();
    std::string words;
    for (int i = 0; i < 511; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"" + modelName + "\", \"input\": \"" + words + " \"}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    std::cout << response << std::endl;
    ASSERT_EQ(ok.Code(), 1);
    ASSERT_THAT(status.string(), ::testing::HasSubstr("longer than allowed"));
}

TEST_P(EmbeddingsHttpTest, negativeTooLongInputPair) {
    auto modelName = GetParam();
    std::string words;
    for (int i = 0; i < 511; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"" + modelName + "\", \"input\": [\"" + words + " \", \"short prompt\"]}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    std::cout << response << std::endl;
    ASSERT_EQ(ok.Code(), 1);
    ASSERT_THAT(status.string(), ::testing::HasSubstr("longer than allowed"));
}

TEST_F(EmbeddingsHttpTest, positiveTruncatesTooLongInput) {
    std::string words;
    for (int i = 0; i < 600; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"embeddings_ov_truncate\", \"input\": \"" + words + " \"}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_EQ(d["usage"]["prompt_tokens"], 512);  // input is cut to the model context length
}

TEST_F(EmbeddingsHttpTest, relativePath) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov_relative",
            "input": [111, 222, 121]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_F(EmbeddingsHttpTest, positivePoolingMean) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov_pooling_mean",
            "input": [111, 222, 121]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_F(EmbeddingsHttpTest, positivePoolingLast) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov_pooling_last",
            "input": [111, 222, 121]
        }
    )";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_F(EmbeddingsHttpTest, positiveWithinConfiguredMaxLength) {
    std::string words;
    for (int i = 0; i < 20; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"embeddings_ov_max_length\", \"input\": \"" + words + " \"}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::OK)
        << status.string();
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
}

TEST_F(EmbeddingsHttpTest, negativeExceedsConfiguredMaxLength) {
    std::string words;
    for (int i = 0; i < 35; i++) {
        words += "hello ";
    }
    std::string requestBody = "{ \"model\": \"embeddings_ov_max_length\", \"input\": \"" + words + " \"}";

    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status,
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR)
        << status.string();
    ASSERT_THAT(status.string(), ::testing::HasSubstr("longer than allowed"));
}

TEST_F(EmbeddingsHttpTest, negativeExceedsConfiguredMaxBatchSizeStrings) {
    const std::string requestBody = R"({"model":"embeddings_ov_max_length","input":["one","two","three"]})";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
    ASSERT_THAT(status.string(), ::testing::HasSubstr("Batch size 3 exceeds allowed maximum of 2"));
}

TEST_F(EmbeddingsHttpTest, negativeExceedsConfiguredMaxBatchSizeTokens) {
    const std::string requestBody = R"({"model":"embeddings_ov_max_length","input":[[1],[2],[3]]})";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
    ASSERT_THAT(status.string(), ::testing::HasSubstr("Batch size 3 exceeds allowed maximum of 2"));
}

TEST_F(EmbeddingsHttpTest, positiveWithinConfiguredMaxBatchSize) {
    const std::string requestBody = R"({"model":"embeddings_ov_max_length","input":["one","two"]})";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::OK) << status.string();
}

TEST_F(EmbeddingsHttpTest, negativeExceedsDefaultMaxBatchSize) {
    std::string requestBody = R"({"model":"embeddings_ov","input":[)";
    for (size_t i = 0; i < 1025; ++i) {
        if (i != 0) {
            requestBody += ",";
        }
        requestBody += R"("a")";
    }
    requestBody += "]}";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
    ASSERT_THAT(status.string(), ::testing::HasSubstr("Batch size 1025 exceeds allowed maximum of 1024"));
}

TEST_F(EmbeddingsHttpTest, negativeExceedsRequestBodyLimit) {
    const std::string requestBody = R"({"model":"embeddings_ov","input":")" + std::string(2'000'000, 'a') + R"("})";
    Status status = handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
    ASSERT_THAT(status.string(), ::testing::HasSubstr("Request body size"));
    ASSERT_THAT(status.string(), ::testing::HasSubstr("2000000 bytes"));
}

TEST_F(EmbeddingsHttpTest, accessingCalculatorWithInvalidJson) {
    std::string requestBody = R"(
        {
           WRONG JSON
        }
    )";

    // new routing will forward invalid JSON to graph named "embeddings"
    const std::string uriThatMatchesGraphName = "/v1/embeddings_ov";

    headers.clear();  // no sign of application/json
    ASSERT_EQ(handler->parseRequestComponents(comp, "POST", uriThatMatchesGraphName, headers), ovms::StatusCode::OK);
    ASSERT_EQ(
        handler->dispatchToProcessor(uriThatMatchesGraphName, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

INSTANTIATE_TEST_SUITE_P(
    EmbeddingsHttpTestInstances,
    EmbeddingsHttpTest,
    ::testing::Values("embeddings_ov"));

static bool isMpReady(const std::string name) {
    ovms::Server& server = ovms::Server::instance();
    const ovms::Module* servableModule = server.getModule(ovms::SERVABLE_MANAGER_MODULE_NAME);
    if (!servableModule) {
        return false;
    }
    ModelManager* manager = &dynamic_cast<const ServableManagerModule*>(servableModule)->getServableManager();
    auto mediapipeGraphDefinition = manager->getMediapipeFactory().findDefinitionByName(name);
    if (!mediapipeGraphDefinition) {
        return false;
    }
    return mediapipeGraphDefinition->getStatus().isAvailable();
}

static bool waitMpReady(const std::string name) {
    SPDLOG_TRACE("waitMpReady:{}", name);
    auto start = std::chrono::high_resolution_clock::now();
    while (!isMpReady(name) &&
           (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start).count() < SERVER_START_FROM_CONFIG_TIMEOUT_SECONDS / 4)) {
        std::this_thread::sleep_for(std::chrono::microseconds(1000));
    }

    return isMpReady(name);
}

class EmbeddingsExtensionTest : public ::testing::Test {
protected:
    static std::unique_ptr<std::thread> t;
    static std::unique_ptr<std::thread> t1;

public:
    std::unique_ptr<ovms::HttpRestApiHandler> handler;

    std::unordered_map<std::string, std::string> headers{{"content-type", "application/json"}};
    ovms::HttpRequestComponents comp;
    const std::string endpoint = "/v1/embeddings_ov";
    std::shared_ptr<MockedServerRequestInterface> writer;
    std::shared_ptr<MockedMultiPartParser> multiPartParser;
    std::string response;
    ovms::HttpResponseComponents responseComponents;

    static void SetUpTestSuite() {
#ifdef _WIN32
        GTEST_SKIP() << "Skipping test because we have no custom extension built for Windows";
#endif
        std::string port = "9173";
        ovms::Server& server = ovms::Server::instance();
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/embeddings/config_embeddings.json");
        const char* extensionPath = std::filesystem::exists("/opt/libcustom_relu_cpu_extension.so") ? "/opt/libcustom_relu_cpu_extension.so" : "/ovms/src/example/SampleCpuExtension/libcustom_relu_cpu_extension.so";
        server.setShutdownRequest(0);
        randomizeAndEnsureFree(port);
        char* argv[] = {(char*)"ovms",
            (char*)"--config_path",
            (char*)configPath.c_str(),
            (char*)"--cpu_extension",
            (char*)extensionPath,
            (char*)"--port",
            (char*)port.c_str()};
        int argc = 7;
        t.reset(new std::thread([&argc, &argv, &server]() {
            EXPECT_EQ(EXIT_SUCCESS, server.start(argc, argv));
        }));
        EnsureServerStartedWithTimeout(server, 15);

        t1.reset(new std::thread([]() {
            const std::string embeddings_ov{"embeddings_ov"};
            ASSERT_EQ(waitMpReady(embeddings_ov), true);
            const std::string embeddings_ov_no_norm{"embeddings_ov_no_norm"};
            ASSERT_EQ(waitMpReady(embeddings_ov_no_norm), true);
            const std::string embeddings_ov_relative{"embeddings_ov_relative"};
            ASSERT_EQ(waitMpReady(embeddings_ov_relative), true);
            const std::string embeddings_ov_pooling_mean{"embeddings_ov_pooling_mean"};
            ASSERT_EQ(waitMpReady(embeddings_ov_pooling_mean), true);
            const std::string embeddings_ov_pooling_last{"embeddings_ov_pooling_last"};
            ASSERT_EQ(waitMpReady(embeddings_ov_pooling_last), true);
        }));

        if (t1->joinable())
            t1->join();
    }

    void SetUp() {
#ifdef _WIN32
        GTEST_SKIP() << "Skipping test because we have no custom extension built for Windows";
#endif
        writer = std::make_shared<MockedServerRequestInterface>();
        multiPartParser = std::make_shared<MockedMultiPartParser>();
        ovms::Server& server = ovms::Server::instance();
        handler = std::make_unique<ovms::HttpRestApiHandler>(server, 5);
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpoint, headers), ovms::StatusCode::OK);
    }

    static void TearDownTestSuite() {
#ifdef _WIN32
        GTEST_SKIP() << "Skipping test because we have no custom extension built for Windows";
#endif
        ovms::Server& server = ovms::Server::instance();
        server.setShutdownRequest(1);
        t->join();
        server.setShutdownRequest(0);
        if (t1->joinable())
            t1->join();
    }

    void TearDown() {
#ifdef _WIN32
        GTEST_SKIP() << "Skipping test because we have no custom extension built for Windows";
#endif
        handler.reset();
    }
};
std::unique_ptr<std::thread> EmbeddingsExtensionTest::t;
std::unique_ptr<std::thread> EmbeddingsExtensionTest::t1;
TEST_F(EmbeddingsExtensionTest, simplePositive) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "input": "dummyInput"
        }
    )";
    ASSERT_EQ(
        handler->dispatchToProcessor(endpoint, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(d["object"], "list");
    ASSERT_TRUE(d["data"].IsArray());
    ASSERT_EQ(d["data"].Size(), 1);
    ASSERT_EQ(d["data"][0]["object"], "embedding");
    ASSERT_TRUE(d["data"][0]["embedding"].IsArray());
    ASSERT_EQ(d["data"][0]["embedding"].Size(), EMBEDDING_OUTPUT_SIZE);
    ASSERT_EQ(d["data"][0]["index"], 0);
}

class EmbeddingsTokenizeHttpTest : public V3HttpTest {
protected:
    const std::string endpointTokenize = "/v1/tokenize";
    static std::unique_ptr<std::thread> t;

public:
    void SetUp() {
        V3HttpTest::SetUp();
        ASSERT_EQ(handler->parseRequestComponents(comp, "POST", endpointTokenize, headers), ovms::StatusCode::OK);
    }
    static void SetUpTestSuite() {
        std::string port = "9173";
        std::string configPath = getGenericFullPathForSrcTest("/ovms/src/test/embeddings/config_embeddings.json");
        SetUpSuite(port, configPath, t);
    }

    static void TearDownTestSuite() {
        TearDownSuite(t);
    }

    static void AssertTokenizationResult(const std::string& response, const std::vector<int>& expectedTokens) {
        rapidjson::Document d;
        rapidjson::ParseResult ok = d.Parse(response.c_str());
        ASSERT_EQ(ok.Code(), 0);
        ASSERT_TRUE(d.HasMember("tokens"));
        ASSERT_TRUE(d["tokens"].IsArray());
        ASSERT_EQ(d["tokens"].Size(), expectedTokens.size());
        for (size_t i = 0; i < expectedTokens.size(); ++i) {
            ASSERT_EQ(d["tokens"][(rapidjson::SizeType)i].GetInt(), expectedTokens[i]);
        }
    }

    static void AssertTokenizationResult(const std::string& response, const std::vector<std::vector<int>>& expectedTokensBatch) {
        rapidjson::Document d;
        rapidjson::ParseResult ok = d.Parse(response.c_str());
        ASSERT_EQ(ok.Code(), 0);
        ASSERT_TRUE(d.HasMember("tokens"));
        ASSERT_TRUE(d["tokens"].IsArray());
        ASSERT_EQ(d["tokens"].Size(), expectedTokensBatch.size());
        for (size_t i = 0; i < expectedTokensBatch.size(); ++i) {
            const auto& expectedTokens = expectedTokensBatch[i];
            ASSERT_TRUE(d["tokens"][(rapidjson::SizeType)i].IsArray());
            ASSERT_EQ(d["tokens"][(rapidjson::SizeType)i].Size(), expectedTokens.size());
            for (size_t j = 0; j < expectedTokens.size(); ++j) {
                ASSERT_EQ(d["tokens"][(rapidjson::SizeType)i][(rapidjson::SizeType)j].GetInt(), expectedTokens[j]);
            }
        }
    }
};

std::unique_ptr<std::thread> EmbeddingsTokenizeHttpTest::t;

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositive) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world"
        }
    )";
    std::vector<int> expectedTokens = {101, 7592, 2088, 102};
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeNegativeMissingText) {
    std::string requestBody = R"(
        {
                "model": "embeddings_ov"
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeNegativeInvalidModel) {
    std::string requestBody = R"(
        {
            "model": "non_existing_model",
            "text": "hello world"
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_DEFINITION_NAME_MISSING) << status.string();
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositiveMaxLenParam) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 3
        }
    )";
    std::vector<int> expectedTokens = {101, 7592, 102};
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeNegativeMaxLenParamAboveLimit) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 1000001
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositivePadToMaxLenParam) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 100,
            "pad_to_max_length": true
        }
    )";
    std::vector<int> expectedTokens(96, 0);
    expectedTokens.insert(expectedTokens.begin(), {101, 7592, 2088, 102});
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositivePaddingSideLeft) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 100,
            "pad_to_max_length": true,
            "padding_side": "left"
        }
    )";
    std::vector<int> expectedTokens(96, 0);
    expectedTokens.insert(expectedTokens.end(), {101, 7592, 2088, 102});
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositivePaddingSideRight) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 100,
            "pad_to_max_length": true,
            "padding_side": "right"
        }
    )";
    std::vector<int> expectedTokens(96, 0);
    expectedTokens.insert(expectedTokens.begin(), {101, 7592, 2088, 102});
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeNegativeInvalidPaddingSide) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "padding_side": "invalid_value"
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    ASSERT_EQ(status, ovms::StatusCode::MEDIAPIPE_EXECUTION_ERROR) << status.string();
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositiveAddSpecialTokensFalse) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "add_special_tokens": false
        }
    )";
    std::vector<int> expectedTokens = {7592, 2088};
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositiveMaxLengthIgnored) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": "hello world",
            "max_length": 513,
            "pad_to_max_length": true
        }
    )";
    std::vector<int> expectedTokens(509, 0);
    expectedTokens.insert(expectedTokens.begin(), {101, 7592, 2088, 102});
    ASSERT_EQ(handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizePositiveBatch) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": ["hello", "hello world", "hello hello hello world"]
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    std::vector<std::vector<int>> expectedTokens = {
        {101, 7592, 102},
        {101, 7592, 2088, 102},
        {101, 7592, 7592, 7592, 2088, 102}};
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeBatchWithPadToMaxLen) {
    std::string requestBody = R"(
        {
            "model": "embeddings_ov",
            "text": ["hello", "hello world", "hello hello hello world"],
            "max_length": 6,
            "pad_to_max_length": true
        }
    )";
    Status status = handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser);
    std::vector<std::vector<int>> expectedTokens = {
        {101, 7592, 102, 0, 0, 0},
        {101, 7592, 2088, 102, 0, 0},
        {101, 7592, 7592, 7592, 2088, 102}};
    rapidjson::Document d;
    rapidjson::ParseResult ok = d.Parse(response.c_str());
    ASSERT_EQ(ok.Code(), 0);
    ASSERT_EQ(
        handler->dispatchToProcessor(endpointTokenize, requestBody, &response, comp, responseComponents, writer, multiPartParser),
        ovms::StatusCode::OK);
    AssertTokenizationResult(response, expectedTokens);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeEmptyNestedArray) {
    assertTokenizeWithInvalidTextReturnsError(handler.get(), "embeddings_ov", "[[]]", response, comp, responseComponents, writer, multiPartParser);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeMultipleEmptyNestedArrays) {
    assertTokenizeWithInvalidTextReturnsError(handler.get(), "embeddings_ov", "[[], [], []]", response, comp, responseComponents, writer, multiPartParser);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeMultipleEmptyNestedArraysAndOneNonEmpty) {
    assertTokenizeWithInvalidTextReturnsError(handler.get(), "embeddings_ov", R"([[], ["hello world"], []])", response, comp, responseComponents, writer, multiPartParser);
}

TEST_F(EmbeddingsTokenizeHttpTest, tokenizeEmptyWithArrayMultipleLevelsOfNesting) {
    assertTokenizeWithInvalidTextReturnsError(handler.get(), "embeddings_ov", "[[[[[]]]]]", response, comp, responseComponents, writer, multiPartParser);
}
