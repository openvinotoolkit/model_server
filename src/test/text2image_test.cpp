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
#include <filesystem>
#include <fstream>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "mediapipe/framework/port/parse_text_proto.h"

#include "../rest_parser.hpp"
#include "../http_payload.hpp"
#pragma warning(push)
#pragma warning(disable : 6001)
#include "absl/strings/escaping.h"
#pragma warning(pop)
#include "test_models.hpp"
#include "platform_utils.hpp"

#include "src/image_gen/imagegenutils.hpp"
#include "src/image_gen/imagegen_init.hpp"
#include "src/image_utils/image_conversion.hpp"
#include "src/config.hpp"
#include "src/logging.hpp"
#include "src/status.hpp"
#pragma warning(push)
#pragma warning(disable : 6262 6386 6385)
#include "stb_image.h"  // NOLINT
#pragma warning(pop)

using ovms::prepareImageGenPipelineArgs;
using ovms::resolution_t;

using ::testing::_;
using ::testing::Return;

class MockedMultiPartParser final : public ovms::MultiPartParser {
public:
    MOCK_METHOD(bool, parse, (), (override));
    MOCK_METHOD(bool, hasParseError, (), (const, override));
    MOCK_METHOD(std::vector<std::string>, getArrayFieldByName, (const std::string& name), (const, override));
    MOCK_METHOD(std::string, getFieldByName, (const std::string& name), (const, override));
    MOCK_METHOD(std::string_view, getFileContentByFieldName, (const std::string& name), (const, override));
    MOCK_METHOD(std::vector<std::string_view>, getFilesArrayByFieldName, (const std::string& name), (const, override));
    MOCK_METHOD(std::set<std::string>, getAllFieldNames, (), (const, override));
};

// clang-format off
ovms::ImageGenPipelineArgs DEFAULTIMAGE_GEN_ARGS{
    std::string("/ovms/src/test/dummy"),
    {},
    ov::AnyMap(),
    {4096, 4096},  // maxResolution
    std::nullopt,  // defaultResolution
    std::nullopt,  // nativeResolution
    std::nullopt,  // seed
    10,  // maxNumImagesPerPrompt
    10,  // defaultNumInferenceSteps
    10,  // maxNumInferenceSteps
    std::nullopt};  // staticReshapeSettings

TEST(Text2ImageTest, testGetDimensions) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"size":"512x513"})");
    MockedMultiPartParser multipartParser;

    // /create JSON
    auto dimensions = ovms::getDimensions(*payload.parsedJson);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions)));
    auto dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_TRUE(dimsOpt.has_value());
    auto dims = dimsOpt.value();
    EXPECT_EQ(dims.first, 512);
    EXPECT_EQ(dims.second, 513);

    // /edit Multipart
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return("512x513"));
    dimensions = ovms::getDimensions(multipartParser);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions)));
    dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_TRUE(dimsOpt.has_value());
    dims = dimsOpt.value();
    EXPECT_EQ(dims.first, 512);
    EXPECT_EQ(dims.second, 513);

    // /create JSON
    payload.parsedJson->Parse(R"({"size":"auto"})");
    dimensions = ovms::getDimensions(*payload.parsedJson);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions))) << std::get<absl::Status>(dimensions).message();
    dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_FALSE(dimsOpt.has_value());

    // /edit Multipart
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return("auto"));
    dimensions = ovms::getDimensions(multipartParser);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions)));
    dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_FALSE(dimsOpt.has_value());

    // /create JSON
    payload.parsedJson->Parse(R"({"other_field":"auto"})");
    dimensions = ovms::getDimensions(*payload.parsedJson);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions)));
    dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_FALSE(dimsOpt.has_value());

    // /edit Multipart
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return(""));
    ON_CALL(multipartParser, getFieldByName("other_field")).WillByDefault(Return("auto"));
    dimensions = ovms::getDimensions(multipartParser);
    ASSERT_TRUE((std::holds_alternative<std::optional<resolution_t>>(dimensions)));
    dimsOpt = std::get<std::optional<resolution_t>>(dimensions);
    ASSERT_FALSE(dimsOpt.has_value());
}
void testNegativeDimensions(const std::string& dims) {
    // /create JSON
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(dims.c_str());
    auto dimensions = ovms::getDimensions(*payload.parsedJson);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(dimensions)) << dims;
    EXPECT_EQ(std::get<absl::Status>(dimensions).code(), absl::StatusCode::kInvalidArgument) << dims;

    // /edit Multipart
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return(payload.parsedJson->GetObject()["size"].GetString()));
    dimensions = ovms::getDimensions(multipartParser);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(dimensions)) << dims;
    EXPECT_EQ(std::get<absl::Status>(dimensions).code(), absl::StatusCode::kInvalidArgument) << dims;
}

void testMaxResolutionExceeded(std::optional<std::pair<unsigned int, unsigned int>> maxRes, const std::string& dims) {
    // /create JSON
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(dims.c_str());
    ovms::ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.maxResolution = maxRes.value_or(args.maxResolution);
    std::variant<absl::Status, ov::AnyMap> requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args, true);

    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions)) << dims;

    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument) << dims;
}

void testMaxResolutionNotExceeded(std::optional<std::pair<unsigned int, unsigned int>> maxRes, const std::string& dims) {
    // /create JSON
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(dims.c_str());
    ovms::ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.maxResolution = maxRes.value_or(args.maxResolution);
    std::variant<absl::Status, ov::AnyMap> requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args, true);

    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions)) << dims;
}

TEST(Text2ImageTest, testMaxResolutionExceeded) {
    testMaxResolutionExceeded(std::make_optional(std::make_pair(500, 500)), R"({"size":"1000x1000"})");
    testMaxResolutionExceeded(std::make_optional(std::make_pair(500, 500)), R"({"size":"400x1000"})");
    testMaxResolutionExceeded(std::make_optional(std::make_pair(500, 500)), R"({"size":"1000x400"})");
    testMaxResolutionExceeded(std::nullopt, R"({"size":"5000x5000"})");
}

TEST(Text2ImageTest, testMaxResolutionNotExceeded) {
    testMaxResolutionNotExceeded(std::nullopt, R"({"size":"1000x1000"})");
    testMaxResolutionNotExceeded(std::make_optional(std::make_pair(2000, 2000)), R"({"size":"1000x500"})");
    testMaxResolutionNotExceeded(std::make_optional(std::make_pair(2000, 2000)), R"({"size":"500x1000"})");
    testMaxResolutionNotExceeded(std::make_optional(std::make_pair(2000, 2000)), R"({"size":"1000x1000"})");
}


TEST(Text2ImageTest, testGetDimensionsNegativeImproperFormat) {
    testNegativeDimensions(R"({"size":"51:512"})");
    testNegativeDimensions(R"({"size":"512_51x"})");
    testNegativeDimensions(R"({"size":"51x512x"})");
    testNegativeDimensions(R"({"size":"-51x52"})");
    testNegativeDimensions(R"({"size":"51x-52"})");
    testNegativeDimensions(R"({"size":"0x52"})");
    testNegativeDimensions(R"({"size":"51x0"})");
    testNegativeDimensions(R"({"size":"abcx512"})");
    testNegativeDimensions(R"({"size":"5151xabc"})");
    testNegativeDimensions(R"({"size":"5151x"})");
    testNegativeDimensions(R"({"size":"x5151"})");
    // max int64_t 9223372036854775807
    // min int64_t -9223372036854775808
    testNegativeDimensions(R"({"size":"9223372036854775808x1"})");
    testNegativeDimensions(R"({"size":"1x9223372036854775808"})");
    SPDLOG_DEBUG("Maximum int64_t value: {}", std::numeric_limits<int64_t>::max());
    SPDLOG_DEBUG("Minimum int64_t value: {}", std::numeric_limits<int64_t>::min());
}
TEST(Text2ImageTest, testGetStringFromPayload) {
    // /create JSON
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"some_field":"test val"})");
    auto fieldVal = ovms::getStringFromPayload(*payload.parsedJson, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<std::string>>(fieldVal));
    auto optionalString = std::get<std::optional<std::string>>(fieldVal);
    ASSERT_TRUE(optionalString.has_value());
    EXPECT_EQ(optionalString.value(), "test val");
    EXPECT_EQ(std::nullopt, std::get<std::optional<std::string>>(ovms::getStringFromPayload(*payload.parsedJson, "nonexistent_field")));

    // /edit Multipart
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("some_field")).WillByDefault(Return("test val"));
    fieldVal = ovms::getStringFromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<std::string>>(fieldVal));
    optionalString = std::get<std::optional<std::string>>(fieldVal);
    ASSERT_TRUE(optionalString.has_value());
    EXPECT_EQ(optionalString.value(), "test val");
    EXPECT_EQ(std::nullopt, std::get<std::optional<std::string>>(ovms::getStringFromPayload(multipartParser, "nonexistent_field")));
}
TEST(Text2ImageTest, testGetFileFromPayload) {
    // /edit Multipart
    MockedMultiPartParser multipartParser;
    std::string val{"test val"};
    ON_CALL(multipartParser, getFileContentByFieldName("some_field")).WillByDefault(Return(std::string_view(val)));
    auto fieldVal = ovms::getFileFromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<std::string_view>>(fieldVal));
    auto optionalStringView = std::get<std::optional<std::string_view>>(fieldVal);
    ASSERT_TRUE(optionalStringView.has_value());
    EXPECT_EQ(optionalStringView.value(), "test val");
    EXPECT_EQ(std::nullopt, std::get<std::optional<std::string_view>>(ovms::getFileFromPayload(multipartParser, "nonexistent_field")));
}
void testNegativeString(const std::string& key, const std::string& content) {
    // /create JSON
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(content.c_str());
    auto fieldVal = ovms::getStringFromPayload(*payload.parsedJson, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal));
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument);
}
TEST(Text2ImageTest, testGetStringFromPayloadNegative) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    std::variant<absl::Status, std::string> field;
    testNegativeString("prompt", R"({"prompt":123})");
    testNegativeString("prompt", R"({"prompt":true})");
    testNegativeString("prompt", R"({"prompt":null})");
    testNegativeString("prompt", R"({"prompt":123.45})");
    testNegativeString("prompt", R"({"prompt":[1,2,3]})");
    testNegativeString("prompt", R"({"prompt":{}})");
    testNegativeString("prompt", R"({"prompt":{"a":1}})");

    // /edit Multipart
    // There is no way to fail from this operation
}
TEST(Text2ImageTest, testGetInt64FromPayload) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"some_field":1234567890123})");
    // /create JSON
    auto fieldVal = ovms::getInt64FromPayload(*payload.parsedJson, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int64_t>>(fieldVal));
    auto optionalInt64 = std::get<std::optional<int64_t>>(fieldVal);
    ASSERT_TRUE(optionalInt64.has_value());
    EXPECT_EQ(optionalInt64.value(), 1234567890123);
    EXPECT_EQ(std::nullopt, std::get<std::optional<int64_t>>(ovms::getInt64FromPayload(*payload.parsedJson, "nonexistent_field")));

    payload.parsedJson->Parse(R"({"some_field":-1234567890123})");
    fieldVal = ovms::getInt64FromPayload(*payload.parsedJson, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int64_t>>(fieldVal));
    optionalInt64 = std::get<std::optional<int64_t>>(fieldVal);
    ASSERT_TRUE(optionalInt64.has_value());
    EXPECT_EQ(optionalInt64.value(), -1234567890123);

    // /edit Multipart
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("some_field")).WillByDefault(Return("1234567890123"));
    ON_CALL(multipartParser, getFieldByName("nonexistent_field")).WillByDefault(Return(""));
    fieldVal = ovms::getInt64FromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int64_t>>(fieldVal));
    optionalInt64 = std::get<std::optional<int64_t>>(fieldVal);
    ASSERT_TRUE(optionalInt64.has_value());
    EXPECT_EQ(optionalInt64.value(), 1234567890123);
    EXPECT_EQ(std::nullopt, std::get<std::optional<int64_t>>(ovms::getInt64FromPayload(multipartParser, "nonexistent_field")));

    ON_CALL(multipartParser, getFieldByName("some_field")).WillByDefault(Return("-1234567890123"));
    fieldVal = ovms::getInt64FromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int64_t>>(fieldVal));
    optionalInt64 = std::get<std::optional<int64_t>>(fieldVal);
    ASSERT_TRUE(optionalInt64.has_value());
    EXPECT_EQ(optionalInt64.value(), -1234567890123);
    EXPECT_EQ(std::nullopt, std::get<std::optional<int64_t>>(ovms::getInt64FromPayload(multipartParser, "nonexistent_field")));
}
// TODO need to write for nonexistent fields for all functions
void testNegativeInt64(const std::string& key, const std::string& content) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(content.c_str());
    auto fieldVal = ovms::getInt64FromPayload(*payload.parsedJson, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
void testNegativeInt64MultiPart(const std::string& key, const std::string& content) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName(key)).WillByDefault(Return(content));
    auto fieldVal = ovms::getInt64FromPayload(multipartParser, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
TEST(Text2ImageTest, testGetInt64FromPayloadNegative) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    std::variant<absl::Status, int64_t> field;
    // /create JSON
    testNegativeInt64("some_field", R"({"some_field":"123"})");
    testNegativeInt64("some_field", R"({"some_field":true})");
    testNegativeInt64("some_field", R"({"some_field":null})");
    testNegativeInt64("some_field", R"({"some_field":123.45})");
    testNegativeInt64("some_field", R"({"some_field":[1,2,3]})");
    testNegativeInt64("some_field", R"({"some_field":{}})");
    testNegativeInt64("some_field", R"({"some_field":{"a":1}})");
    testNegativeInt64("some_field", R"({"some_field":123456789012345678901234567890})");
    testNegativeInt64("some_field", R"({"some_field":-123456789012345678901234567890})");

    // /edit multipart
    testNegativeInt64MultiPart("some_field", "    123 ");
    testNegativeInt64MultiPart("some_field", "123.5");
    testNegativeInt64MultiPart("some_field", "true");
    testNegativeInt64MultiPart("some_field", "null");
    testNegativeInt64MultiPart("some_field", "[1,2,3]");
    testNegativeInt64MultiPart("some_field", "{}");
    testNegativeInt64MultiPart("some_field", "{\"a\":1}");
    testNegativeInt64MultiPart("some_field", "123456789012345678901234567890");
    testNegativeInt64MultiPart("some_field", "-123456789012345678901234567890");
}
TEST(Text2ImageTest, testGetIntFromPayload) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"some_field":123})");
    // /create JSON
    auto fieldVal = ovms::getIntFromPayload(*payload.parsedJson, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int>>(fieldVal));
    EXPECT_EQ(std::get<std::optional<int>>(fieldVal).value(), 123);
    EXPECT_EQ(std::nullopt, std::get<std::optional<int>>(ovms::getIntFromPayload(*payload.parsedJson, "nonexistent_field")));

    // /edit Multipart
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("some_field")).WillByDefault(Return("123"));
    fieldVal = ovms::getIntFromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<int>>(fieldVal));
    EXPECT_EQ(std::get<std::optional<int>>(fieldVal).value(), 123);
    EXPECT_EQ(std::nullopt, std::get<std::optional<int>>(ovms::getIntFromPayload(multipartParser, "nonexistent_field")));
}
void testNegativeInt(const std::string& key, const std::string& content) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(content.c_str());
    auto fieldVal = ovms::getIntFromPayload(*payload.parsedJson, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
void testNegativeIntMultiPart(const std::string& key, const std::string& content) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName(key)).WillByDefault(Return(content));
    auto fieldVal = ovms::getIntFromPayload(multipartParser, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
TEST(Text2ImageTest, testGetIntFromPayloadNegative) {
    testNegativeInt("some_field", R"({"some_field":"123"})");
    testNegativeInt("some_field", R"({"some_field":true})");
    testNegativeInt("some_field", R"({"some_field":null})");
    testNegativeInt("some_field", R"({"some_field":123.45})");
    testNegativeInt("some_field", R"({"some_field":[1,2,3]})");
    testNegativeInt("some_field", R"({"some_field":{}})");
    testNegativeInt("some_field", R"({"some_field":{"a":1}})");
    testNegativeInt("some_field", R"({"some_field":123456789012345678901234567890})");
    testNegativeInt("some_field", R"({"some_field":-123456789012345678901234567890})");

    testNegativeIntMultiPart("some_field", "    123 ");
    testNegativeIntMultiPart("some_field", "123.5");
    testNegativeIntMultiPart("some_field", "true");
    testNegativeIntMultiPart("some_field", "null");
    testNegativeIntMultiPart("some_field", "[1,2,3]");
    testNegativeIntMultiPart("some_field", "{}");
    testNegativeIntMultiPart("some_field", "{\"a\":1}");
    testNegativeIntMultiPart("some_field", "123456789012345678901234567890");
    testNegativeIntMultiPart("some_field", "-123456789012345678901234567890");
}
TEST(Text2ImageTest, testGetFloatFromPayload) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"some_field":123.45})");
    // /create JSON
    auto fieldVal = ovms::getFloatFromPayload(*payload.parsedJson, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<float>>(fieldVal));
    auto optionalFloat = std::get<std::optional<float>>(fieldVal);
    ASSERT_TRUE(optionalFloat.has_value());
    EXPECT_NEAR(std::get<std::optional<float>>(fieldVal).value(), 123.45, 0.0001);
    EXPECT_EQ(std::nullopt, std::get<std::optional<float>>(ovms::getFloatFromPayload(*payload.parsedJson, "nonexistent_field")));
    // /edit Multipart
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("some_field")).WillByDefault(Return("123.45"));
    fieldVal = ovms::getFloatFromPayload(multipartParser, "some_field");
    ASSERT_TRUE(std::holds_alternative<std::optional<float>>(fieldVal));
    optionalFloat = std::get<std::optional<float>>(fieldVal);
    ASSERT_TRUE(optionalFloat.has_value());
    EXPECT_NEAR(optionalFloat.value(), 123.45, 0.0001);
    EXPECT_EQ(std::nullopt, std::get<std::optional<float>>(ovms::getFloatFromPayload(multipartParser, "nonexistent_field")));
}
void testNegativeFloat(const std::string& key, const std::string& content) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(content.c_str());
    auto fieldVal = ovms::getFloatFromPayload(*payload.parsedJson, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
void testNegativeFloatMultiPart(const std::string& key, const std::string& content) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName(key)).WillByDefault(Return(content));
    auto fieldVal = ovms::getFloatFromPayload(multipartParser, key);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(fieldVal)) << content;
    EXPECT_EQ(std::get<absl::Status>(fieldVal).code(), absl::StatusCode::kInvalidArgument) << content;
}
TEST(Text2ImageTest, testGetFloatFromPayloadNegative) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    std::variant<absl::Status, float> field;
    testNegativeFloat("some_field", R"({"some_field":"123"})");
    testNegativeFloat("some_field", R"({"some_field":true})");
    testNegativeFloat("some_field", R"({"some_field":null})");
    testNegativeFloat("some_field", R"({"some_field":123})");
    testNegativeFloat("some_field", R"({"some_field":[1,2,3]})");
    testNegativeFloat("some_field", R"({"some_field":{}})");
    testNegativeFloat("some_field", R"({"some_field":{"a":1}})");
    testNegativeFloat("some_field", R"({"some_field":3.40282347e+39})");
    testNegativeFloat("some_field", R"({"some_field":-1.70141173e+39})");

    testNegativeFloatMultiPart("some_field", "    123.45 ");
    testNegativeFloatMultiPart("some_field", "123.45.67");
    testNegativeFloatMultiPart("some_field", "true");
    testNegativeFloatMultiPart("some_field", "null");
    testNegativeFloatMultiPart("some_field", "[1,2,3]");
    testNegativeFloatMultiPart("some_field", "{}");
    testNegativeFloatMultiPart("some_field", "{\"a\":1}");
    testNegativeFloatMultiPart("some_field", "3.40282347e+39");
    testNegativeFloatMultiPart("some_field", "-1.70141173e+39");
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsAllHandledOpenAIFields) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "n": 4,
        "model":"test model"
    })");
    /*
        "background": "test background",
        "moderation": "test moderation",
        "output_compression": "test output compression",
        "output_format": "test output format",
        "quality": "test quality",
        "style": "test style"        
    */
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.size(), 4);
    for (auto& [key, value] : options) {
        SPDLOG_DEBUG("key: {}, value: {}", key, value.as<std::string>());
    }
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
    EXPECT_EQ(options.at("height").as<int64_t>(), 1024);
    EXPECT_EQ(options.at("num_images_per_prompt").as<int>(), 4);
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsNumInferenceSteps0) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "n": 4,
        "model":"test model",
        "num_inference_steps": 0
    })");

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    auto& err = std::get<absl::Status>(requestOptions);
    EXPECT_EQ(err.message(), "num_inference_steps must be higher than 0");
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsWidth0) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "n": 4,
        "model":"test model",
        "width": 0,
        "height": 512
    })");

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    auto& err = std::get<absl::Status>(requestOptions);

    EXPECT_THAT(err.message(), ::testing::HasSubstr("width must be higher than 0"));
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsHeight0) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "n": 4,
        "model":"test model",
        "width": 512,
        "height": 0
    })");

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    auto& err = std::get<absl::Status>(requestOptions);
    EXPECT_THAT(err.message(), ::testing::HasSubstr("height must be higher than 0"));
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsHeightAbove32BitRangeIsRejected) {
    // 4294967396 is 2^32 + 100 and 4294967296 is 2^32. Narrowed to int they would read as 100 and 0.
    for (const std::string height : {"4294967396", "4294967296"}) {
        ovms::HttpPayload payload;
        payload.parsedJson = std::make_shared<rapidjson::Document>();
        payload.parsedJson->Parse((R"({
            "prompt": "test prompt",
            "n": 1,
            "model":"test model",
            "width": 512,
            "height": )" + height + "}")
                                      .c_str());
        ASSERT_FALSE(payload.parsedJson->HasParseError());

        auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
        ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions)) << height;
        EXPECT_EQ(std::get<absl::Status>(requestOptions).message(), "requested height " + height + " exceeds maxResolution height: 4096");
    }
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsNumInferenceStepsAbove32BitRangeIsRejected) {
    // 4294967306 is 2^32 + 10 and 4294967296 is 2^32. Narrowed to int they would read as 10 and 0.
    ovms::ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.maxNumInferenceSteps = 50;
    for (const std::string steps : {"4294967306", "4294967296"}) {
        ovms::HttpPayload payload;
        payload.parsedJson = std::make_shared<rapidjson::Document>();
        payload.parsedJson->Parse((R"({
            "prompt": "test prompt",
            "n": 1,
            "model":"test model",
            "num_inference_steps": )" + steps + "}")
                                      .c_str());
        ASSERT_FALSE(payload.parsedJson->HasParseError());

        auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
        ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions)) << steps;
        EXPECT_EQ(std::get<absl::Status>(requestOptions).message(), "num_inference_steps is greater than maxNumInferenceSteps: 50");
    }
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsN0) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "n": 0,
        "model":"test model"
    })");

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    auto& err = std::get<absl::Status>(requestOptions);
    EXPECT_EQ(err.message(), "num_images_per_prompt/n must be higher than 0");
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsNumImagesPerPrompt0) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    // write request with prompt, size 512x1024, n=4 model=test_model
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "num_images_per_prompt": 0,
        "model":"test model"
    })");

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    auto& err = std::get<absl::Status>(requestOptions);
    EXPECT_EQ(err.message(), "num_images_per_prompt/n must be higher than 0");
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsAllHandledGenAIFields) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "prompt_2": "test prompt 2",
        "prompt_3": "test prompt 3",
        "negative_prompt": "test negative prompt",
        "negative_prompt_2": "test negative prompt 2",
        "negative_prompt_3": "test negative prompt 3",
        "rng_seed": 123456789,
        "guidance_scale": 7.5,
        "width": 512,
        "height": 1024,
        "num_images_per_prompt": 4,
        "num_inference_steps": 7,
        "max_sequence_length": 256,
        "strength": 0.75,
        "response_format": "b64_json"
    })");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& options = std::get<ov::AnyMap>(requestOptions);
    ASSERT_EQ(options.size(), 13);
    for (auto& [key, value] : options) {
        SPDLOG_DEBUG("key: {}, value: {}", key, value.as<std::string>());
    }
    EXPECT_EQ(options.at("prompt_2").as<std::string>(), "test prompt 2");
    EXPECT_EQ(options.at("prompt_3").as<std::string>(), "test prompt 3");
    EXPECT_EQ(options.at("negative_prompt").as<std::string>(), "test negative prompt");

    EXPECT_EQ(options.at("negative_prompt_2").as<std::string>(), "test negative prompt 2");
    EXPECT_EQ(options.at("negative_prompt_3").as<std::string>(), "test negative prompt 3");
    EXPECT_EQ(options.at("rng_seed").as<size_t>(), 123456789);
    EXPECT_EQ(options.at("guidance_scale").as<float>(), 7.5);
    EXPECT_EQ(options.at("strength").as<float>(), 0.75);
    EXPECT_EQ(options.at("max_sequence_length").as<int>(), 256);
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
    EXPECT_EQ(options.at("height").as<int64_t>(), 1024);
    EXPECT_EQ(options.at("num_images_per_prompt"), 4);
    EXPECT_EQ(options.at("num_inference_steps").as<size_t>(), 7);
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsNegativeSizeAndWidthHeightTogether) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "width": 512,
        "height": 1024
    })");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "height": 1024
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "512x1024",
        "width": 512
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsNegativeNAndNumImagesPerPromptTogether) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "n": 4,
        "num_images_per_prompt": 4
    })");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}
TEST(Text2ImageTest, getImageGenerationRequestOptionsDefaultSizeBehavior) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "size": "auto"
    })");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.size(), 1);
    // size nor width/height not specified
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    EXPECT_EQ(options.size(), 1);
    auto imageGenArgsWithAdminSetDefaultResolution = DEFAULTIMAGE_GEN_ARGS;
    imageGenArgsWithAdminSetDefaultResolution.defaultResolution = std::make_pair(512, 256);
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, imageGenArgsWithAdminSetDefaultResolution);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
    })");
    EXPECT_EQ(options.size(), 3);
    EXPECT_EQ(options.at("height").as<int64_t>(), 256);
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsUsesNativeResolutionWhenSizeIsMissing) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"prompt":"test prompt","size":"auto"})");
    auto args = DEFAULTIMAGE_GEN_ARGS;
    args.nativeResolution = std::make_pair(1024, 768);

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.at("width").as<int64_t>(), 1024);
    EXPECT_EQ(options.at("height").as<int64_t>(), 768);

    payload.parsedJson->Parse(R"({"prompt":"test prompt"})");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& optionsWithoutSize = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(optionsWithoutSize.at("width").as<int64_t>(), 1024);
    EXPECT_EQ(optionsWithoutSize.at("height").as<int64_t>(), 768);
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsRejectsNativeResolutionAboveMax) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"prompt":"test prompt","size":"auto"})");
    auto args = DEFAULTIMAGE_GEN_ARGS;
    args.maxResolution = {64, 64};
    args.nativeResolution = std::make_pair(128, 64);

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("width 128 exceeds maxResolution"));
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsRejectsNativeResolutionAboveMaxWhenSizeIsMissing) {
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"prompt":"test prompt"})");
    auto args = DEFAULTIMAGE_GEN_ARGS;
    args.maxResolution = {64, 64};
    args.nativeResolution = std::make_pair(128, 64);

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("width 128 exceeds maxResolution"));
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsRejectedFields) {
    // OpenAI fields background, mask, quality, response_format, user
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();

    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "image": "base64_image",
        "n": 4,
        "size": "512x1024",
        "background": "test background"
    })");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "image": "base64_image",
        "n": 4,
        "size": "512x1024",
        "mask": "test mask"
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "image": "base64_image",
        "n": 4,
        "size": "512x1024",
        "quality": "test quality"
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "image": "base64_image",
        "n": 4,
        "response_format": "test response format",
        "size": "512x1024"
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    payload.parsedJson->Parse(R"({
        "prompt": "test prompt",
        "image": "base64_image",
        "n": 4,
        "size": "512x1024",
        "user": "test user"
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    // undeclared field "nonexistend_field" : 5
    payload.parsedJson->Parse(R"({
            "prompt": "test prompt",
            "image": "base64_image",
            "n": 4,
            "size": "512x1024",
            "nonexistend_field": 5
    })");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));
}

TEST(Image2ImageTest, getImageEditGenerationRequestOptionsAllHandledOpenAIFields) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("image")).WillByDefault(Return("base64_image"));
    ON_CALL(multipartParser, getFieldByName("n")).WillByDefault(Return("4"));
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return("512x1024"));
    ON_CALL(multipartParser, getFieldByName("model")).WillByDefault(Return("test model"));
    ON_CALL(multipartParser, getFieldByName("response_format")).WillByDefault(Return("b64_json"));
    /*
        "background": "transparent",
        "mask": "base64_mask",
        "quality": "high",
        "user"
    */
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions)) << std::get<absl::Status>(requestOptions).message();
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.size(), 4);
    for (auto& [key, value] : options) {
        SPDLOG_DEBUG("key: {}, value: {}", key, value.as<std::string>());
    }
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
    EXPECT_EQ(options.at("height").as<int64_t>(), 1024);
    EXPECT_EQ(options.at("num_images_per_prompt").as<int>(), 4);
}
TEST(Image2ImageTest, getImageEditRequestOptionsAllHandledGenAIFields) {
    // ovms::HttpPayload payload;
    // payload.parsedJson = std::make_shared<rapidjson::Document>();
    // payload.parsedJson->Parse(R"({
    //     "prompt": "test prompt",
    //     "prompt_2": "test prompt 2",
    //     "prompt_3": "test prompt 3",
    //     "negative_prompt": "test negative prompt",
    //     "negative_prompt_2": "test negative prompt 2",
    //     "negative_prompt_3": "test negative prompt 3",
    //     "rng_seed": 123456789,
    //     "guidance_scale": 7.5,
    //     "width": 512,
    //     "height": 1024,
    //     "num_images_per_prompt": 4,
    //     "num_inference_steps": 7,
    //     "max_sequence_length": 256,
    //     "strength": 0.75,
    //     "response_format": "b64_json"
    // })");
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("prompt_2")).WillByDefault(Return("test prompt 2"));
    ON_CALL(multipartParser, getFieldByName("prompt_3")).WillByDefault(Return("test prompt 3"));
    ON_CALL(multipartParser, getFieldByName("negative_prompt")).WillByDefault(Return("test negative prompt"));
    ON_CALL(multipartParser, getFieldByName("negative_prompt_2")).WillByDefault(Return("test negative prompt 2"));
    ON_CALL(multipartParser, getFieldByName("negative_prompt_3")).WillByDefault(Return("test negative prompt 3"));
    ON_CALL(multipartParser, getFieldByName("rng_seed")).WillByDefault(Return("123456789"));
    ON_CALL(multipartParser, getFieldByName("guidance_scale")).WillByDefault(Return("7.5"));
    ON_CALL(multipartParser, getFieldByName("width")).WillByDefault(Return("512"));
    ON_CALL(multipartParser, getFieldByName("height")).WillByDefault(Return("1024"));
    ON_CALL(multipartParser, getFieldByName("num_images_per_prompt")).WillByDefault(Return("4"));
    ON_CALL(multipartParser, getFieldByName("num_inference_steps")).WillByDefault(Return("7"));
    ON_CALL(multipartParser, getFieldByName("max_sequence_length")).WillByDefault(Return("256"));
    ON_CALL(multipartParser, getFieldByName("strength")).WillByDefault(Return("0.75"));
    ON_CALL(multipartParser, getFieldByName("response_format")).WillByDefault(Return("b64_json"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
    auto& options = std::get<ov::AnyMap>(requestOptions);
    ASSERT_EQ(options.size(), 13);
    for (auto& [key, value] : options) {
        SPDLOG_DEBUG("key: {}, value: {}", key, value.as<std::string>());
    }
    EXPECT_EQ(options.at("prompt_2").as<std::string>(), "test prompt 2");
    EXPECT_EQ(options.at("prompt_3").as<std::string>(), "test prompt 3");
    EXPECT_EQ(options.at("negative_prompt").as<std::string>(), "test negative prompt");

    EXPECT_EQ(options.at("negative_prompt_2").as<std::string>(), "test negative prompt 2");
    EXPECT_EQ(options.at("negative_prompt_3").as<std::string>(), "test negative prompt 3");
    EXPECT_EQ(options.at("rng_seed").as<size_t>(), 123456789);
    EXPECT_EQ(options.at("guidance_scale").as<float>(), 7.5);
    EXPECT_EQ(options.at("strength").as<float>(), 0.75);
    EXPECT_EQ(options.at("max_sequence_length").as<int>(), 256);
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
    EXPECT_EQ(options.at("height").as<int64_t>(), 1024);
    EXPECT_EQ(options.at("num_images_per_prompt"), 4);
    EXPECT_EQ(options.at("num_inference_steps").as<size_t>(), 7);
}

TEST(Image2ImageTest, getImageEditRequestOptionsRejectedFields) {
    // OpenAI fields background, quality, user
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));

    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "background"}));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "quality"}));
    requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));

    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "user"}));
    requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_FALSE(std::holds_alternative<ov::AnyMap>(requestOptions));
}

TEST(Image2ImageTest, getImageEditRequestOptionsMaskAccepted) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "mask"}));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions));
}

TEST(Image2ImageTest, getImageEditRequestOptionsUnknownFieldRejected) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "nonexistent_field"}));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("nonexistent_field"));
}

TEST(Image2ImageTest, getImageEditRequestOptionsAllExplicitlyRejectedOpenAIFields) {
    for (const auto& field : {"background", "moderation", "output_compression", "output_format", "quality", "style"}) {
        MockedMultiPartParser multipartParser;
        ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
        ON_CALL(multipartParser, getFieldByName(field)).WillByDefault(Return("some_value"));
        auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
        ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions)) << "Expected rejection for field: " << field;
        EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
        EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr(field));
    }
}

TEST(Image2ImageTest, getImageEditRequestOptionsUnsupportedResponseFormat) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("response_format")).WillByDefault(Return("url"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("response_format"));
}

TEST(Image2ImageTest, getImageEditRequestOptionsAllAcceptedFieldsPassValidation) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("prompt_2")).WillByDefault(Return("prompt 2"));
    ON_CALL(multipartParser, getFieldByName("size")).WillByDefault(Return("512x1024"));
    ON_CALL(multipartParser, getFieldByName("n")).WillByDefault(Return("2"));
    ON_CALL(multipartParser, getFieldByName("response_format")).WillByDefault(Return("b64_json"));
    ON_CALL(multipartParser, getFieldByName("model")).WillByDefault(Return("test_model"));
    ON_CALL(multipartParser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{
        "prompt", "prompt_2", "prompt_3",
        "image", "mask",
        "negative_prompt", "negative_prompt_2", "negative_prompt_3",
        "size", "height", "width",
        "n", "num_images_per_prompt",
        "response_format",
        "num_inference_steps", "rng_seed", "strength", "guidance_scale", "max_sequence_length", "model"}));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions)) << std::get<absl::Status>(requestOptions).message();
}

TEST(Image2ImageTest, getImageEditRequestOptionsDefaultSizeBehavior) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    // no size, width, or height set — default resolution should be applied
    auto argsWithDefaults = DEFAULTIMAGE_GEN_ARGS;
    argsWithDefaults.defaultResolution = std::make_pair(512, 256);
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, argsWithDefaults);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(requestOptions)) << std::get<absl::Status>(requestOptions).message();
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.at("width").as<int64_t>(), 512);
    EXPECT_EQ(options.at("height").as<int64_t>(), 256);
}

TEST(Image2ImageTest, getImageEditRequestOptionsZeroWidth) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("width")).WillByDefault(Return("0"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Image2ImageTest, getImageEditRequestOptionsZeroHeight) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("height")).WillByDefault(Return("0"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Image2ImageTest, getImageEditRequestOptionsZeroN) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("n")).WillByDefault(Return("0"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Image2ImageTest, getImageEditRequestOptionsZeroNumInferenceSteps) {
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("num_inference_steps")).WillByDefault(Return("0"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, DEFAULTIMAGE_GEN_ARGS);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Image2ImageTest, getImageEditRequestOptionsNumInferenceStepsAbove32BitRangeIsRejected) {
    ovms::ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.maxNumInferenceSteps = 50;
    MockedMultiPartParser multipartParser;
    ON_CALL(multipartParser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(multipartParser, getFieldByName("num_inference_steps")).WillByDefault(Return("4294967306"));
    auto requestOptions = ovms::getImageEditRequestOptions(multipartParser, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_EQ(std::get<absl::Status>(requestOptions).message(), "num_inference_steps is greater than maxNumInferenceSteps: 50");
}

using mediapipe::CalculatorGraphConfig;
using ovms::ImageGenPipelineArgs;
TEST(ImageGenCalculatorOptionsTest, PositiveAllfields) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    <<  dummyLocation;
    oss << R"(")";
    oss << R"pb(
            device: "GPU",
            plugin_config: "{\"NUM_STREAMS\": 2}",
            max_resolution: "512x256",
            default_resolution: "256x256",
            max_num_images_per_prompt: 4,
            default_num_inference_steps: 10,
            max_num_inference_steps: 50,
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.modelsPath, dummyLocation);
    ASSERT_EQ(imageGenArgs.device.size(), 1);
    ASSERT_EQ(imageGenArgs.device[0], "GPU");
    ASSERT_EQ(imageGenArgs.pluginConfig.size(), 1);
    ASSERT_EQ(imageGenArgs.pluginConfig["NUM_STREAMS"].as<int>(), 2);
    ASSERT_EQ(imageGenArgs.maxResolution, resolution_t(512, 256));
    ASSERT_TRUE(imageGenArgs.defaultResolution.has_value());
    ASSERT_EQ(imageGenArgs.defaultResolution.value(), resolution_t(256, 256));
    ASSERT_EQ(imageGenArgs.maxNumImagesPerPrompt, 4);
    ASSERT_EQ(imageGenArgs.defaultNumInferenceSteps, 10);
    ASSERT_EQ(imageGenArgs.maxNumInferenceSteps, 50);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings, std::nullopt);
}
TEST(ImageGenCalculatorOptionsTest, MultiDevices) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    <<  dummyLocation;
    oss << R"(")";
    oss << R"pb(
            device: "  GPU.0   MULTI:GPU.0,GPU.1   AUTO  ",
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.modelsPath, dummyLocation);
    ASSERT_EQ(imageGenArgs.device.size(), 3);
    ASSERT_EQ(imageGenArgs.device[0], "GPU.0");
    ASSERT_EQ(imageGenArgs.device[1], "MULTI:GPU.0,GPU.1");
    ASSERT_EQ(imageGenArgs.device[2], "AUTO");
}
TEST(ImageGenCalculatorOptionsTest, MultiStaticResolutions) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    <<  dummyLocation;
    oss << R"(")";
    oss << R"pb(
            resolution: "  128x256  128x300 512x1024        1000x1000  ",
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.modelsPath, dummyLocation);
    ASSERT_TRUE(imageGenArgs.staticReshapeSettings.has_value());
    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution.size(), 4);

    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[0].first, 128);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[0].second, 256);

    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[1].first, 128);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[1].second, 300);

    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[2].first, 512);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[2].second, 1024);

    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[3].first, 1000);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings.value().resolution[3].second, 1000);
}
TEST(ImageGenCalculatorOptionsTest, PositiveAllRequiredFields) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    const std::string nodePbtxt =
        R"(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")" + dummyLocation + R"(",
                  }
                          }
            )";
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.modelsPath, dummyLocation);
    ASSERT_EQ(imageGenArgs.device.size(), 0);
    ASSERT_TRUE(imageGenArgs.pluginConfig.empty());
    ASSERT_EQ(imageGenArgs.maxResolution, resolution_t(4096, 4096));
    ASSERT_FALSE(imageGenArgs.defaultResolution.has_value());
    ASSERT_EQ(imageGenArgs.maxNumImagesPerPrompt, 10);
    ASSERT_FALSE(imageGenArgs.seed.has_value());
    ASSERT_EQ(imageGenArgs.defaultNumInferenceSteps, 50);
    ASSERT_EQ(imageGenArgs.maxNumInferenceSteps, 100);
    ASSERT_EQ(imageGenArgs.staticReshapeSettings, std::nullopt);
}
TEST(ImageGenCalculatorOptionsTest, PositiveEmptyPluginConfig) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
                plugin_config: "",
    }
                        }
)pb";
    auto nodePbtxt = oss.str();
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.modelsPath, dummyLocation);
    ASSERT_EQ(imageGenArgs.device.size(), 0);
    ASSERT_TRUE(imageGenArgs.pluginConfig.empty());
}

TEST(ImageGenCalculatorOptionsTest, GlobalCacheDirAppliedWhenPluginConfigMissing) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    ovms::ServerSettingsImpl savedServerSettings = ovms::Config::instance().getServerSettings();
    ovms::ModelsSettingsImpl savedModelsSettings = ovms::Config::instance().getModelSettings();

    const std::string globalCacheDir = "/tmp/imagegen_global_cache";
    char* n_argv[] = {(char*)"ovms", (char*)"--model_path", (char*)"/path/to/model", (char*)"--model_name", (char*)"some_name", (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)globalCacheDir.c_str()};
    int arg_count = 9;
    ovms::Config::instance().parse(arg_count, n_argv);

    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
        << dummyLocation;
        oss << R"(")";
    oss << R"pb(
        }
        }
)pb";

    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(oss.str());
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(node.node_options(0), "");
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.pluginConfig.count("CACHE_DIR"), 1);
    ASSERT_EQ(imageGenArgs.pluginConfig["CACHE_DIR"].as<std::string>(), globalCacheDir);

    ovms::Config::instance().parse(&savedServerSettings, &savedModelsSettings);
}

TEST(ImageGenCalculatorOptionsTest, ExplicitPluginCacheDirWinsOverGlobal) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    ovms::ServerSettingsImpl savedServerSettings = ovms::Config::instance().getServerSettings();
    ovms::ModelsSettingsImpl savedModelsSettings = ovms::Config::instance().getModelSettings();

    const std::string globalCacheDir = "/tmp/imagegen_global_cache";
    char* n_argv[] = {(char*)"ovms", (char*)"--model_path", (char*)"/path/to/model", (char*)"--model_name", (char*)"some_name", (char*)"--rest_port", (char*)"8080", (char*)"--cache_dir", (char*)globalCacheDir.c_str()};
    int arg_count = 9;
    ovms::Config::instance().parse(arg_count, n_argv);

    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
        << dummyLocation;
        oss << R"(")";
    oss << R"pb(
                    plugin_config: "{\"CACHE_DIR\": \"/tmp/imagegen_node_cache\"}"
                  }
                            }
)pb";

    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(oss.str());
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(node.node_options(0), "");
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.pluginConfig.count("CACHE_DIR"), 1);
    ASSERT_EQ(imageGenArgs.pluginConfig["CACHE_DIR"].as<std::string>(), "/tmp/imagegen_node_cache");

    ovms::Config::instance().parse(&savedServerSettings, &savedModelsSettings);
}

TEST(ImageGenCalculatorOptionsTest, PositiveRelativePathToGraphPbtxt) {
#ifdef _WIN32
    const std::string cwd = R"(.\\)";
#else
    const std::string cwd = "./";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << cwd;
    oss << R"(")";
    oss << R"pb(
        }
        }
    )pb";
    auto nodePbtxt = oss.str();
    SPDLOG_DEBUG("Node pbtxt: {}", nodePbtxt);
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = getGenericFullPathForSrcTest("/ovms/src/test/dummy/", true);
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
#ifdef _WIN32
    ASSERT_EQ(getGenericFullPathForSrcTest(imageGenArgs.modelsPath),
        getGenericFullPathForSrcTest(std::filesystem::current_path().string() + "/src/test/dummy\\.\\", false))
        << imageGenArgs.modelsPath;
#else
    ASSERT_EQ(imageGenArgs.modelsPath, "/ovms/src/test/dummy/./")
        << imageGenArgs.modelsPath;
#endif
}

class ImageGenCalculatorOptionsNegative : public ::testing::TestWithParam<std::tuple<std::string, ovms::StatusCode>> {
};

TEST_P(ImageGenCalculatorOptionsNegative, NegativeCases) {
    // param is tuple of string, status code & string

    auto nodeOptionsText = std::get<0>(GetParam());
    auto expectedCode = std::get<1>(GetParam());
    auto nodeString = R"pb(
                          name: "ImageGenExecutor"
                          calculator: "ImageGenCalculator"
                          input_stream: "HTTP_REQUEST_PAYLOAD:input"
                          input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
                          output_stream: "HTTP_RESPONSE_PAYLOAD:output"
                          node_options: {
                                [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                      )pb" + nodeOptionsText + R"pb(
        }
        }
        )pb";
    SPDLOG_DEBUG("Node string: {}", nodeString);
    const std::string graphPath = "";
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodeString);
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ovms::Status>(imageGenArgsOrStatus));
    auto status = std::get<ovms::Status>(imageGenArgsOrStatus);
    EXPECT_EQ(status.getCode(), expectedCode) << status.string();
}

const std::string& getExistingModelsPath() {
    static const std::string EXISTING_MODELS_PATH = R"pb(models_path: ")pb" + dummy_model_location + "\"";
    return EXISTING_MODELS_PATH;
}

INSTANTIATE_TEST_SUITE_P(
    Test,
    ImageGenCalculatorOptionsNegative,
    ::testing::Values(
        // rewrite those commented make_pair to tuples:
        std::make_tuple(R"pb(models_path: "/nonexistentpath")pb", ovms::StatusCode::PATH_INVALID),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                default_resolution: "4097x256")pb",
            ovms::StatusCode::DEFAULT_EXCEEDS_MAXIMUM_ALLOWED_RESOLUTION),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                max_resolution: "(4096x4096)")pb",
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                max_resolution: "auto")pb",
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                plugin_config: "NUM_STREAMS=2")pb",
            ovms::StatusCode::PLUGIN_CONFIG_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                max_resolution: "high_resolution")pb",
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "auto")pb",
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                guidance_scale: -1.0)pb",
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),  // reshape to guidance_scale requested, however no resolution specified
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                num_images_per_prompt: -1)pb",
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),  // reshape to batch size requested, however no resolution specified
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                max_resolution: "1024x1024")pb",  // there is no point in using max_resolution when static resolutions are defined
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                default_resolution: "256x256")pb",  // resolution is not among the ones allowed
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                device: "NPU")pb",  // resolution is not static, but device is set to NPU
            ovms::StatusCode::SHAPE_DYNAMIC_BUT_NPU_USED),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                device: "NPU")pb",  // resolution is not static, but device is set to NPU
            ovms::StatusCode::SHAPE_DYNAMIC_BUT_NPU_USED),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                device: " GPU MULTI:GPU.0,GPU.1 NPU ")pb",  // resolution is not static, but one of devices include NPU
            ovms::StatusCode::SHAPE_DYNAMIC_BUT_NPU_USED),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x10x24")pb",  // one of the resolutions on the list invalid
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 100x100 512x512")pb",  // duplicate resolutions
            ovms::StatusCode::SHAPE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                device: "GPU CPU")pb",  // only 1 or 3 devices supported
            ovms::StatusCode::DEVICE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                device: "GPU CPU GPU CPU")pb",  // only 1 or 3 devices supported
            ovms::StatusCode::DEVICE_WRONG_FORMAT),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                guidance_scale: 7.2)pb",  // resolution is not static, but guidance_scale is used
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                guidance_scale: 7.2)pb",  // resolution is not static, but guidance_scale is used
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512 1024x1024"
                num_images_per_prompt: 7)pb",  // resolution is not static, but num_images_per_prompt is used
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                num_images_per_prompt: 7)pb",  // resolution is not static, but num_images_per_prompt is used
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512"
                max_num_images_per_prompt: 7)pb",  // there is no point, there needs to be static set
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE),
        std::make_tuple(getExistingModelsPath() +
                            R"pb(
                resolution: "512x512"
                max_resolution: "512x512")pb",  // there is no point, there needs to be static set
            ovms::StatusCode::STATIC_RESOLUTION_MISUSE)));

TEST(Text2ImageTest, getImageGenerationRequestOptionsValidatedFields) {
    ImageGenPipelineArgs args;
    args.modelsPath = "/ovms/src/test/dummy";
    args.device.push_back("GPU");
    args.maxNumImagesPerPrompt = 4;
    args.defaultNumInferenceSteps = 10;
    args.maxNumInferenceSteps = 100;
    // now validate against args one by one
    std::unordered_map<std::string, std::string> payloadMap = {
        {"exceeded_num_images_per_prompt", R"({"prompt": "test prompt", "image": "base64_image", "n": 101, "model": "test model"})"},
        {"exceeded_num_inference_steps", R"({"prompt": "test prompt", "image": "base64_image", "model": "test model", "num_inference_steps": 101})"},
        {"exceeded_strength", R"({"prompt": "test prompt", "image": "base64_image", "model": "test model", "strength": 1.5})"},
        {"strength_below_0", R"({"prompt": "test prompt", "image": "base64_image", "model": "test model", "strength": -0.5})"},
        {"response_format_unsupported", R"({"prompt": "test prompt", "image": "base64_image", "model": "test model", "response_format": "unsupported"})"}};
    for (auto& [key, value] : payloadMap) {
        ovms::HttpPayload payload;
        payload.parsedJson = std::make_shared<rapidjson::Document>();
        payload.parsedJson->Parse(value.c_str());
        ASSERT_FALSE(payload.parsedJson->HasParseError());
        auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
        bool holdsStatus = std::holds_alternative<absl::Status>(requestOptions);
        ASSERT_TRUE(holdsStatus) << "scenario: " << key << " body: " << value;
        if (holdsStatus) {
            auto status = std::get<absl::Status>(requestOptions);
            EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << "scenario: " << key << " body: " << value;
        }
    }
}
TEST(Text2ImageTest, validateForStaticReshapeSettings_MatchesOneResolution) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.device.push_back("NPU");
    args.defaultNumInferenceSteps = 10;
    args.maxNumInferenceSteps = 50;
    args.maxNumImagesPerPrompt = 10;

    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}, {1024, 512}, {2048, 1024}});

    std::string value = R"({"prompt": "test prompt", "size": "1024x512", "n": 1, "model": "test model"})";
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(value.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    bool holdsStatus = std::holds_alternative<absl::Status>(requestOptions);
    ASSERT_FALSE(holdsStatus) << std::get<absl::Status>(requestOptions).ToString();
    auto& options = std::get<ov::AnyMap>(requestOptions);
    EXPECT_EQ(options.at("num_inference_steps").as<uint64_t>(), args.defaultNumInferenceSteps);
}

TEST(Text2ImageTest, validateForStaticReshapeSettings_ValidatesInferenceSteps) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.maxNumInferenceSteps = 50;
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}});

    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"prompt":"test prompt","size":"512x256","n":1,"num_inference_steps":0})");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("num_inference_steps must be higher than 0"));

    payload.parsedJson->Parse(R"({"prompt":"test prompt","size":"512x256","n":1,"num_inference_steps":51})");
    requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("num_inference_steps is greater than maxNumInferenceSteps"));
}

TEST(Text2ImageTest, validateForStaticReshapeSettings_ValidatesMaxNumImagesPerPrompt) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.maxNumImagesPerPrompt = 1;
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}, {1024, 512}});

    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(R"({"prompt":"test prompt","size":"1024x512","n":2})");
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("num_images_per_prompt/n is greater than maxNumImagesPerPrompt"));
}

TEST(Text2ImageTest, validateForStaticReshapeSettings_ExceedsDefaultMaxResolution) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{5000, 512}});

    std::string value = R"({"prompt": "test prompt", "size": "5000x512", "n": 1, "model": "test model"})";
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(value.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());

    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(requestOptions));
    EXPECT_THAT(std::get<absl::Status>(requestOptions).message(), ::testing::HasSubstr("exceeds maxResolution"));
}

TEST(Text2ImageTest, validateForStaticReshapeSettings_DoesntMatchResolution) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.device.push_back("NPU");
    args.defaultNumInferenceSteps = 10;
    args.maxNumInferenceSteps = 50;
    args.maxNumImagesPerPrompt = 10;
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}, {1024, 512}, {2048, 1024}});

    // size is 5x5, but static reshape settings requires 512x256, 1024x512 or 2048x1024
    std::string value = R"({"prompt": "test prompt", "size": "5x5", "n": 1, "model": "test model"})";
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(value.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    bool holdsStatus = std::holds_alternative<absl::Status>(requestOptions);
    ASSERT_TRUE(holdsStatus);
    ASSERT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument)
        << std::get<absl::Status>(requestOptions).message();
}

TEST(Text2ImageTest, validateForStaticReshapeSettings_NegativeStatic4ButRequested5NumImagesPerPrompt) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.device.push_back("NPU");
    args.defaultNumInferenceSteps = 10;
    args.maxNumInferenceSteps = 50;
    args.maxNumImagesPerPrompt = 10;
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}}, 4);

    // num_images_per_prompt is 5, but static reshape settings requires 4
    std::string value = R"({"prompt": "test prompt", "size": "512x256", "n": 5, "model": "test model"})";
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(value.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    bool holdsStatus = std::holds_alternative<absl::Status>(requestOptions);
    ASSERT_TRUE(holdsStatus);
    ASSERT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument)
        << std::get<absl::Status>(requestOptions).message();
}


TEST(Text2ImageTest, validateForStaticReshapeSettings_DoesntMatchGuidanceScale) {
    ImageGenPipelineArgs args = DEFAULTIMAGE_GEN_ARGS;
    args.modelsPath = "/ovms/src/test/dummy";
    args.device.push_back("NPU");
    args.defaultNumInferenceSteps = 10;
    args.maxNumInferenceSteps = 50;
    args.staticReshapeSettings = ovms::StaticReshapeSettingsArgs({{512, 256}}, std::nullopt, 7.1f);

    // Guidance scale is 7.3, but static reshape settings requires 7.1
    std::string value = R"({"prompt": "test prompt", "size": "512x256", "n": 1, "guidance_scale": 7.3, "model": "test model"})";
    ovms::HttpPayload payload;
    payload.parsedJson = std::make_shared<rapidjson::Document>();
    payload.parsedJson->Parse(value.c_str());
    ASSERT_FALSE(payload.parsedJson->HasParseError());
    auto requestOptions = ovms::getImageGenerationRequestOptions(*payload.parsedJson, args);
    bool holdsStatus = std::holds_alternative<absl::Status>(requestOptions);
    ASSERT_TRUE(holdsStatus);
    ASSERT_EQ(std::get<absl::Status>(requestOptions).code(), absl::StatusCode::kInvalidArgument)
        << std::get<absl::Status>(requestOptions).message();
}
void printNHWCOVTensor(const ov::Tensor& tensor) {
    const auto& tensorShape = tensor.get_shape();
    ASSERT_EQ(tensorShape.size(), 4);
    ASSERT_EQ(tensorShape[1], 4);
    ASSERT_EQ(tensorShape[2], 4);
    ASSERT_EQ(tensorShape[3], 3);
    const auto* dataR = tensor.data();
    const uint8_t* data = static_cast<const uint8_t*>(dataR);
    std::ostringstream oss;
    // print shape
    oss << "Tensor shape: (";
    for (size_t i = 0; i < tensorShape.size(); ++i) {
        oss << tensorShape[i];
        if (i < tensorShape.size() - 1) {
            oss << ", ";
        }
    }
    oss << ")\n";
    for (size_t b = 0; b < tensorShape[0]; ++b) {
        oss << "image " << b << ": \n";
    for (size_t c = 0; c < tensorShape[3]; ++c) {
        oss << "\nChannel " << c << ": \n";
        for (size_t h = 0; h < tensorShape[1]; ++h) {
            for (size_t w = 0; w < tensorShape[2]; ++w) {
                size_t index = (h * tensorShape[2] + w) * tensorShape[3] + c + b * tensorShape[1] * tensorShape[2] * tensorShape[3];
                oss << std::setw(3) << static_cast<int>(data[index]) << " ";
            }
            oss << "\n";
        }
    }
    }
    SPDLOG_DEBUG("\n{}", oss.str());
}
void testResponseFromOvTensor(size_t n) {
    ov::Tensor tensor(ov::element::u8, ov::Shape{n, 4, 4, 3});
    auto* dataR = tensor.data();
    uint8_t* originalData = static_cast<uint8_t*>(dataR);
    // fill first channel with multiplies of 2
    // fill second channel with multiplies of 3
    // fill third channel with multiplies of 5
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        if (i % 3 == 0) {
            originalData[i] = static_cast<uint8_t>(((i / 3) + 1) * 2);  // first channel
        } else if (i % 3 == 1) {
            originalData[i] = static_cast<uint8_t>(((i / 3) + 1) * 3);  // second channel
        } else {
            originalData[i] = static_cast<uint8_t>(((i / 3) + 1) * 5);  // third channel
        }
    }
    printNHWCOVTensor(tensor);
    auto responseOrStatus = ovms::generateJSONResponseFromOvTensor(tensor);
    ASSERT_FALSE(std::holds_alternative<absl::Status>(responseOrStatus));
    auto response = std::move(std::get<std::unique_ptr<std::string>>(responseOrStatus));
    SPDLOG_TRACE("Response: {}", *response);
    rapidjson::Document document;
    document.Parse(response->c_str());
    ASSERT_TRUE(document.IsObject());
    ASSERT_TRUE(document.HasMember("data"));
    ASSERT_TRUE(document["data"].IsArray());
    const auto& dataArray = document["data"].GetArray();
    ASSERT_EQ(dataArray.Size(), n) << "Expected " << n << " images in response, got " << dataArray.Size();

    for (size_t i = 0; i < n; ++i) {
        const auto& imageB64PngString = dataArray[i].GetObject()["b64_json"].GetString();
        SPDLOG_TRACE("Image base64 string: {}", imageB64PngString);
        std::string decodedImage;
        ASSERT_TRUE(absl::Base64Unescape(imageB64PngString, &decodedImage)) << "Failed to decode base64 image";
        auto tensorFromImage = ovms::loadImageStbiFromMemory(decodedImage);
        printNHWCOVTensor(tensorFromImage);
        ASSERT_EQ(tensorFromImage.get_element_type(), tensor.get_element_type());
        ASSERT_EQ(tensorFromImage.get_shape().size(), 4);
        ASSERT_EQ(tensorFromImage.get_byte_size(), tensor.get_byte_size() / n);
        ASSERT_EQ(tensorFromImage.get_shape()[0], 1);
        ASSERT_EQ(tensorFromImage.get_shape()[1], tensor.get_shape()[1]);
        ASSERT_EQ(tensorFromImage.get_shape()[2], tensor.get_shape()[2]);
        ASSERT_EQ(tensorFromImage.get_shape()[3], tensor.get_shape()[3]);
        EXPECT_EQ(0, std::memcmp(tensorFromImage.data(), (char*)tensor.data() + i * (tensor.get_byte_size() / n), tensorFromImage.get_byte_size()))
            << "Data mismatch for image " << i;
    }
}
TEST(Text2ImageTest, ResponseFromOvTensorBatch1) {
    uint16_t n = 1;
    testResponseFromOvTensor(n);
}
TEST(Text2ImageTest, ResponseFromOvTensorBatch3) {
    uint16_t n = 3;
    testResponseFromOvTensor(n);
}

void testResponseFromOvTensorRGBA(size_t batchSize) {
    constexpr size_t HEIGHT = 4;
    constexpr size_t WIDTH = 4;
    constexpr size_t CHANNELS = 4;
    constexpr size_t ALPHA_CHANNEL = CHANNELS - 1;
    constexpr size_t ALPHA_VALUE_COUNT = 3;
    constexpr size_t BYTE_VALUE_RANGE = 256;
    constexpr uint8_t TRANSPARENT_ALPHA = 0;
    constexpr uint8_t PARTIAL_ALPHA = 127;
    constexpr uint8_t OPAQUE_ALPHA = 255;
    constexpr uint8_t ALPHA_VALUES[ALPHA_VALUE_COUNT] = {TRANSPARENT_ALPHA, PARTIAL_ALPHA, OPAQUE_ALPHA};
    ov::Tensor tensor(ov::element::u8, ov::Shape{batchSize, HEIGHT, WIDTH, CHANNELS});
    auto* imageData = tensor.data<uint8_t>();
    size_t valueCounter = 0;
    for (size_t image = 0; image < batchSize; ++image) {
        for (size_t pixel = 0; pixel < HEIGHT * WIDTH; ++pixel) {
            const size_t pixelOffset = (image * HEIGHT * WIDTH + pixel) * CHANNELS;
            for (size_t channel = 0; channel < ALPHA_CHANNEL; ++channel) {
                imageData[pixelOffset + channel] = static_cast<uint8_t>(valueCounter++ % BYTE_VALUE_RANGE);
            }
            imageData[pixelOffset + ALPHA_CHANNEL] = ALPHA_VALUES[pixel % ALPHA_VALUE_COUNT];
        }
    }

    auto responseOrStatus = ovms::generateJSONResponseFromOvTensor(tensor);
    ASSERT_FALSE(std::holds_alternative<absl::Status>(responseOrStatus));
    auto response = std::move(std::get<std::unique_ptr<std::string>>(responseOrStatus));
    rapidjson::Document document;
    document.Parse(response->c_str());
    ASSERT_TRUE(document.IsObject());
    ASSERT_TRUE(document.HasMember("data"));
    ASSERT_TRUE(document["data"].IsArray());
    const auto& dataArray = document["data"].GetArray();
    ASSERT_EQ(dataArray.Size(), batchSize);

    for (size_t image = 0; image < batchSize; ++image) {
        const auto& imageB64PngString = dataArray[image].GetObject()["b64_json"].GetString();
        std::string pngBytes;
        ASSERT_TRUE(absl::Base64Unescape(imageB64PngString, &pngBytes));

        int decodedWidth = 0;
        int decodedHeight = 0;
        int decodedChannels = 0;
        unsigned char* decodedPixels = stbi_load_from_memory(
            reinterpret_cast<const unsigned char*>(pngBytes.data()), static_cast<int>(pngBytes.size()),
            &decodedWidth, &decodedHeight, &decodedChannels, STBI_rgb_alpha);
        ASSERT_NE(decodedPixels, nullptr) << stbi_failure_reason();
        std::unique_ptr<unsigned char, decltype(&stbi_image_free)> decodedPixelsPtr(decodedPixels, stbi_image_free);

        ASSERT_EQ(decodedChannels, CHANNELS);
        ASSERT_EQ(decodedWidth, WIDTH);
        ASSERT_EQ(decodedHeight, HEIGHT);
        const size_t imageSize = HEIGHT * WIDTH * CHANNELS;
        const size_t imageOffset = image * imageSize;
        for (size_t pixel = 0; pixel < HEIGHT * WIDTH; ++pixel) {
            const size_t alphaOffset = pixel * CHANNELS + ALPHA_CHANNEL;
            EXPECT_EQ(decodedPixelsPtr.get()[alphaOffset], ALPHA_VALUES[pixel % ALPHA_VALUE_COUNT])
                << "Alpha mismatch for image " << image << ", pixel " << pixel;
        }
        EXPECT_EQ(0, std::memcmp(decodedPixelsPtr.get(), imageData + imageOffset, imageSize))
            << "RGBA data mismatch for image " << image;
    }
}

TEST(Text2ImageTest, ResponseFromOvTensorRGBABatch1) {
    testResponseFromOvTensorRGBA(1);
}

TEST(Text2ImageTest, ResponseFromOvTensorRGBABatch3) {
    testResponseFromOvTensorRGBA(3);
}
// ===================== LoRA Proto Parsing Tests =====================

TEST(ImageGenCalculatorOptionsTest, LoraAdaptersAbsolutePath) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/absolute/path/to/lora.safetensors" }
            lora_adapters { alias: "anime" path: "/another/path/weights.safetensors" alpha: 0.5 }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    EXPECT_EQ(imageGenArgs.loraAdapters[0].alias, "pokemon");
    EXPECT_EQ(imageGenArgs.loraAdapters[0].path, "/absolute/path/to/lora.safetensors");
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 1.0f);
    EXPECT_EQ(imageGenArgs.loraAdapters[1].alias, "anime");
    EXPECT_EQ(imageGenArgs.loraAdapters[1].path, "/another/path/weights.safetensors");
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 0.5f);
}

TEST(ImageGenCalculatorOptionsTest, LoraAdaptersRelativePath) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "loras/org/repo/model.safetensors" }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "/ovms/graph_dir";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 1);
    EXPECT_EQ(imageGenArgs.loraAdapters[0].alias, "pokemon");
    EXPECT_EQ(imageGenArgs.loraAdapters[0].path, "/ovms/graph_dir/loras/org/repo/model.safetensors");
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 1.0f);
}

TEST(ImageGenCalculatorOptionsTest, NoLoraAdaptersProducesEmptyVector) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
        }
        }
    )pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_TRUE(imageGenArgs.loraAdapters.empty());
}

TEST(ImageGenCalculatorOptionsTest, CompositeLoraAdaptersFromPbtxt) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" alpha: 0.7 }
              components { adapter_alias: "anime" alpha: 0.5 }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    EXPECT_EQ(imageGenArgs.loraAdapters[0].alias, "pokemon");
    // No compile-time merge for non-NPU: adapter keeps its own alpha (default 1.0)
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 1.0f);
    EXPECT_EQ(imageGenArgs.loraAdapters[1].alias, "anime");
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 1.0f);
    ASSERT_EQ(imageGenArgs.compositeLoraAdapters.size(), 1);
    auto it = imageGenArgs.compositeLoraAdapters.find("blend");
    ASSERT_NE(it, imageGenArgs.compositeLoraAdapters.end());
    ASSERT_EQ(it->second.size(), 2);
    EXPECT_EQ(it->second[0].first, "pokemon");
    ASSERT_TRUE(it->second[0].second.has_value());
    EXPECT_FLOAT_EQ(it->second[0].second.value(), 0.7f);
    EXPECT_EQ(it->second[1].first, "anime");
    ASSERT_TRUE(it->second[1].second.has_value());
    EXPECT_FLOAT_EQ(it->second[1].second.value(), 0.5f);
}

TEST(ImageGenCalculatorOptionsTest, AlphaOnlyAtIndividualLevelIsValid) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" alpha: 0.8 }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" alpha: 0.6 }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" }
              components { adapter_alias: "anime" }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    // Individual alphas preserved (composite has default 1.0)
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 0.8f);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 0.6f);
}

TEST(ImageGenCalculatorOptionsTest, AlphaOnlyAtCompositeLevelIsValid) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" alpha: 0.7 }
              components { adapter_alias: "anime" alpha: 0.4 }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    // No compile-time merge for non-NPU: adapter keeps default alpha
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 1.0f);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 1.0f);
}

TEST(ImageGenCalculatorOptionsTest, IndividualAlphaPreservedWhenCompositeAlsoSet) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" alpha: 0.9 }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" alpha: 0.3 }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" alpha: 0.7 }
              components { adapter_alias: "anime" alpha: 0.4 }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    // No compile-time merge for non-NPU: adapter keeps its explicit alpha
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 0.9f);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 0.3f);
    // Composite map stores its own alphas independently
    ASSERT_EQ(imageGenArgs.compositeLoraAdapters.size(), 1);
    auto it = imageGenArgs.compositeLoraAdapters.find("blend");
    ASSERT_NE(it, imageGenArgs.compositeLoraAdapters.end());
    ASSERT_EQ(it->second.size(), 2);
    EXPECT_EQ(it->second[0].first, "pokemon");
    ASSERT_TRUE(it->second[0].second.has_value());
    EXPECT_FLOAT_EQ(it->second[0].second.value(), 0.7f);
    EXPECT_EQ(it->second[1].first, "anime");
    ASSERT_TRUE(it->second[1].second.has_value());
    EXPECT_FLOAT_EQ(it->second[1].second.value(), 0.4f);
}

TEST(ImageGenCalculatorOptionsTest, ExplicitAlpha1AtCompositeLevelKeepsIndividualAlpha) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" alpha: 0.8 }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" alpha: 0.6 }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" alpha: 1.0 }
              components { adapter_alias: "anime" alpha: 1.0 }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    // No compile-time merge for non-NPU: individual alpha is kept
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 0.8f);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 0.6f);
}

TEST(ImageGenCalculatorOptionsTest, AlphaAtBothLevelsIsValid) {
#ifdef _WIN32
    const std::string dummyLocation = dummy_model_location;
#else
    const std::string dummyLocation = "/ovms/src/test/dummy";
#endif
    std::ostringstream oss;
    oss << R"pb(
            name: "ImageGenExecutor"
            calculator: "ImageGenCalculator"
            input_stream: "HTTP_REQUEST_PAYLOAD:input"
            input_side_packet: "IMAGE_GEN_NODE_RESOURCES:pipes"
            output_stream: "HTTP_RESPONSE_PAYLOAD:output"
            node_options: {
                  [type.googleapis.com / mediapipe.ImageGenCalculatorOptions]: {
                    models_path: ")pb"
    << dummyLocation;
    oss << R"(")";
    oss << R"pb(
            lora_adapters { alias: "pokemon" path: "/path/to/pokemon.safetensors" alpha: 0.8 }
            lora_adapters { alias: "anime" path: "/path/to/anime.safetensors" }
            composite_lora_adapters {
              alias: "blend"
              components { adapter_alias: "pokemon" alpha: 0.5 }
              components { adapter_alias: "anime" alpha: 0.4 }
            }
          }
                    }
)pb";
    auto nodePbtxt = oss.str();
    auto node = mediapipe::ParseTextProtoOrDie<CalculatorGraphConfig::Node>(nodePbtxt);
    const std::string graphPath = "";
    auto nodeOptions = node.node_options(0);
    auto imageGenArgsOrStatus = prepareImageGenPipelineArgs(nodeOptions, graphPath);
    // Alpha at both levels is valid - no compile-time merge for non-NPU
    ASSERT_TRUE(std::holds_alternative<ImageGenPipelineArgs>(imageGenArgsOrStatus));
    auto imageGenArgs = std::get<ImageGenPipelineArgs>(imageGenArgsOrStatus);
    ASSERT_EQ(imageGenArgs.loraAdapters.size(), 2);
    // Individual alpha preserved
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[0].alpha, 0.8f);
    EXPECT_FLOAT_EQ(imageGenArgs.loraAdapters[1].alpha, 1.0f);
    // Composite map stores its own alphas
    ASSERT_EQ(imageGenArgs.compositeLoraAdapters.size(), 1);
    auto it = imageGenArgs.compositeLoraAdapters.find("blend");
    ASSERT_NE(it, imageGenArgs.compositeLoraAdapters.end());
    ASSERT_EQ(it->second.size(), 2);
    EXPECT_EQ(it->second[0].first, "pokemon");
    ASSERT_TRUE(it->second[0].second.has_value());
    EXPECT_FLOAT_EQ(it->second[0].second.value(), 0.5f);
    EXPECT_EQ(it->second[1].first, "anime");
    ASSERT_TRUE(it->second[1].second.has_value());
    EXPECT_FLOAT_EQ(it->second[1].second.value(), 0.4f);
}

// TODO:
// -> test for all unhandled OpenAI fields define what to do - ignore/error imageVariation
using ovms::LoraAlphaMap;

TEST(Text2ImageTest, parseLoraAlphasOverrideValidObject) {
    rapidjson::Document doc;
    doc.Parse(R"({
        "prompt": "test",
        "lora_alphas": {
            "pokemon": 0.7,
            "anime": 0.4
        }
    })");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    auto result = std::get<LoraAlphaMap>(resultOrStatus);
    ASSERT_EQ(result.size(), 2);
    EXPECT_FLOAT_EQ(result["pokemon"], 0.7f);
    EXPECT_FLOAT_EQ(result["anime"], 0.4f);
}

TEST(Text2ImageTest, parseLoraAlphasOverrideMissingField) {
    rapidjson::Document doc;
    doc.Parse(R"({"prompt": "test"})");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    EXPECT_TRUE(std::get<LoraAlphaMap>(resultOrStatus).empty());
}

TEST(Text2ImageTest, parseLoraAlphasOverrideNotAnObject) {
    rapidjson::Document doc;
    doc.Parse(R"({"prompt": "test", "lora_alphas": "invalid"})");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(resultOrStatus));
    EXPECT_EQ(std::get<absl::Status>(resultOrStatus).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Text2ImageTest, parseLoraAlphasOverrideNonNumericValuesRejected) {
    rapidjson::Document doc;
    doc.Parse(R"({
        "prompt": "test",
        "lora_alphas": {
            "pokemon": 0.7,
            "anime": "not_a_number",
            "style": true
        }
    })");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(resultOrStatus));
    EXPECT_EQ(std::get<absl::Status>(resultOrStatus).code(), absl::StatusCode::kInvalidArgument);
}

TEST(Text2ImageTest, parseLoraAlphasOverrideEmptyObject) {
    rapidjson::Document doc;
    doc.Parse(R"({"prompt": "test", "lora_alphas": {}})");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    EXPECT_TRUE(std::get<LoraAlphaMap>(resultOrStatus).empty());
}

TEST(Text2ImageTest, parseLoraAlphasOverrideNegativeAndZeroAlpha) {
    rapidjson::Document doc;
    doc.Parse(R"({
        "prompt": "test",
        "lora_alphas": {
            "pokemon": -0.5,
            "anime": 0.0
        }
    })");
    auto resultOrStatus = ovms::parseLoraAlphasOverride(doc);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    auto result = std::get<LoraAlphaMap>(resultOrStatus);
    ASSERT_EQ(result.size(), 2);
    EXPECT_FLOAT_EQ(result["pokemon"], -0.5f);
    EXPECT_FLOAT_EQ(result["anime"], 0.0f);
}

TEST(Text2ImageTest, validateLoraAlphasRejectedWhenNoDynamicAdapters) {
    std::unordered_map<std::string, float> loraAlphas = {{"pokemon", 0.5f}};
    auto status = ovms::validateLoraAlphasAllowed(false, loraAlphas);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("lora_alphas is not supported"));
}

TEST(Text2ImageTest, validateLoraAlphasAllowedWithDynamicAdapters) {
    std::unordered_map<std::string, float> loraAlphas = {{"pokemon", 0.5f}};
    auto status = ovms::validateLoraAlphasAllowed(true, loraAlphas);
    EXPECT_TRUE(status.ok());
}

TEST(Text2ImageTest, validateLoraAlphasEmptyPassesWithoutDynamicAdapters) {
    std::unordered_map<std::string, float> loraAlphas;
    auto status = ovms::validateLoraAlphasAllowed(false, loraAlphas);
    EXPECT_TRUE(status.ok());
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsRejectsLoraAlphasWithoutDynamicAdapters) {
    rapidjson::Document doc;
    doc.Parse(R"({
        "prompt": "test prompt",
        "model": "pokemon",
        "lora_alphas": {"pokemon": 0.5}
    })");
    bool hasDynamicAdapters = false;
    auto result = ovms::getImageGenerationRequestOptions(doc, DEFAULTIMAGE_GEN_ARGS, hasDynamicAdapters);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(result));
    auto& err = std::get<absl::Status>(result);
    EXPECT_EQ(err.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(err.message()), ::testing::HasSubstr("lora_alphas is not supported"));
}

TEST(Text2ImageTest, getImageGenerationRequestOptionsAllowsLoraAlphasWithDynamicAdapters) {
    rapidjson::Document doc;
    doc.Parse(R"({
        "prompt": "test prompt",
        "model": "pokemon",
        "lora_alphas": {"pokemon": 0.5}
    })");
    bool hasDynamicAdapters = true;
    auto result = ovms::getImageGenerationRequestOptions(doc, DEFAULTIMAGE_GEN_ARGS, hasDynamicAdapters);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(result));
}

// ===================== LoRA Alpha Per-Model Validation Tests =====================

TEST(Text2ImageTest, validateLoraAlphasForModel_BaseModelAllowsAnyAlpha) {
    // Rule: base model can override any adapter's alpha
    LoraAlphaMap alphas = {{"xray", 0.5f}, {"anime", 0.3f}};
    std::vector<std::string> aliases = {"xray", "anime", "vector"};
    ImageGenPipelineArgs::CompositeLoraMap composites;
    auto status = ovms::validateLoraAlphasForModel("base_model", alphas, aliases, composites);
    EXPECT_TRUE(status.ok());
}

TEST(Text2ImageTest, validateLoraAlphasForModel_SingleLoraAllowsSelfAlpha) {
    // Rule: targeting a lora adapter, can override own alpha
    LoraAlphaMap alphas = {{"xray", 0.5f}};
    std::vector<std::string> aliases = {"xray", "anime"};
    ImageGenPipelineArgs::CompositeLoraMap composites;
    auto status = ovms::validateLoraAlphasForModel("xray", alphas, aliases, composites);
    EXPECT_TRUE(status.ok());
}

TEST(Text2ImageTest, validateLoraAlphasForModel_SingleLoraRejectsOtherAlpha) {
    // Rule: targeting lora "xray" but trying to change "anime" alpha is illegal
    LoraAlphaMap alphas = {{"anime", 0.5f}};
    std::vector<std::string> aliases = {"xray", "anime"};
    ImageGenPipelineArgs::CompositeLoraMap composites;
    auto status = ovms::validateLoraAlphasForModel("xray", alphas, aliases, composites);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("anime"));
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("xray"));
}

TEST(Text2ImageTest, validateLoraAlphasForModel_CompositeAllowsComponentAlpha) {
    // Rule: composite can override alphas of its components
    LoraAlphaMap alphas = {{"xray", 0.7f}, {"anime", 0.4f}};
    std::vector<std::string> aliases = {"xray", "anime", "vector"};
    ImageGenPipelineArgs::CompositeLoraMap composites = {
        {"blend", {{"xray", 0.5f}, {"anime", 0.5f}}}};
    auto status = ovms::validateLoraAlphasForModel("blend", alphas, aliases, composites);
    EXPECT_TRUE(status.ok());
}

TEST(Text2ImageTest, validateLoraAlphasForModel_CompositeRejectsNonComponentAlpha) {
    // Rule: composite "blend" has xray+anime, overriding "vector" is illegal
    LoraAlphaMap alphas = {{"vector", 0.5f}};
    std::vector<std::string> aliases = {"xray", "anime", "vector"};
    ImageGenPipelineArgs::CompositeLoraMap composites = {
        {"blend", {{"xray", 0.5f}, {"anime", 0.5f}}}};
    auto status = ovms::validateLoraAlphasForModel("blend", alphas, aliases, composites);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("vector"));
    EXPECT_THAT(std::string(status.message()), ::testing::HasSubstr("blend"));
}

TEST(Text2ImageTest, validateLoraAlphasForModel_EmptyAlphasAlwaysOk) {
    LoraAlphaMap alphas;
    std::vector<std::string> aliases = {"xray"};
    ImageGenPipelineArgs::CompositeLoraMap composites;
    auto status = ovms::validateLoraAlphasForModel("xray", alphas, aliases, composites);
    EXPECT_TRUE(status.ok());
}

// ===================== Multipart LoRA Alpha Parsing Tests =====================

TEST(Text2ImageTest, parseLoraAlphasOverrideMultipartValidObject) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return(R"({"xray": 0.5, "anime": 0.3})"));
    auto resultOrStatus = ovms::parseLoraAlphasOverride(parser);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    auto result = std::get<LoraAlphaMap>(resultOrStatus);
    ASSERT_EQ(result.size(), 2);
    EXPECT_FLOAT_EQ(result["xray"], 0.5f);
    EXPECT_FLOAT_EQ(result["anime"], 0.3f);
}

TEST(Text2ImageTest, parseLoraAlphasOverrideMultipartEmptyField) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return(""));
    auto resultOrStatus = ovms::parseLoraAlphasOverride(parser);
    ASSERT_TRUE(std::holds_alternative<LoraAlphaMap>(resultOrStatus));
    auto result = std::get<LoraAlphaMap>(resultOrStatus);
    EXPECT_TRUE(result.empty());
}

TEST(Text2ImageTest, parseLoraAlphasOverrideMultipartInvalidJson) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return("{not valid json"));
    auto resultOrStatus = ovms::parseLoraAlphasOverride(parser);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(resultOrStatus));
    EXPECT_EQ(std::get<absl::Status>(resultOrStatus).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(std::get<absl::Status>(resultOrStatus).message()), ::testing::HasSubstr("valid JSON"));
}

TEST(Text2ImageTest, parseLoraAlphasOverrideMultipartNotObject) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return("[1, 2, 3]"));
    auto resultOrStatus = ovms::parseLoraAlphasOverride(parser);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(resultOrStatus));
    EXPECT_EQ(std::get<absl::Status>(resultOrStatus).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(std::get<absl::Status>(resultOrStatus).message()), ::testing::HasSubstr("must be an object"));
}

TEST(Text2ImageTest, parseLoraAlphasOverrideMultipartNonNumericValue) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return(R"({"xray": "high"})"));
    auto resultOrStatus = ovms::parseLoraAlphasOverride(parser);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(resultOrStatus));
    EXPECT_EQ(std::get<absl::Status>(resultOrStatus).code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(std::get<absl::Status>(resultOrStatus).message()), ::testing::HasSubstr("must be a number"));
}

TEST(Text2ImageTest, getImageEditRequestOptionsRejectsLoraAlphasWithoutDynamicAdapters) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return(R"({"xray": 0.5})"));
    ON_CALL(parser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(parser, getFieldByName("size")).WillByDefault(Return(""));
    ON_CALL(parser, getFieldByName("model")).WillByDefault(Return("xray"));
    ON_CALL(parser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "model", "lora_alphas"}));
    bool hasDynamicAdapters = false;
    auto result = ovms::getImageEditRequestOptions(parser, DEFAULTIMAGE_GEN_ARGS, hasDynamicAdapters);
    ASSERT_TRUE(std::holds_alternative<absl::Status>(result));
    auto& err = std::get<absl::Status>(result);
    EXPECT_EQ(err.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(std::string(err.message()), ::testing::HasSubstr("lora_alphas is not supported"));
}

TEST(Text2ImageTest, getImageEditRequestOptionsAllowsLoraAlphasWithDynamicAdapters) {
    MockedMultiPartParser parser;
    ON_CALL(parser, getFieldByName("lora_alphas")).WillByDefault(Return(R"({"xray": 0.5})"));
    ON_CALL(parser, getFieldByName("prompt")).WillByDefault(Return("test prompt"));
    ON_CALL(parser, getFieldByName("size")).WillByDefault(Return(""));
    ON_CALL(parser, getFieldByName("model")).WillByDefault(Return("xray"));
    ON_CALL(parser, getAllFieldNames()).WillByDefault(Return(std::set<std::string>{"prompt", "model", "lora_alphas"}));
    bool hasDynamicAdapters = true;
    auto result = ovms::getImageEditRequestOptions(parser, DEFAULTIMAGE_GEN_ARGS, hasDynamicAdapters);
    ASSERT_TRUE(std::holds_alternative<ov::AnyMap>(result));
}
