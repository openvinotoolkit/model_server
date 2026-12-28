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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <type_traits>

#include "../http_frontend/multi_part_parser_drogon_impl.hpp"

static_assert(std::has_virtual_destructor<ovms::MultiPartParser>::value,
    "MultiPartParser must have a virtual destructor");

// Sanity test, drogon already unit tests it in depth
TEST(MultiPartParserDrogonImpl, GetFieldName) {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(drogon::Post);
    req->addHeader("content-type", "multipart/form-data; boundary=\"12345\"");
    req->setBody(
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"somekey\"\r\n"
        "\r\n"
        "Hello; World\r\n"
        "--12345--");

    ovms::DrogonMultiPartParser parser(req);
    ASSERT_TRUE(parser.parse());
    ASSERT_FALSE(parser.hasParseError());
    std::string val = std::string(parser.getFieldByName("somekey"));
    EXPECT_EQ(val, "Hello; World");
}
TEST(MultiPartParserDrogonImpl, GetArrayFieldName) {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(drogon::Post);
    req->addHeader("content-type", "multipart/form-data; boundary=\"12345\"");
    req->setBody(
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"arraykey[]\"\r\n"
        "\r\n"
        "value1\r\n"
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"arraykey[]\"\r\n"
        "\r\n"
        "value2\r\n"
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"arraykey[]\"\r\n"
        "\r\n"
        "value3\r\n"
        "--12345--");

    ovms::DrogonMultiPartParser parser(req);
    ASSERT_TRUE(parser.parse());
    ASSERT_FALSE(parser.hasParseError());
    auto values = parser.getArrayFieldByName("arraykey[]");
    ASSERT_EQ(values.size(), 3);
    EXPECT_EQ(values[0], "value1");
    EXPECT_EQ(values[1], "value2");
    EXPECT_EQ(values[2], "value3");
}
TEST(MultiPartParserDrogonImpl, GetFileContentByName) {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(drogon::Post);
    req->addHeader("content-type", "multipart/form-data; boundary=\"12345\"");
    req->setBody(
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"somekey\"; "
        "filename=\"test\"\r\n"
        "\r\n"
        "Hello; World\r\n"
        "--12345--");

    ovms::DrogonMultiPartParser parser(req);
    ASSERT_TRUE(parser.parse());
    ASSERT_FALSE(parser.hasParseError());
    std::string val = std::string(parser.getFileContentByFieldName("somekey"));
    EXPECT_EQ(val, "Hello; World");
}

TEST(MultiPartParserDrogonImpl, GetFieldNameReturnsEmptyForMissingKey) {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(drogon::Post);
    req->addHeader("content-type", "multipart/form-data; boundary=\"12345\"");
    req->setBody(
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"somekey\"\r\n"
        "\r\n"
        "Hello; World\r\n"
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"somefile\"; filename=\"file.txt\"\r\n"
        "\r\n"
        "file content\r\n"
        "--12345--");

    ovms::DrogonMultiPartParser parser(req);
    ASSERT_TRUE(parser.parse());
    ASSERT_FALSE(parser.hasParseError());
    EXPECT_EQ(parser.getFieldByName("missingkey"), "");
    // File parts are not plain fields, so they are not returned by getFieldByName.
    EXPECT_EQ(parser.getFieldByName("somefile"), "");
}

TEST(MultiPartParserDrogonImpl, GetFilesArrayAndAllFieldNames) {
    auto req = drogon::HttpRequest::newHttpRequest();
    req->setMethod(drogon::Post);
    req->addHeader("content-type", "multipart/form-data; boundary=\"12345\"");
    req->setBody(
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"image[]\"; filename=\"file1.png\"\r\n"
        "\r\n"
        "content1\r\n"
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"image[]\"; filename=\"file2.png\"\r\n"
        "\r\n"
        "content2\r\n"
        "--12345\r\n"
        "Content-Disposition: form-data; name=\"prompt\"\r\n"
        "\r\n"
        "sample prompt\r\n"
        "--12345--");

    ovms::DrogonMultiPartParser parser(req);
    ASSERT_TRUE(parser.parse());
    ASSERT_FALSE(parser.hasParseError());

    auto files = parser.getFilesArrayByFieldName("image[]");
    ASSERT_EQ(files.size(), 2);
    EXPECT_EQ(files[0], "content1");
    EXPECT_EQ(files[1], "content2");

    auto allFields = parser.getAllFieldNames();
    EXPECT_TRUE(allFields.find("prompt") != allFields.end());
    EXPECT_TRUE(allFields.find("image[]") != allFields.end());
}
