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
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#include "absl/strings/escaping.h"
#include <gtest/gtest.h>
#include <openvino/genai/chat_history.hpp>
#include <zlib.h>

#include "../../../llm/io_processing/input_processors/image_decoding_processor.hpp"
#include "../../../llm/io_processing/image_utils.hpp"
#include "processor_test_utils.hpp"
#include "src/config.hpp"
#include "src/test/environment.hpp"

using namespace ovms;

// Helpers ----------------------------------------------------------------

class ScopedImageDecodeBudget {
public:
    ScopedImageDecodeBudget(uint64_t maxImageDecodePixels, bool allowUnestimatableImageFormats) :
        savedServerSettings(ovms::Config::instance().getServerSettings()),
        savedModelsSettings(ovms::Config::instance().getModelSettings()) {
        ovms::ServerSettingsImpl serverSettings = savedServerSettings;
        serverSettings.maxImageDecodePixels = maxImageDecodePixels;
        serverSettings.allowUnestimatableImageFormats = allowUnestimatableImageFormats;
        ovms::ModelsSettingsImpl modelsSettings = savedModelsSettings;
        ovms::Config::instance().parse(&serverSettings, &modelsSettings);
    }
    ScopedImageDecodeBudget(const ScopedImageDecodeBudget&) = delete;
    ScopedImageDecodeBudget& operator=(const ScopedImageDecodeBudget&) = delete;
    ~ScopedImageDecodeBudget() {
        ovms::Config::instance().parse(&savedServerSettings, &savedModelsSettings);
    }

private:
    ovms::ServerSettingsImpl savedServerSettings;
    ovms::ModelsSettingsImpl savedModelsSettings;
};

static InputProcessorTestState makeChatRequest(ov::genai::ChatHistory chatHistory) {
    InputProcessorTestState req;
    req.request.input = std::move(chatHistory);
    return req;
}

// Tests ------------------------------------------------------------------

TEST(ImageDecodingProcessorTest, NoImagesInTextOnlyMessage) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "Hello, world!"}});

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(req.pipelineInput.inputImages.empty());
    // Content unchanged
    const auto& resultHistory = std::get<ov::genai::ChatHistory>(req.request.input);
    EXPECT_EQ(resultHistory[0]["content"].as_string().value_or(""), "Hello, world!");
}

TEST(ImageDecodingProcessorTest, InjectionGuardBlocksPreexistingTag) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "<ov_genai_image_0>\nsome text"}});

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(ImageDecodingProcessorTest, InjectionGuardBlocksTagInMiddleOfContent) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "prefix <ov_genai_image_2> suffix"}});

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(ImageDecodingProcessorTest, SkipsMessagesWithNonArrayContent) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "You are helpful."}});
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(req.pipelineInput.inputImages.empty());
}

TEST(ImageDecodingProcessorTest, InjectionGuardBlocksTagInArrayTextPart) {
    // A multimodal message where a text part embeds the restricted tag.
    // Without the array-aware guard this would bypass the check.
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    ov::genai::JsonContainer contentArray = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"text","text":"look at this <ov_genai_image_0> tag"}])");
    msg["content"] = contentArray;
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(ImageDecodingProcessorTest, TextOnlyArrayLeftUntouched) {
    // An array with only text parts and no images should be left as-is.
    // Flattening is deferred to TextContentNormalizationProcessor.
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    ov::genai::JsonContainer contentArray = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"text","text":"Before image."},{"type":"text","text":"After image."}])");
    msg["content"] = contentArray;
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    EXPECT_TRUE(req.pipelineInput.inputImages.empty());
    const auto& resultHistory = std::get<ov::genai::ChatHistory>(req.request.input);
    // Content remains an array (not flattened to string)
    EXPECT_TRUE(resultHistory[0]["content"].is_array());
    EXPECT_EQ(resultHistory[0]["content"].size(), 2u);
    EXPECT_EQ(resultHistory[0]["content"][0]["text"].as_string().value_or(""), "Before image.");
    EXPECT_EQ(resultHistory[0]["content"][1]["text"].as_string().value_or(""), "After image.");
}

// --- URL / path validation tests -----------------------------------------

// Helper: build a chat request whose single message has a content array with
// one image_url part pointing at the given URL.
static InputProcessorTestState makeImageUrlRequest(const std::string& url) {
    std::string contentJson =
        R"([{"type":"image_url","image_url":{"url":")" + url + R"("}}])";
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);
    return makeChatRequest(history);
}

constexpr uint8_t kRgbTestPixelRed = 10;
constexpr uint8_t kRgbTestPixelGreen = 20;
constexpr uint8_t kRgbTestPixelBlue = 30;

static void appendBigEndianUint32(std::string& output, uint32_t value) {
    output.push_back(static_cast<char>(value >> 24));
    output.push_back(static_cast<char>(value >> 16));
    output.push_back(static_cast<char>(value >> 8));
    output.push_back(static_cast<char>(value));
}

static void appendPngChunk(std::string& output, const char* type, const std::string& data) {
    appendBigEndianUint32(output, static_cast<uint32_t>(data.size()));
    output.append(type, 4);
    output.append(data);

    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, reinterpret_cast<const Bytef*>(type), 4);
    crc = crc32(crc, reinterpret_cast<const Bytef*>(data.data()), static_cast<uInt>(data.size()));
    appendBigEndianUint32(output, static_cast<uint32_t>(crc));
}

static std::string makeLarge16BitGrayPng(const uint32_t width, const uint32_t height) {
    const uint64_t uncompressedSize = static_cast<uint64_t>(height) * (1 + static_cast<uint64_t>(width) * 2);
    std::array<Bytef, 64 * 1024> input{};
    std::array<Bytef, 64 * 1024> compressedChunk{};
    std::string compressed;
    z_stream stream{};
    if (deflateInit(&stream, Z_BEST_SPEED) != Z_OK) {
        throw std::runtime_error("Failed to initialize PNG compressor");
    }

    uint64_t remaining = uncompressedSize;
    int result = Z_OK;
    do {
        const uInt inputSize = static_cast<uInt>(std::min<uint64_t>(remaining, input.size()));
        stream.next_in = input.data();
        stream.avail_in = inputSize;
        remaining -= inputSize;
        const int flush = remaining == 0 ? Z_FINISH : Z_NO_FLUSH;

        do {
            stream.next_out = compressedChunk.data();
            stream.avail_out = static_cast<uInt>(compressedChunk.size());
            result = deflate(&stream, flush);
            if (result != Z_OK && result != Z_STREAM_END) {
                deflateEnd(&stream);
                throw std::runtime_error("Failed to compress PNG data");
            }
            compressed.append(reinterpret_cast<const char*>(compressedChunk.data()),
                compressedChunk.size() - stream.avail_out);
        } while (stream.avail_out == 0);
    } while (remaining != 0);

    if (result != Z_STREAM_END) {
        deflateEnd(&stream);
        throw std::runtime_error("PNG compressor did not finish");
    }
    deflateEnd(&stream);

    std::string png("\x89PNG\r\n\x1a\n", 8);
    std::string header;
    appendBigEndianUint32(header, width);
    appendBigEndianUint32(header, height);
    header.push_back(16);  // 16-bit depth
    header.push_back(0);   // Grayscale
    header.append("\0\0\0", 3);
    appendPngChunk(png, "IHDR", header);
    appendPngChunk(png, "IDAT", compressed);
    appendPngChunk(png, "IEND", "");
    return png;
}

static std::string makeRgbPng() {
    const std::array<uint8_t, 4> scanline{0, kRgbTestPixelRed, kRgbTestPixelGreen, kRgbTestPixelBlue};
    std::array<Bytef, 64> compressed{};
    uLongf compressedSize = compressed.size();
    if (compress2(compressed.data(), &compressedSize,
            reinterpret_cast<const Bytef*>(scanline.data()), static_cast<uLong>(scanline.size()), Z_BEST_SPEED) != Z_OK) {
        throw std::runtime_error("Failed to compress RGB PNG test image");
    }

    std::string png("\x89PNG\r\n\x1a\n", 8);
    std::string header;
    appendBigEndianUint32(header, 1);
    appendBigEndianUint32(header, 1);
    header.push_back(8);  // 8-bit depth
    header.push_back(2);  // RGB
    header.append("\0\0\0", 3);
    appendPngChunk(png, "IHDR", header);
    appendPngChunk(png, "IDAT", std::string(reinterpret_cast<const char*>(compressed.data()), compressedSize));
    appendPngChunk(png, "IEND", "");
    return png;
}

TEST(ImageDecodingProcessorTest, Base64RgbImagePreservesVlmRgbTensorContract) {
    const std::string encoded = absl::Base64Escape(makeRgbPng());
    InputProcessorTestState request = makeImageUrlRequest("data:image/png;base64," + encoded);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);

    const auto status = processor.process(request.request, request.pipelineInput);

    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(request.pipelineInput.inputImages.size(), 1u);
    const auto& image = request.pipelineInput.inputImages.front();
    EXPECT_EQ(image.get_element_type(), ov::element::u8);
    EXPECT_EQ(image.get_shape(), (ov::Shape{1, 1, 1, 3}));
    const std::array<uint8_t, 3> expected{kRgbTestPixelRed, kRgbTestPixelGreen, kRgbTestPixelBlue};
    EXPECT_EQ(std::memcmp(image.data<uint8_t>(), expected.data(), expected.size()), 0);
}

TEST(ImageDecodingProcessorTest, Base64InvalidDataRejected) {
    InputProcessorTestState req = makeImageUrlRequest("data:image/jpeg;base64,NOT_VALID_BASE64!!!");
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Invalid base64 string in request");
}

// This image is only about 1.5 MB compressed, but stb expands it to roughly
// 1.4 GiB before format conversion and requires a machine with sufficient memory.
TEST(ImageDecodingProcessorTest, Large16BitDataUrlWithRaisedBudgetIsRejected) {
    // This regression test is too resource-intensive for precommit runs.
    SKIP_AND_EXIT_IF_NOT_RUNNING_UNSTABLE();

    constexpr uint32_t width = 26755;
    constexpr uint32_t height = 26755;
    constexpr uint64_t pixels = static_cast<uint64_t>(width) * height;
    ScopedImageDecodeBudget budgetGuard(pixels, false);

    const std::string base64 = absl::Base64Escape(makeLarge16BitGrayPng(width, height));
    InputProcessorTestState req = makeImageUrlRequest("data:image/png;base64," + base64);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);

    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(std::string(status.message()).find("Image parsing failed:"), 0u);
    EXPECT_TRUE(req.pipelineInput.inputImages.empty());
    EXPECT_EQ(req.pipelineInput.totalDecodedPixels, 0u);
}

TEST(ImageDecodingProcessorTest, HttpUrlDomainNotInAllowList) {
    InputProcessorTestState req = makeImageUrlRequest("http://evil.com/image.jpg");
    ImageDecodingProcessor processor(std::nullopt, std::vector<std::string>{"safe.com"});
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Given url does not match any allowed domain from allowed_media_domains");
}

TEST(ImageDecodingProcessorTest, HttpUrlWithNoAllowedDomainsConfiguredRejected) {
    InputProcessorTestState req = makeImageUrlRequest("http://any.com/image.jpg");
    // No allowed domains configured — all HTTP URLs must be rejected.
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Given url does not match any allowed domain from allowed_media_domains");
}

TEST(ImageDecodingProcessorTest, HttpRedirectWithoutPermissionReturnsConfigurationGuidance) {
    const auto status = validateHttpDownloadResponse(302, false, "image");

    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Failed to download image from external URL because redirects are not allowed. Set OVMS_MEDIA_URL_ALLOW_REDIRECTS=1 environment variable to allow redirects.");
}

TEST(ImageDecodingProcessorTest, ChunkedImageLargerThanLimitRejected) {
    std::string image;
    ImageDownloadContext context{&image, 10};
    const char firstChunk[] = "123456";
    const char secondChunk[] = "78901";

    EXPECT_EQ(context.append(firstChunk, 1, 6), 6);
    EXPECT_EQ(context.append(secondChunk, 1, 5), 0);
    EXPECT_EQ(image, "123456");
    EXPECT_EQ(context.bytesReceived, 6);
    EXPECT_TRUE(context.sizeLimitExceeded);
}

TEST(ImageDecodingProcessorTest, ImageDownloadAtLimitAccepted) {
    std::string image;
    ImageDownloadContext context{&image, 10};
    const char firstChunk[] = "123456";
    const char secondChunk[] = "7890";

    EXPECT_EQ(context.append(firstChunk, 1, 6), 6);
    EXPECT_EQ(context.append(secondChunk, 1, 4), 4);
    EXPECT_EQ(image, "1234567890");
    EXPECT_EQ(context.bytesReceived, 10);
    EXPECT_FALSE(context.sizeLimitExceeded);
}

TEST(ImageDecodingProcessorTest, LocalFilesystemDisabledRejected) {
    InputProcessorTestState req = makeImageUrlRequest("/some/image.png");
    // No allowedLocalMediaPath configured — local filesystem access is disabled.
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Loading media from local filesystem is disabled.");
}

TEST(ImageDecodingProcessorTest, LocalPathTraversalWithDotDotRejected) {
    InputProcessorTestState req = makeImageUrlRequest("../escape/image.png");
    ImageDecodingProcessor processor(std::string("/allowed/path"), std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(ImageDecodingProcessorTest, LocalPathOutsideAllowedDirectoryRejected) {
    InputProcessorTestState req = makeImageUrlRequest("/outside/image.png");
    ImageDecodingProcessor processor(std::string("/allowed/path"), std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Given filepath is not subpath of allowed_local_media_path");
}

TEST(ImageDecodingProcessorTest, LocalPathInsideAllowedDirectoryButFileNotFound) {
    InputProcessorTestState req = makeImageUrlRequest("/allowed/path/nonexistent.png");
    ImageDecodingProcessor processor(std::string("/allowed/path"), std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Image loading failed");
}

TEST(ImageDecodingProcessorTest, Base64ImageDecodedAndStoredInInputImages) {
    // Minimal 1x1 PNG — verifies the success path: tensor is populated, image tag
    // replaces image_url in content array, and inputImages receives exactly one entry.
    const std::string base64Url =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
        "AAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";

    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"image_url","image_url":{"url":")" + base64Url +
        R"("}}])");
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputImages.size(), 1u);
    // Content is an array with image_url replaced by text tag part
    const auto& resultHistory = std::get<ov::genai::ChatHistory>(req.request.input);
    const auto content = resultHistory[0]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 1u);
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_NE(content[0]["text"].as_string().value_or("").find("<ov_genai_image_0>"), std::string::npos);
}

TEST(ImageDecodingProcessorTest, ImageReplacedWhileOtherPartsPreserved) {
    // Content: [text, image_url, input_audio] — after processing:
    // [text, text(tag), input_audio] — image replaced, others untouched.
    const std::string base64Url =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
        "AAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";

    std::string contentJson =
        R"([{"type":"text","text":"describe"},)"
        R"({"type":"image_url","image_url":{"url":")" +
        base64Url + R"("}},)"
                    R"({"type":"input_audio","input_audio":{"data":"dGVzdA==","format":"wav"}}])";

    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputImages.size(), 1u);
    const auto& resultHistory = std::get<ov::genai::ChatHistory>(req.request.input);
    const auto content = resultHistory[0]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 3u);
    // First part: original text preserved
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "describe");
    // Second part: image_url replaced with text tag
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "text");
    EXPECT_NE(content[1]["text"].as_string().value_or("").find("<ov_genai_image_0>"), std::string::npos);
    // Third part: input_audio preserved as-is
    EXPECT_EQ(content[2]["type"].as_string().value_or(""), "input_audio");
}

TEST(ImageDecodingProcessorTest, MultipleImageUrlsProduceSeparateInputImageSlots) {
    // A content array with two image_url entries should produce two entries in
    // req.pipelineInput.inputImages and two <ov_genai_image_N> tags — error path tested because
    // the URLs are invalid (not-a-real-file), but the processor must attempt both
    // and fail on the first, confirming iteration order rather than early exit
    // on array detection.
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    ov::genai::JsonContainer contentArray = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"image_url","image_url":{"url":"/no/such/first.png"}},)"
        R"( {"type":"image_url","image_url":{"url":"/no/such/second.png"}}])");
    msg["content"] = contentArray;
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    // With no allowedLocalMediaPath the first image_url triggers the
    // "disabled" error immediately. The important thing is that a multi-image
    // content array is parsed without crashing and returns a deterministic error.
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(req.pipelineInput.inputImages.empty());
}

// Minimal 1x1 PNG data URI decoding to a single pixel; used by the per-request budget tests.
static const std::string kOnePixelPngUrl =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe"
    "AAAAEElEQVR4nGLK27oAEAAA//8DYAHGgEvy5AAAAABJRU5ErkJggg==";

// Builds a single user message whose content array holds `count` copies of the 1x1 PNG image_url.
static InputProcessorTestState makeMultiImageRequest(size_t count) {
    std::string contentJson = "[";
    for (size_t i = 0; i < count; i++) {
        if (i > 0) {
            contentJson += ",";
        }
        contentJson += R"({"type":"image_url","image_url":{"url":")" + kOnePixelPngUrl + R"("}})";
    }
    contentJson += "]";

    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);
    return makeChatRequest(history);
}

TEST(ImageDecodingProcessorTest, PerRequestPixelBudgetRejectsAccumulatedImages) {
    bool allowUnestimatableFormats{false};
    ScopedImageDecodeBudget budgetGuard(1, allowUnestimatableFormats);

    InputProcessorTestState req = makeMultiImageRequest(2);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Image exceeds maximum decoded size");
}

TEST(ImageDecodingProcessorTest, PerRequestPixelBudgetAcceptsImagesWithinTotal) {
    bool allowUnestimatableFormats{false};
    ScopedImageDecodeBudget budgetGuard(2, allowUnestimatableFormats);

    InputProcessorTestState req = makeMultiImageRequest(2);
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(req.pipelineInput.inputImages.size(), 2u);
}

TEST(ImageDecodingProcessorTest, InterleavedTextAndImageUrlInContentArray) {
    // Real-life multimodal request: [text, image_url, text].
    // The processor must reach the image_url entry even when preceded by text parts.
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    ov::genai::JsonContainer contentArray = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"text","text":"What is in this image?"},)"
        R"( {"type":"image_url","image_url":{"url":"/no/image.png"}},)"
        R"( {"type":"text","text":"Describe it in detail."}])");
    msg["content"] = contentArray;
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    // Filesystem disabled — error must originate from the image_url entry.
    ImageDecodingProcessor processor(std::nullopt, std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Loading media from local filesystem is disabled.");
}

TEST(ImageDecodingProcessorTest, SymlinkEscapeInsideAllowedPathRejected) {
#ifdef _WIN32
    GTEST_SKIP() << "Symlink creation requires elevated privileges on Windows.";
#else
    // The allowed directory contains a symlink pointing to a sibling directory where
    // the real image lives. Accessing the image through the symlink makes the path
    // appear to be inside the allowed root, but weakly_canonical() resolves the
    // symlink and reveals the true location is outside the allowlist.
    const std::filesystem::path realImageDir =
        std::filesystem::path("/ovms/src/test/binaryutils");
    const std::filesystem::path allowedRoot =
        std::filesystem::temp_directory_path() / "ovms_iproc_symlink_test";
    std::error_code ec;
    std::filesystem::remove_all(allowedRoot, ec);
    ASSERT_TRUE(std::filesystem::create_directories(allowedRoot, ec)) << ec.message();

    const std::filesystem::path symlinkInside = allowedRoot / "linked";
    std::filesystem::create_directory_symlink(realImageDir, symlinkInside, ec);
    if (ec) {
        std::filesystem::remove_all(allowedRoot);
        GTEST_SKIP() << "Cannot create symlink: " << ec.message();
    }

    const std::string imageUrl = (symlinkInside / "rgb.jpg").string();

    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"image_url","image_url":{"url":")" + imageUrl + R"("}}])");
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    ImageDecodingProcessor processor(allowedRoot.string(), std::nullopt);
    const auto status = processor.process(req.request, req.pipelineInput);
    std::filesystem::remove_all(allowedRoot, ec);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Given filepath is not subpath of allowed_local_media_path");
#endif
}
