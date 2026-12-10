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
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <openvino/genai/chat_history.hpp>

#pragma warning(push)
#pragma warning(disable : 6001)
#include "absl/strings/escaping.h"
#pragma warning(pop)

#include "../../../llm/io_processing/input_processors/audio_decoding_processor.hpp"
#include "processor_test_utils.hpp"
#include "../../wav_test_utils.hpp"

using namespace ovms;
using test_utils::buildWavBuffer;

// Helpers ----------------------------------------------------------------

static InputProcessorTestState makeChatRequest(ov::genai::ChatHistory chatHistory) {
    InputProcessorTestState req;
    req.request.input = std::move(chatHistory);
    return req;
}

// Encodes binary data to base64.
static std::string toBase64(const std::string& raw) {
    return absl::Base64Escape(raw);
}

// Builds a ChatHistory message with a content array containing an input_audio part.
static InputProcessorTestState makeAudioRequest(const std::string& base64Data, const std::string& format = "wav") {
    std::string contentJson = R"([{"type":"input_audio","input_audio":{"data":")" +
                              base64Data + R"(","format":")" + format + R"("}}])";
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);
    return makeChatRequest(history);
}

// Tests ------------------------------------------------------------------

TEST(AudioDecodingProcessorTest, TextOnlyMessagePassedThrough) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "user"}, {"content", "Hello, world!"}});

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(req.pipelineInput.inputAudios.empty());
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    EXPECT_EQ(result[0]["content"].as_string().value_or(""), "Hello, world!");
}

TEST(AudioDecodingProcessorTest, SkipsMessagesWithNonArrayContent) {
    ov::genai::ChatHistory history;
    history.push_back({{"role", "system"}, {"content", "You are helpful."}});
    history.push_back({{"role", "user"}, {"content", "What is OpenVINO?"}});

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(req.pipelineInput.inputAudios.empty());
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0]["content"].as_string().value_or(""), "You are helpful.");
    EXPECT_EQ(result[1]["content"].as_string().value_or(""), "What is OpenVINO?");
}

TEST(AudioDecodingProcessorTest, ValidWavAudioDecodedSuccessfully) {
    const uint32_t numSamples = 160;
    std::string wavData = buildWavBuffer(numSamples);
    std::string base64 = toBase64(wavData);

    InputProcessorTestState req = makeAudioRequest(base64, "wav");
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputAudios.size(), 1u);
    // WAV at 16kHz with no resampling should produce numSamples float values
    EXPECT_EQ(req.pipelineInput.inputAudios[0].get_shape()[0], numSamples);
    EXPECT_EQ(req.pipelineInput.inputAudios[0].get_element_type(), ov::element::f32);
}

TEST(AudioDecodingProcessorTest, MultipartInputResamplesWavTo16Khz) {
    const std::string wavData = buildWavBuffer(/*numSamples=*/240, /*sampleRate=*/24000);
    SpeechToTextRequest speechRequest{AudioInput{std::string_view(wavData), ""}, std::nullopt, std::nullopt};
    PipelineInput pipelineInput;
    pipelineInput.chatHistory.emplace();
    AudioDecodingProcessor processor;

    ASSERT_TRUE(processor.process(speechRequest, pipelineInput).ok());
    ASSERT_EQ(pipelineInput.inputAudios.size(), 1u);
    EXPECT_EQ(pipelineInput.inputAudios[0].get_shape()[0], 160u);
    EXPECT_EQ(pipelineInput.inputAudios[0].get_element_type(), ov::element::f32);
}

TEST(AudioDecodingProcessorTest, MultipartInputRejectsMalformedAudio) {
    const std::string malformedAudio = "not valid audio";
    SpeechToTextRequest speechRequest{AudioInput{std::string_view(malformedAudio), ""}, std::nullopt, std::nullopt};
    PipelineInput pipelineInput;
    pipelineInput.chatHistory.emplace();
    AudioDecodingProcessor processor;

    const auto status = processor.process(speechRequest, pipelineInput);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(pipelineInput.inputAudios.empty());
}

TEST(AudioDecodingProcessorTest, AudioPartReplacedWithIndexedTag) {
    const std::string wavData = buildWavBuffer(16);
    const std::string base64 = toBase64(wavData);

    // Content: [text, input_audio, text]
    std::string contentJson = R"([{"type":"text","text":"before"},)"
                              R"({"type":"input_audio","input_audio":{"data":")" +
                              base64 + R"(","format":"wav"}},)"
                                       R"({"type":"text","text":"after"}])";
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputAudios.size(), 1u);

    // Content array keeps the audio position between the two text parts.
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    const auto content = result[0]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 3u);
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[0]["text"].as_string().value_or(""), "before");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["text"].as_string().value_or(""), "<ov_genai_audio_0>");
    EXPECT_EQ(content[2]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[2]["text"].as_string().value_or(""), "after");
}

TEST(AudioDecodingProcessorTest, CorruptWavDataRejected) {
    // Valid base64 but not a valid WAV file
    std::string garbage = "this is not a wav file at all";
    std::string base64 = toBase64(garbage);

    InputProcessorTestState req = makeAudioRequest(base64, "wav");
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(status.message().find("Audio decoding failed") != std::string::npos);
}

TEST(AudioDecodingProcessorTest, UnsupportedFormatRejected) {
    InputProcessorTestState req = makeAudioRequest(toBase64(buildWavBuffer(16)), "unsupported");
    AudioDecodingProcessor processor;

    const auto status = processor.process(req.request, req.pipelineInput);
    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(status.message(), "Unsupported audio format: unsupported");
    EXPECT_TRUE(req.pipelineInput.inputAudios.empty());
}

TEST(AudioDecodingProcessorTest, MultipleAudioPartsProduceMultipleTensors) {
    const std::string wavData1 = buildWavBuffer(16);
    const std::string wavData2 = buildWavBuffer(32);
    const std::string base64_1 = toBase64(wavData1);
    const std::string base64_2 = toBase64(wavData2);

    std::string contentJson = R"([{"type":"input_audio","input_audio":{"data":")" +
                              base64_1 + R"(","format":"wav"}},)"
                                         R"({"type":"input_audio","input_audio":{"data":")" +
                              base64_2 + R"(","format":"wav"}}])";
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputAudios.size(), 2u);
    EXPECT_EQ(req.pipelineInput.inputAudios[0].get_shape()[0], 16u);
    EXPECT_EQ(req.pipelineInput.inputAudios[1].get_shape()[0], 32u);
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    EXPECT_EQ(result[0]["content"][0]["text"].as_string().value_or(""), "<ov_genai_audio_0>");
    EXPECT_EQ(result[0]["content"][1]["text"].as_string().value_or(""), "<ov_genai_audio_1>");
}

TEST(AudioDecodingProcessorTest, AudioAcrossMultipleMessagesCollected) {
    const std::string wavData1 = buildWavBuffer(16);
    const std::string wavData2 = buildWavBuffer(24);
    const std::string base64_1 = toBase64(wavData1);
    const std::string base64_2 = toBase64(wavData2);

    ov::genai::ChatHistory history;

    // First message with audio
    ov::AnyMap msg1;
    msg1["role"] = std::string("user");
    msg1["content"] = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"input_audio","input_audio":{"data":")" + base64_1 + R"(","format":"wav"}}])");
    history.push_back(msg1);

    // Second message with audio
    ov::AnyMap msg2;
    msg2["role"] = std::string("user");
    msg2["content"] = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"input_audio","input_audio":{"data":")" + base64_2 + R"(","format":"wav"}}])");
    history.push_back(msg2);

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputAudios.size(), 2u);
    EXPECT_EQ(req.pipelineInput.inputAudios[0].get_shape()[0], 16u);
    EXPECT_EQ(req.pipelineInput.inputAudios[1].get_shape()[0], 24u);
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    EXPECT_EQ(result[0]["content"][0]["text"].as_string().value_or(""), "<ov_genai_audio_0>");
    EXPECT_EQ(result[1]["content"][0]["text"].as_string().value_or(""), "<ov_genai_audio_1>");
}

TEST(AudioDecodingProcessorTest, NonChatHistoryInputRejected) {
    InputProcessorTestState req;
    req.request.input = std::string("raw prompt text");  // Not a ChatHistory

    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
}

TEST(AudioDecodingProcessorTest, UserSuppliedAudioTagInTextPartRejected) {
    ov::genai::ChatHistory history;
    ov::AnyMap message;
    message["role"] = std::string("user");
    message["content"] = ov::genai::JsonContainer::from_json_string(
        R"([{"type":"text","text":"<ov_genai_audio_0>"}])");
    history.push_back(message);

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(req.pipelineInput.inputAudios.empty());
}

TEST(AudioDecodingProcessorTest, OtherContentTypesPreserved) {
    // Content array with text + image_url + input_audio: audio becomes an indexed tag.
    const std::string wavData = buildWavBuffer(16);
    const std::string base64 = toBase64(wavData);

    std::string contentJson = R"([{"type":"text","text":"describe"},)"
                              R"({"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}},)"
                              R"({"type":"input_audio","input_audio":{"data":")" +
                              base64 + R"(","format":"wav"}}])";
    ov::genai::ChatHistory history;
    ov::AnyMap msg;
    msg["role"] = std::string("user");
    msg["content"] = ov::genai::JsonContainer::from_json_string(contentJson);
    history.push_back(msg);

    InputProcessorTestState req = makeChatRequest(history);
    AudioDecodingProcessor processor;
    const auto status = processor.process(req.request, req.pipelineInput);

    ASSERT_TRUE(status.ok());
    ASSERT_EQ(req.pipelineInput.inputAudios.size(), 1u);

    // Content array keeps text and image_url alongside the audio tag.
    const auto& result = std::get<ov::genai::ChatHistory>(req.request.input);
    const auto content = result[0]["content"];
    ASSERT_TRUE(content.is_array());
    ASSERT_EQ(content.size(), 3u);
    EXPECT_EQ(content[0]["type"].as_string().value_or(""), "text");
    EXPECT_EQ(content[1]["type"].as_string().value_or(""), "image_url");
    EXPECT_EQ(content[2]["text"].as_string().value_or(""), "<ov_genai_audio_0>");
}
