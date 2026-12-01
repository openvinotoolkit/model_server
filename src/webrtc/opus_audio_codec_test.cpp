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
//*****************************************************************************/
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opus/opus.h>

#include "opus_audio_codec.hpp"

using ovms::OpusAudioCodec;

TEST(OpusAudioCodecTest, RejectsUnsupportedConfiguration) {
    EXPECT_THROW(OpusAudioCodec(16000, 1), std::invalid_argument);
    EXPECT_THROW(OpusAudioCodec(48000, 3), std::invalid_argument);
}

TEST(OpusAudioCodecTest, EncodesAndDecodesTwentyMillisecondMonoFrame) {
    OpusAudioCodec codec(48000, 1);
    std::vector<float> input(960);
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = 0.2f * std::sin(static_cast<float>(index) * 0.05f);
    }

    const auto encoded = codec.encode(input);
    const auto decoded = codec.decode(encoded);

    ASSERT_FALSE(encoded.empty());
    ASSERT_EQ(decoded.size(), input.size());
    float maximumError = 0.0f;
    for (size_t index = 0; index < input.size(); ++index) {
        maximumError = std::max(maximumError, std::abs(input[index] - decoded[index]));
    }
    EXPECT_LT(maximumError, 0.5f);
}

TEST(OpusAudioCodecTest, EncodesAndDecodesTwentyMillisecondStereoFrame) {
    OpusAudioCodec codec(48000, 2);
    const std::vector<float> input(2 * OpusAudioCodec::FrameSamples, 0.2f);

    const auto encoded = codec.encode(input);
    const auto decoded = codec.decode(encoded);

    ASSERT_FALSE(encoded.empty());
    EXPECT_EQ(decoded.size(), input.size());
}

TEST(OpusAudioCodecTest, DecodesMaximumDurationPacket) {
    constexpr size_t framesPerPacket = 6;
    constexpr size_t maxPacketBytes = 4000;
    OpusAudioCodec codec(OpusAudioCodec::SampleRate, 1);
    std::unique_ptr<OpusRepacketizer, decltype(&opus_repacketizer_destroy)> repacketizer(
        opus_repacketizer_create(), opus_repacketizer_destroy);
    ASSERT_NE(repacketizer, nullptr);
    std::vector<std::vector<uint8_t>> frames;
    frames.reserve(framesPerPacket);
    const std::vector<float> input(OpusAudioCodec::FrameSamples, 0.0f);
    for (size_t i = 0; i < framesPerPacket; ++i) {
        frames.push_back(codec.encode(input));
        ASSERT_EQ(opus_repacketizer_cat(repacketizer.get(), frames.back().data(), frames.back().size()), OPUS_OK);
    }

    std::vector<uint8_t> packet(maxPacketBytes);
    const int packetSize = opus_repacketizer_out(repacketizer.get(), packet.data(), packet.size());
    ASSERT_GT(packetSize, 0);
    packet.resize(static_cast<size_t>(packetSize));
    EXPECT_EQ(codec.decode(packet).size(), framesPerPacket * OpusAudioCodec::FrameSamples);
}
