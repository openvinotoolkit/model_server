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
#include "opus_audio_codec.hpp"

#include <opus/opus.h>

#include <limits>
#include <stdexcept>

namespace ovms {

namespace {

void destroyEncoder(OpusEncoder* encoder) {
    opus_encoder_destroy(encoder);
}

void destroyDecoder(OpusDecoder* decoder) {
    opus_decoder_destroy(decoder);
}

}  // namespace

OpusAudioCodec::OpusAudioCodec(uint32_t sampleRate, size_t channels) :
    channels_(channels),
    encoder_(nullptr, destroyEncoder),
    decoder_(nullptr, destroyDecoder) {
    if (sampleRate != SampleRate || channels == 0 || channels > MaxChannels) {
        throw std::invalid_argument("Only mono or stereo 48 kHz Opus is supported");
    }

    int error = OPUS_OK;
    encoder_.reset(opus_encoder_create(static_cast<opus_int32>(sampleRate), static_cast<int>(channels), OPUS_APPLICATION_AUDIO, &error));
    if (error != OPUS_OK || !encoder_) {
        throw std::runtime_error("Opus encoder creation failed");
    }

    decoder_.reset(opus_decoder_create(static_cast<opus_int32>(sampleRate), static_cast<int>(channels), &error));
    if (error != OPUS_OK || !decoder_) {
        throw std::runtime_error("Opus decoder creation failed");
    }
}

OpusAudioCodec::~OpusAudioCodec() = default;

std::vector<uint8_t> OpusAudioCodec::encode(const std::vector<float>& pcm) const {
    std::vector<uint8_t> encoded(MaxEncodedPacketSize);
    encoded.resize(encode(pcm.data(), pcm.size(), encoded.data(), encoded.size()));
    return encoded;
}

size_t OpusAudioCodec::encode(const float* pcm, size_t sampleCount, uint8_t* output, size_t capacity) const {
    if (!pcm || !output || sampleCount != FrameSamples * channels_) {
        throw std::invalid_argument("Opus input must contain one 20 ms frame");
    }
    if (capacity < MaxEncodedPacketSize) {
        throw std::invalid_argument("Opus output buffer is too small");
    }
    const int encodedSize = opus_encode_float(encoder_.get(), pcm, static_cast<int>(FrameSamples), output, MaxEncodedPacketSize);
    if (encodedSize < 0) {
        throw std::runtime_error("Opus encoding failed");
    }
    if (opus_packet_get_nb_samples(output, encodedSize, SampleRate) != FrameSamples) {
        throw std::runtime_error("Opus encoder did not produce a 20 ms frame");
    }
    return static_cast<size_t>(encodedSize);
}

std::vector<float> OpusAudioCodec::decode(const std::vector<uint8_t>& encoded) const {
    if (encoded.empty()) {
        throw std::invalid_argument("Opus input packet is empty");
    }

    std::vector<float> decoded(encodedFrameSamples(encoded) * channels_);
    decoded.resize(decode(encoded.data(), encoded.size(), decoded.data(), decoded.size()));
    return decoded;
}

size_t OpusAudioCodec::decode(const uint8_t* encoded, size_t packetSize, float* output, size_t capacity) const {
    if (!encoded || packetSize == 0 || !output || packetSize > static_cast<size_t>(std::numeric_limits<opus_int32>::max())) {
        throw std::invalid_argument("Invalid Opus input packet or output buffer");
    }
    const int frameSamples = opus_packet_get_nb_samples(encoded, static_cast<opus_int32>(packetSize), SampleRate);
    if (frameSamples < 0) {
        throw std::runtime_error("Invalid Opus packet");
    }
    if (capacity < static_cast<size_t>(frameSamples) * channels_) {
        throw std::invalid_argument("PCM output buffer is too small");
    }
    const int decodedSamples = opus_decode_float(decoder_.get(), encoded, static_cast<opus_int32>(packetSize), output, frameSamples, 0);
    if (decodedSamples < 0) {
        throw std::runtime_error("Opus decoding failed");
    }
    return static_cast<size_t>(decodedSamples) * channels_;
}

size_t OpusAudioCodec::channels() const {
    return channels_;
}

size_t OpusAudioCodec::encodedFrameSamples(const std::vector<uint8_t>& encoded) const {
    if (encoded.empty() || encoded.size() > static_cast<size_t>(std::numeric_limits<opus_int32>::max())) {
        throw std::invalid_argument("Opus input packet is empty");
    }
    const int samples = opus_packet_get_nb_samples(encoded.data(), static_cast<opus_int32>(encoded.size()), SampleRate);
    if (samples < 0) {
        throw std::runtime_error("Invalid Opus packet");
    }
    return static_cast<size_t>(samples);
}

}  // namespace ovms
