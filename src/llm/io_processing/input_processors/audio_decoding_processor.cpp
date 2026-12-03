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

#include "audio_decoding_processor.hpp"

#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <variant>
#include <utility>
#include <vector>

#pragma warning(push)
#pragma warning(disable : 6001)
#include "absl/strings/escaping.h"
#pragma warning(pop)
#include <openvino/runtime/tensor.hpp>

#include "../../../logging.hpp"
#include "src/audio/audio_utils.hpp"

namespace ovms {

namespace {

void appendAudioTensor(PipelineInput& pipelineInput, const std::vector<float>& pcm) {
    ov::Tensor audioTensor(ov::element::f32, ov::Shape{pcm.size()});
    std::memcpy(audioTensor.data<float>(), pcm.data(), pcm.size() * sizeof(float));
    pipelineInput.inputAudios.push_back(std::move(audioTensor));
}

absl::Status decodeAudioInput(const AudioInput& input, bool resamplingRequired, PipelineInput& pipelineInput, bool detectFormat) {
    const std::string_view data = std::visit([](const auto& value) -> std::string_view { return value; }, input.data);
    try {
        std::vector<float> pcm;
        if (detectFormat && input.format.empty()) {
            pcm = audio_utils::isWavBuffer(data) ? audio_utils::readWav(data) : audio_utils::readMp3(data);
        } else if (!resamplingRequired) {
            pcm = audio_utils::readWithoutResample(data, input.format);
        } else if (input.format == "wav") {
            pcm = audio_utils::readWav(data);
        } else if (input.format == "mp3") {
            pcm = audio_utils::readMp3(data);
        } else {
            return absl::InvalidArgumentError("Unsupported audio format: " + input.format);
        }
        appendAudioTensor(pipelineInput, pcm);
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_DEBUG(llm_calculator_logger, "Audio decoding failed: {}", e.what());
        return absl::InvalidArgumentError(std::string("Audio decoding failed: ") + e.what());
    }
    return absl::OkStatus();
}

std::string latestAudioTag(const PipelineInput& pipelineInput) {
    return "<ov_genai_audio_" + std::to_string(pipelineInput.inputAudios.size() - 1) + ">";
}

}  // namespace

absl::Status AudioDecodingProcessor::process(const SpeechToTextRequest& request, PipelineInput& pipelineInput) {
    auto status = decodeAudioInput(request.audio, resamplingRequired, pipelineInput, true);
    if (!status.ok()) {
        return status;
    }
    if (!pipelineInput.chatHistory.has_value()) {
        return absl::InternalError("Speech-to-text ChatHistory was not initialized");
    }
    auto content = ov::genai::JsonContainer::array();
    content.push_back(ov::genai::JsonContainer({{"type", "text"}, {"text", latestAudioTag(pipelineInput)}}));
    pipelineInput.chatHistory->push_back({{"role", "user"}, {"content", content}});
    return absl::OkStatus();
}

absl::Status AudioDecodingProcessor::process(TextGenerationRequest& request, PipelineInput& pipelineInput) {
    if (!std::holds_alternative<ov::genai::ChatHistory>(request.input)) {
        return absl::InternalError("AudioDecodingProcessor received input that is not a ChatHistory");
    }
    auto& chatHistory = std::get<ov::genai::ChatHistory>(request.input);
    for (size_t messageIndex = 0; messageIndex < chatHistory.size(); ++messageIndex) {
        const auto content = chatHistory[messageIndex]["content"];
        if (content.as_string().value_or("").find("<ov_genai_audio_") != std::string::npos) {
            return absl::InvalidArgumentError("Message contains restricted <ov_genai_audio> tag");
        }
        if (!content.is_array()) {
            continue;
        }
        for (size_t contentIndex = 0; contentIndex < content.size(); ++contentIndex) {
            const auto part = content[contentIndex];
            const auto type = part["type"].as_string().value_or("");
            if (type == "text" && part["text"].as_string().value_or("").find("<ov_genai_audio_") != std::string::npos) {
                return absl::InvalidArgumentError("Message contains restricted <ov_genai_audio> tag");
            }
            if (type != "input_audio") {
                continue;
            }
            const auto audio = part["input_audio"];
            const auto data = audio["data"].as_string().value_or("");
            const std::string format = audio.contains("format") ? audio["format"].as_string().value_or("wav") : "wav";
            if (data.empty()) {
                return absl::InvalidArgumentError("input_audio data field is empty");
            }
            std::string decoded;
            if (!absl::Base64Unescape(data, &decoded)) {
                return absl::InvalidArgumentError("Invalid base64 string in input_audio data");
            }
            AudioInput audioInput{std::move(decoded), format};
            auto status = decodeAudioInput(audioInput, resamplingRequired, pipelineInput, false);
            if (!status.ok()) {
                return status;
            }
            content[contentIndex] = ov::genai::JsonContainer({{"type", "text"}, {"text", latestAudioTag(pipelineInput)}});
        }
    }
    return absl::OkStatus();
}

}  // namespace ovms
