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
#include <fstream>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>

#pragma warning(push)
#pragma warning(disable : 4005 4309 6001 6385 6386 6326 6011 6246 4456 6246)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "mediapipe/framework/calculator_framework.h"
#include "mediapipe/framework/port/canonical_errors.h"
#pragma GCC diagnostic pop
#pragma warning(pop)

#include "src/audio/audio_utils.hpp"
#include "src/client_connection.hpp"
#include "src/http_payload.hpp"
#include "src/logging.hpp"
#include "openvino/genai/speech_generation/text2speech_pipeline.hpp"
#include "openvino/openvino.hpp"
#include <mutex>
#include <thread>

#pragma warning(push)
#pragma warning(disable : 6001 4324 6385 6386)
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#pragma warning(pop)

#include "src/port/dr_audio.hpp"

#include "t2s_servable.hpp"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace ovms;

namespace mediapipe {

const std::string TTS_SESSION_SIDE_PACKET_TAG = "TTS_NODE_RESOURCES";

static std::string resolveBuiltinSpeakerName(const ovms::TtsServable& servable, const std::string& voiceName) {
    auto speakerIt = servable.builtinSpeakerAliases.find(voiceName);
    if (speakerIt != servable.builtinSpeakerAliases.end()) {
        return speakerIt->second;
    }
    speakerIt = servable.builtinSpeakerAliases.find(ovms::toLowerCopy(voiceName));
    if (speakerIt != servable.builtinSpeakerAliases.end()) {
        return speakerIt->second;
    }
    return voiceName;
}

static bool isKnownVoice(const ovms::TtsServable& servable, const std::string& voiceName) {
    if (servable.voices.find(voiceName) != servable.voices.end()) {
        return true;
    }
    if (servable.builtinSpeakerAliases.find(voiceName) != servable.builtinSpeakerAliases.end()) {
        return true;
    }
    if (servable.builtinSpeakerAliases.find(ovms::toLowerCopy(voiceName)) != servable.builtinSpeakerAliases.end()) {
        return true;
    }
    return false;
}

static absl::Status checkClientDisconnected(const ovms::HttpPayload& payload, const std::string& nodeName, const char* context) {
    if (payload.client && payload.client->isDisconnected()) {
        SPDLOG_LOGGER_DEBUG(t2s_calculator_logger, "Client disconnected {} [Node: {}]", context, nodeName);
        return absl::CancelledError("Client disconnected");
    }
    return absl::OkStatus();
}

class T2sCalculator : public CalculatorBase {
    static const std::string INPUT_TAG_NAME;
    static const std::string OUTPUT_TAG_NAME;
    static const std::string LOOPBACK_TAG_NAME;

    struct StreamState {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::string> chunks;
        std::shared_ptr<ovms::ClientConnection> client;
        std::string error;
        bool cancelled = false;
        bool done = false;
        bool producedAudio = false;
    };

    bool hasLoopback = false;
    std::shared_ptr<StreamState> streamState;
    std::thread streamThread;

public:
    ~T2sCalculator() override {
        stopStreaming();
    }

    static absl::Status GetContract(CalculatorContract* cc) {
        RET_CHECK(!cc->Inputs().GetTags().empty());
        RET_CHECK(!cc->Outputs().GetTags().empty());
        cc->Inputs().Tag(INPUT_TAG_NAME).Set<ovms::HttpPayload>();
        if (cc->Inputs().HasTag(LOOPBACK_TAG_NAME)) {
            cc->Inputs().Tag(LOOPBACK_TAG_NAME).Set<bool>();
        }
        cc->InputSidePackets().Tag(TTS_SESSION_SIDE_PACKET_TAG).Set<TtsServableMap>();  // TODO: template?
        cc->Outputs().Tag(OUTPUT_TAG_NAME).Set<std::string>();
        if (cc->Outputs().HasTag(LOOPBACK_TAG_NAME)) {
            cc->Outputs().Tag(LOOPBACK_TAG_NAME).Set<bool>();
        }
        return absl::OkStatus();
    }

    absl::Status Close(CalculatorContext* cc) final {
        SPDLOG_LOGGER_DEBUG(t2s_calculator_logger, "T2sCalculator [Node: {} ] Close", cc->NodeName());
        stopStreaming();
        return absl::OkStatus();
    }

    absl::Status Open(CalculatorContext* cc) final {
        SPDLOG_LOGGER_DEBUG(t2s_calculator_logger, "T2sCalculator  [Node: {}] Open start", cc->NodeName());
        hasLoopback = cc->Inputs().HasTag(LOOPBACK_TAG_NAME) && cc->Outputs().HasTag(LOOPBACK_TAG_NAME);
        const auto& calcOptions = cc->Options<T2sCalculatorOptions>();
        const float speedMin = calcOptions.speed_min();
        const float speedMax = calcOptions.speed_max();
        // !(speedMin <= speedMax) is true for inverted ranges and for any NaN bound.
        if (!(speedMin <= speedMax)) {
            return absl::InvalidArgumentError(
                absl::StrCat("Invalid T2sCalculatorOptions: speed_min (", speedMin, ") must be <= speed_max (", speedMax, ")"));
        }
        return absl::OkStatus();
    }

    absl::Status Process(CalculatorContext* cc) final {
        SPDLOG_LOGGER_DEBUG(t2s_calculator_logger, "T2sCalculator  [Node: {}] Process start", cc->NodeName());

        if (hasLoopback && !cc->Inputs().Tag(LOOPBACK_TAG_NAME).IsEmpty()) {
            return processStreamIteration(cc);
        }
        if (cc->Inputs().Tag(INPUT_TAG_NAME).IsEmpty()) {
            return absl::OkStatus();
        }

        TtsServableMap pipelinesMap = cc->InputSidePackets().Tag(TTS_SESSION_SIDE_PACKET_TAG).Get<TtsServableMap>();
        auto it = pipelinesMap.find(cc->NodeName());
        RET_CHECK(it != pipelinesMap.end()) << "Could not find initialized TTS node named: " << cc->NodeName();
        std::unique_ptr<std::string> output;
        try {
            auto pipe = it->second;
            const auto& payload = cc->Inputs().Tag(INPUT_TAG_NAME).Get<ovms::HttpPayload>();

            if (absl::StartsWith(payload.uri, "/v3/audio/speech") || absl::StartsWith(payload.uri, "/v1/audio/speech")) {
                if (payload.parsedJson->HasParseError())
                    return absl::InvalidArgumentError("Failed to parse JSON");

                if (!payload.parsedJson->IsObject()) {
                    return absl::InvalidArgumentError("JSON body must be an object");
                }
                auto inputIt = payload.parsedJson->FindMember("input");
                if (inputIt == payload.parsedJson->MemberEnd()) {
                    return absl::InvalidArgumentError("input field is missing in JSON body");
                }
                if (!inputIt->value.IsString()) {
                    return absl::InvalidArgumentError("input field is not a string");
                }
                auto streamIt = payload.parsedJson->FindMember("stream_format");
                const bool requestStreaming = streamIt != payload.parsedJson->MemberEnd();
                if (requestStreaming && (!streamIt->value.IsString() || std::string_view(streamIt->value.GetString(), streamIt->value.GetStringLength()) != "audio")) {
                    return absl::InvalidArgumentError("stream_format must be audio");
                }
                if (requestStreaming && !hasLoopback) {
                    return absl::InvalidArgumentError("streaming is not supported for this graph configuration (LOOPBACK not configured)");
                }
                std::optional<std::string> voiceName;
                auto voiceIt = payload.parsedJson->FindMember("voice");
                if (voiceIt != payload.parsedJson->MemberEnd()) {
                    if (!voiceIt->value.IsString()) {
                        return absl::InvalidArgumentError("voice field is not a string");
                    }
                    voiceName = voiceIt->value.GetString();
                }
                std::optional<std::string> instructions;
                auto instructionsIt = payload.parsedJson->FindMember("instructions");
                if (instructionsIt != payload.parsedJson->MemberEnd() && !instructionsIt->value.IsNull()) {
                    if (!instructionsIt->value.IsString()) {
                        return absl::InvalidArgumentError("instructions field is not a string");
                    }
                    instructions = instructionsIt->value.GetString();
                }
                std::string language = pipe->isQwen3 ? "" : "en-us";
                auto languageIt = payload.parsedJson->FindMember("language");
                if (languageIt != payload.parsedJson->MemberEnd()) {
                    if (!languageIt->value.IsString()) {
                        return absl::InvalidArgumentError("language field is not a string");
                    }
                    language = languageIt->value.GetString();
                }
                float speed = 1.0f;
                auto speedIt = payload.parsedJson->FindMember("speed");
                if (speedIt != payload.parsedJson->MemberEnd()) {
                    if (!speedIt->value.IsNumber()) {
                        return absl::InvalidArgumentError("speed field is not a number");
                    }
                    speed = speedIt->value.GetFloat();
                }
                // Validate speed bounds regardless of whether it came from request or default
                const auto& calcOptions = cc->Options<T2sCalculatorOptions>();
                const float speedMin = calcOptions.speed_min();
                const float speedMax = calcOptions.speed_max();
                // Use positive-range predicate: NaN speed makes both comparisons
                // false, so the negation correctly rejects it.
                if (!(speedMin <= speed && speed <= speedMax)) {
                    return absl::InvalidArgumentError(
                        absl::StrCat("speed must be between speed_min (", speedMin, ") and speed_max (", speedMax, ")"));
                }
                auto responseFormat = ovms::audio_utils::TextToSpeechResponseFormat::WAV;
                auto responseFormatIt = payload.parsedJson->FindMember("response_format");
                if (responseFormatIt != payload.parsedJson->MemberEnd()) {
                    if (!responseFormatIt->value.IsString()) {
                        return absl::InvalidArgumentError("response_format field is not a string");
                    }
                    const std::string_view format(responseFormatIt->value.GetString(), responseFormatIt->value.GetStringLength());
                    auto requestedFormat = ovms::audio_utils::tryParseTextToSpeechResponseFormat(format);
                    if (!requestedFormat.has_value()) {
                        return absl::InvalidArgumentError("Unsupported response_format. Supported formats are wav and pcm");
                    }
                    responseFormat = requestedFormat.value();
                }
                if (requestStreaming && responseFormat != ovms::audio_utils::TextToSpeechResponseFormat::PCM) {
                    return absl::InvalidArgumentError("streaming requires response_format pcm");
                }
                ov::genai::Text2SpeechDecodedResults generatedSpeech;
                auto disconnectStatus = checkClientDisconnected(payload, cc->NodeName(), "before generation");
                if (!disconnectStatus.ok())
                    return disconnectStatus;
                const ov::Tensor* speakerEmbedding = nullptr;
                ov::AnyMap properties{{"speed", speed}};
                if (!language.empty()) {
                    properties["language"] = language;
                }
                if (instructions.has_value()) {
                    properties["instruct"] = instructions.value();
                }
                if (voiceName.has_value()) {
                    auto speakerIt = pipe->voices.find(voiceName.value());
                    if (speakerIt != pipe->voices.end()) {
                        speakerEmbedding = &speakerIt->second;
                    } else {
                        if (!isKnownVoice(*pipe, voiceName.value())) {
                            return absl::InvalidArgumentError(absl::StrCat("Requested voice '", voiceName.value(), "' not found in available voices"));
                        }
                        properties["speaker"] = resolveBuiltinSpeakerName(*pipe, voiceName.value());
                    }
                }
                if (requestStreaming) {
                    startStreaming(pipe, payload, inputIt->value.GetString(), speakerEmbedding ? *speakerEmbedding : ov::Tensor(), std::move(properties));
                    cc->Outputs().Tag(LOOPBACK_TAG_NAME).Add(new bool{true}, cc->InputTimestamp());
                    return absl::OkStatus();
                }
                std::unique_lock lock(pipe->ttsPipelineMutex);
                disconnectStatus = checkClientDisconnected(payload, cc->NodeName(), "before generation");
                if (!disconnectStatus.ok())
                    return disconnectStatus;
                if (speakerEmbedding != nullptr) {
                    generatedSpeech = pipe->ttsPipeline->generate(inputIt->value.GetString(), *speakerEmbedding, properties);
                } else {
                    generatedSpeech = pipe->ttsPipeline->generate(inputIt->value.GetString(), ov::Tensor(), properties);
                }
                auto speechSize = generatedSpeech.speeches[0].get_size();
                ov::Tensor cpuTensor(generatedSpeech.speeches[0].get_element_type(), generatedSpeech.speeches[0].get_shape());
                // copy results to release inference request
                generatedSpeech.speeches[0].copy_to(cpuTensor);
                lock.unlock();
                disconnectStatus = checkClientDisconnected(payload, cc->NodeName(), "after generation");
                if (!disconnectStatus.ok())
                    return disconnectStatus;
                if (responseFormat == ovms::audio_utils::TextToSpeechResponseFormat::WAV) {
                    void* ppData = nullptr;
                    size_t pDataSize = 0;
                    constexpr uint16_t bitsPerSample = 16;
                    ovms::audio_utils::prepareAudioOutput(&ppData, pDataSize, generatedSpeech.output_sample_rate, bitsPerSample, speechSize, cpuTensor.data<const float>());
                    output = std::make_unique<std::string>(reinterpret_cast<char*>(ppData), pDataSize);
                    drwav_free(ppData, nullptr);
                } else {
                    auto pcm16 = ovms::audio_utils::convertWaveformToPcm16(speechSize, cpuTensor.data<const float>());
                    output = std::make_unique<std::string>(reinterpret_cast<const char*>(pcm16.data()), pcm16.size() * sizeof(int16_t));
                }
            } else {
                return absl::InvalidArgumentError(absl::StrCat("Unsupported URI: ", payload.uri));
            }
        } catch (ov::AssertFailure& e) {
            return absl::InvalidArgumentError(e.what());
        } catch (const std::runtime_error& e) {
            return absl::InvalidArgumentError(e.what());
        } catch (...) {
            return absl::InvalidArgumentError("Response generation failed");
        }
        cc->Outputs().Tag(OUTPUT_TAG_NAME).Add(output.release(), cc->InputTimestamp());
        SPDLOG_LOGGER_DEBUG(t2s_calculator_logger, "T2sCalculator  [Node: {}] Process end", cc->NodeName());

        return absl::OkStatus();
    }

private:
    void stopStreaming() {
        if (streamState) {
            {
                std::lock_guard lock(streamState->mutex);
                streamState->cancelled = true;
            }
            streamState->changed.notify_all();
        }
        if (streamThread.joinable()) {
            streamThread.join();
        }
        streamState.reset();
    }

    void startStreaming(std::shared_ptr<ovms::TtsServable> pipe, const ovms::HttpPayload& payload,
        std::string input, ov::Tensor speakerEmbedding, ov::AnyMap properties) {
        stopStreaming();
        streamState = std::make_shared<StreamState>();
        streamState->client = payload.client;
        auto state = streamState;
        if (state->client) {
            state->client->registerDisconnectionCallback([weakState = std::weak_ptr<StreamState>(state)]() {
                if (auto state = weakState.lock()) {
                    {
                        std::lock_guard lock(state->mutex);
                        state->cancelled = true;
                    }
                    state->changed.notify_all();
                }
            });
        }
        properties["speech_streamer"] = std::function<ov::genai::StreamingStatus(const ov::Tensor&)>([state](const ov::Tensor& audio) {
            if (audio.get_size() == 0) {
                std::lock_guard lock(state->mutex);
                return state->cancelled || (state->client && state->client->isDisconnected()) ? ov::genai::StreamingStatus::CANCEL : ov::genai::StreamingStatus::RUNNING;
            }
            auto pcm = ovms::audio_utils::convertWaveformToPcm16(audio.get_size(), audio.data<const float>());
            std::string chunk(reinterpret_cast<const char*>(pcm.data()), pcm.size() * sizeof(int16_t));
            std::unique_lock lock(state->mutex);
            state->changed.wait(lock, [&state] { return state->cancelled || state->chunks.size() < 2; });
            if (state->cancelled || (state->client && state->client->isDisconnected())) {
                return ov::genai::StreamingStatus::CANCEL;
            }
            if (!chunk.empty()) {
                state->chunks.push_back(std::move(chunk));
                state->producedAudio = true;
                state->changed.notify_all();
            }
            return ov::genai::StreamingStatus::RUNNING;
        });
        streamThread = std::thread([state, pipe = std::move(pipe), input = std::move(input), speakerEmbedding = std::move(speakerEmbedding), properties = std::move(properties)]() {
            std::string error;
            try {
                std::unique_lock pipelineLock(pipe->ttsPipelineMutex, std::defer_lock);
                while (!pipelineLock.try_lock()) {
                    std::unique_lock stateLock(state->mutex);
                    if (state->changed.wait_for(stateLock, std::chrono::milliseconds(100), [&state] { return state->cancelled; })) {
                        break;
                    }
                }
                bool cancelled;
                {
                    std::lock_guard stateLock(state->mutex);
                    cancelled = state->cancelled || (state->client && state->client->isDisconnected());
                }
                if (pipelineLock.owns_lock() && !cancelled) {
                    pipe->ttsPipeline->generate(input, speakerEmbedding, properties);
                }
            } catch (const std::exception& exception) {
                error = exception.what();
            } catch (...) {
                error = "Response generation failed";
            }
            {
                std::lock_guard lock(state->mutex);
                state->error = std::move(error);
                state->done = true;
            }
            state->changed.notify_all();
        });
    }

    absl::Status processStreamIteration(CalculatorContext* cc) {
        if (!streamState) {
            return absl::InternalError("TTS stream was not initialized");
        }
        std::unique_lock lock(streamState->mutex);
        streamState->changed.wait(lock, [this] { return streamState->cancelled || streamState->done || !streamState->chunks.empty(); });
        if (streamState->cancelled) {
            return absl::CancelledError("Client disconnected");
        }
        if (!streamState->chunks.empty()) {
            auto chunk = std::make_unique<std::string>(std::move(streamState->chunks.front()));
            streamState->chunks.pop_front();
            lock.unlock();
            streamState->changed.notify_all();
            cc->Outputs().Tag(OUTPUT_TAG_NAME).Add(chunk.release(), cc->InputTimestamp());
            cc->Outputs().Tag(LOOPBACK_TAG_NAME).Add(new bool{true}, cc->InputTimestamp().NextAllowedInStream());
            return absl::OkStatus();
        }
        if (!streamState->error.empty()) {
            return absl::InvalidArgumentError(streamState->error);
        }
        if (!streamState->producedAudio) {
            return absl::InvalidArgumentError("The TTS backend did not produce streaming audio");
        }
        return absl::OkStatus();
    }
};

const std::string T2sCalculator::INPUT_TAG_NAME{"HTTP_REQUEST_PAYLOAD"};
const std::string T2sCalculator::OUTPUT_TAG_NAME{"HTTP_RESPONSE_PAYLOAD"};
const std::string T2sCalculator::LOOPBACK_TAG_NAME{"LOOPBACK"};

REGISTER_CALCULATOR(T2sCalculator);

}  // namespace mediapipe
