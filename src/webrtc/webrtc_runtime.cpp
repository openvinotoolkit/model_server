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
#include "src/webrtc/webrtc_runtime_api.h"

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "codecs/opus_audio_codec.hpp"
#include "src/logging.hpp"
#include "webrtc_peer_connection.hpp"

namespace {
struct CallbackState;
struct CallbackFrame {
    CallbackState* state;
    CallbackFrame* previous;
};
thread_local CallbackFrame* activeCallback = nullptr;

struct CallbackState {
    OVMS_WebRtcCallbacks callbacks;
    void* context;
    std::mutex mutex;
    std::condition_variable idle;
    bool stopping = false;
    size_t active = 0;
    uint64_t nextChannelId = 1;
    std::unordered_map<uint64_t, std::shared_ptr<rtc::DataChannel>> channels;

    template <typename Function>
    void invoke(Function&& function) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopping)
                return;
            ++active;
        }
        CallbackFrame frame{this, activeCallback};
        activeCallback = &frame;
        try {
            function();
        } catch (const std::exception& e) {
            SPDLOG_ERROR("WebRTC runtime callback threw an exception: {}", e.what());
        } catch (...) {
            SPDLOG_ERROR("WebRTC runtime callback threw an unknown exception");
        }
        activeCallback = frame.previous;
        {
            std::lock_guard<std::mutex> lock(mutex);
            --active;
            if (active == 0)
                idle.notify_all();
        }
    }

    void stop() {
        for (auto* frame = activeCallback; frame; frame = frame->previous) {
            if (frame->state == this)
                throw std::logic_error("Cannot close a WebRTC peer from its callback");
        }
        std::unordered_map<uint64_t, std::shared_ptr<rtc::DataChannel>> oldChannels;
        std::unique_lock<std::mutex> lock(mutex);
        stopping = true;
        idle.wait(lock, [this] { return active == 0; });
        oldChannels.swap(channels);
        lock.unlock();
    }
};

OVMS_WebRtcState toState(rtc::PeerConnection::State state) {
    switch (state) {
    case rtc::PeerConnection::State::New:
        return OVMS_WEBRTC_NEW;
    case rtc::PeerConnection::State::Connecting:
        return OVMS_WEBRTC_CONNECTING;
    case rtc::PeerConnection::State::Connected:
        return OVMS_WEBRTC_CONNECTED;
    case rtc::PeerConnection::State::Disconnected:
        return OVMS_WEBRTC_DISCONNECTED;
    case rtc::PeerConnection::State::Failed:
        return OVMS_WEBRTC_FAILED;
    case rtc::PeerConnection::State::Closed:
        return OVMS_WEBRTC_CLOSED;
    }
    throw std::runtime_error("Unknown WebRTC peer state");
}

void reportError(char* error, size_t capacity, const char* message) {
    if (error && capacity)
        std::snprintf(error, capacity, "%s", message);
    SPDLOG_ERROR("WebRTC runtime error: {}", message);
}

template <typename Function>
int execute(char* error, size_t capacity, Function&& function) {
    if (error && capacity)
        error[0] = '\0';
    try {
        function();
        return 0;
    } catch (const std::exception& e) {
        reportError(error, capacity, e.what());
    } catch (...) {
        reportError(error, capacity, "Unknown WebRTC runtime error");
    }
    return -1;
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}
}  // namespace

struct OVMS_WebRtcPeer {
    std::shared_ptr<CallbackState> callbackState;
    ovms::WebRtcPeerConnection connection;

    OVMS_WebRtcPeer(rtc::Configuration config, const OVMS_WebRtcCallbacks& callbacks, void* context) :
        callbackState(std::make_shared<CallbackState>()),
        connection(std::move(config)) {
        callbackState->callbacks = callbacks;
        callbackState->context = context;
        const std::weak_ptr<CallbackState> weak = callbackState;
        connection.onLocalDescription([weak](const std::string& sdp, const std::string& type) {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.local_description)
                        state->callbacks.local_description(state->context, sdp.c_str(), type.c_str());
                });
            }
        });
        connection.onLocalCandidate([weak](const std::string& candidate, const std::string& mid) {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.local_candidate)
                        state->callbacks.local_candidate(state->context, candidate.c_str(), mid.c_str());
                });
            }
        });
        connection.onStateChange([weak](rtc::PeerConnection::State value) {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.state_changed)
                        state->callbacks.state_changed(state->context, toState(value));
                });
            }
        });
        connection.onGatheringComplete([weak] {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.gathering_complete)
                        state->callbacks.gathering_complete(state->context);
                });
            }
        });
        connection.onAudioFrame([weak](rtc::binary data, rtc::FrameInfo info) {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.audio_frame)
                        state->callbacks.audio_frame(state->context, reinterpret_cast<const uint8_t*>(data.data()),
                            data.size(), info.timestamp, info.payloadType, info.timestampSeconds.has_value(),
                            info.timestampSeconds ? info.timestampSeconds->count() : 0.0);
                });
            }
        });
        connection.onAudioTrack([weak] {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.audio_track)
                        state->callbacks.audio_track(state->context);
                });
            }
        });
        connection.onAudioTrackOpen([weak] {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.audio_track_open)
                        state->callbacks.audio_track_open(state->context);
                });
            }
        });
        connection.onLocalAudioTrackOpen([weak] {
            if (const auto state = weak.lock()) {
                state->invoke([&] {
                    if (state->callbacks.local_audio_track_open)
                        state->callbacks.local_audio_track_open(state->context);
                });
            }
        });
        connection.onDataChannel([weak](std::shared_ptr<rtc::DataChannel> channel) {
            const auto state = weak.lock();
            if (!state)
                return;
            uint64_t id;
            {
                std::lock_guard<std::mutex> lock(state->mutex);
                if (state->stopping)
                    return;
                id = state->nextChannelId++;
                state->channels.emplace(id, channel);
            }
            const auto releaseClosed = [weak, id] {
                std::shared_ptr<rtc::DataChannel> removed;
                if (const auto current = weak.lock()) {
                    std::lock_guard<std::mutex> lock(current->mutex);
                    const auto entry = current->channels.find(id);
                    if (entry != current->channels.end()) {
                        removed = std::move(entry->second);
                        current->channels.erase(entry);
                    }
                }
            };
            channel->onClosed(releaseClosed);
            if (channel->isClosed())
                releaseClosed();
            channel->onMessage([weak, id](rtc::message_variant message) {
                const auto current = weak.lock();
                if (!current)
                    return;
                current->invoke([&] {
                    if (!current->callbacks.data_message)
                        return;
                    if (const auto* text = std::get_if<std::string>(&message)) {
                        current->callbacks.data_message(current->context, id,
                            reinterpret_cast<const uint8_t*>(text->data()), text->size(), 1);
                    } else {
                        const auto& data = std::get<rtc::binary>(message);
                        current->callbacks.data_message(current->context, id,
                            reinterpret_cast<const uint8_t*>(data.data()), data.size(), 0);
                    }
                });
            });
            const auto openReported = std::make_shared<std::atomic<bool>>(false);
            const auto reportOpen = [weak, id, openReported] {
                if (openReported->exchange(true))
                    return;
                if (const auto current = weak.lock()) {
                    current->invoke([&] {
                        if (current->callbacks.data_channel_open)
                            current->callbacks.data_channel_open(current->context, id);
                    });
                }
            };
            state->invoke([&] {
                if (state->callbacks.data_channel)
                    state->callbacks.data_channel(state->context, id, channel->label().c_str());
            });
            channel->onOpen(reportOpen);
            if (channel->isOpen())
                reportOpen();
        });
    }
};

struct OVMS_WebRtcCodec {
    ovms::OpusAudioCodec codec;
    explicit OVMS_WebRtcCodec(uint32_t rate, size_t channels) :
        codec(rate, channels) {}
};

namespace {
int createPeer(const OVMS_WebRtcPeerConfig* config, const OVMS_WebRtcCallbacks* callbacks,
    void* context, OVMS_WebRtcPeer** result, char* error, size_t capacity) {
    if (result)
        *result = nullptr;
    return execute(error, capacity, [&] {
        require(config && callbacks && result, "Invalid WebRTC peer arguments");
        require((config->port_range_begin == 0 && config->port_range_end == 0) ||
                    (config->port_range_begin != 0 && config->port_range_begin <= config->port_range_end),
            "Invalid WebRTC UDP port range");
        rtc::Configuration configuration;
        if (config->port_range_begin != 0) {
            configuration.portRangeBegin = config->port_range_begin;
            configuration.portRangeEnd = config->port_range_end;
        }
        *result = new OVMS_WebRtcPeer(std::move(configuration), *callbacks, context);
    });
}

int closePeer(OVMS_WebRtcPeer* peer, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer, "Invalid WebRTC peer");
        peer->callbackState->stop();
        peer->connection.close();
    });
}

int destroyPeer(OVMS_WebRtcPeer* peer, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer, "Invalid WebRTC peer");
        peer->callbackState->stop();
        peer->connection.close();
        delete peer;
    });
}

int addAudioTrack(OVMS_WebRtcPeer* peer, OVMS_WebRtcDirection direction, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer, "Invalid WebRTC peer");
        rtc::Description::Direction rtcDirection;
        switch (direction) {
        case OVMS_WEBRTC_SEND_ONLY:
            rtcDirection = rtc::Description::Direction::SendOnly;
            break;
        case OVMS_WEBRTC_RECEIVE_ONLY:
            rtcDirection = rtc::Description::Direction::RecvOnly;
            break;
        case OVMS_WEBRTC_SEND_RECEIVE:
            rtcDirection = rtc::Description::Direction::SendRecv;
            break;
        default:
            throw std::invalid_argument("Invalid WebRTC audio direction");
        }
        peer->connection.addAudioTrack(rtcDirection);
    });
}

int createOffer(OVMS_WebRtcPeer* peer, char* error, size_t capacity) {
    return execute(error, capacity, [&] { require(peer, "Invalid WebRTC peer"); peer->connection.createOffer(); });
}
int createAnswer(OVMS_WebRtcPeer* peer, char* error, size_t capacity) {
    return execute(error, capacity, [&] { require(peer, "Invalid WebRTC peer"); peer->connection.createAnswer(); });
}
int setRemoteDescription(OVMS_WebRtcPeer* peer, const char* sdp, const char* type, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && sdp && type, "Invalid remote description");
        peer->connection.setRemoteDescription(sdp, type);
    });
}
int addRemoteCandidate(OVMS_WebRtcPeer* peer, const char* candidate, const char* mid, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && candidate && mid, "Invalid remote candidate");
        peer->connection.addRemoteCandidate(candidate, mid);
    });
}
int localDescription(OVMS_WebRtcPeer* peer, char* buffer, size_t bufferSize, size_t* required, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && required, "Invalid local description arguments");
        const auto description = peer->connection.localDescriptionSdp();
        *required = description.size() + 1;
        require(buffer && bufferSize >= *required, "Local description buffer is too small");
        std::memcpy(buffer, description.c_str(), *required);
    });
}
int peerState(OVMS_WebRtcPeer* peer, OVMS_WebRtcState* result, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && result, "Invalid peer state arguments");
        *result = toState(peer->connection.state());
    });
}
int selectedCandidates(OVMS_WebRtcPeer* peer, char* local, size_t localSize, size_t* localRequired,
    char* remote, size_t remoteSize, size_t* remoteRequired, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && localRequired && remoteRequired, "Invalid selected candidate arguments");
        rtc::Candidate localCandidate;
        rtc::Candidate remoteCandidate;
        if (!peer->connection.getSelectedCandidatePair(localCandidate, remoteCandidate))
            throw std::runtime_error("No selected WebRTC candidate pair");
        const auto localValue = localCandidate.candidate();
        const auto remoteValue = remoteCandidate.candidate();
        *localRequired = localValue.size() + 1;
        *remoteRequired = remoteValue.size() + 1;
        require(local && localSize >= *localRequired && remote && remoteSize >= *remoteRequired,
            "Selected candidate buffer is too small");
        std::memcpy(local, localValue.c_str(), *localRequired);
        std::memcpy(remote, remoteValue.c_str(), *remoteRequired);
    });
}
int isLocalAudioTrackOpen(OVMS_WebRtcPeer* peer, int* result, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && result, "Invalid audio track arguments");
        *result = peer->connection.isLocalAudioTrackOpen();
    });
}
int sendAudioFrame(OVMS_WebRtcPeer* peer, const uint8_t* data, size_t size,
    uint32_t timestamp, uint8_t payloadType, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && data && size, "Invalid audio frame");
        rtc::binary frame(size);
        std::memcpy(frame.data(), data, size);
        rtc::FrameInfo info(timestamp);
        info.payloadType = payloadType;
        if (!peer->connection.sendAudioFrame(std::move(frame), info))
            throw std::runtime_error("No audio track is available");
    });
}
int sendData(OVMS_WebRtcPeer* peer, uint64_t id, const uint8_t* data, size_t size, int isText, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(peer && (data || size == 0), "Invalid data channel message");
        std::shared_ptr<rtc::DataChannel> channel;
        {
            std::lock_guard<std::mutex> lock(peer->callbackState->mutex);
            const auto it = peer->callbackState->channels.find(id);
            if (it == peer->callbackState->channels.end())
                throw std::invalid_argument("Unknown WebRTC data channel");
            channel = it->second;
        }
        if (isText) {
            std::string message;
            if (size)
                message.assign(reinterpret_cast<const char*>(data), size);
            channel->send(std::move(message));
        } else {
            rtc::binary message(size);
            if (size)
                std::memcpy(message.data(), data, size);
            channel->send(std::move(message));
        }
    });
}
int createCodec(uint32_t rate, size_t channels, OVMS_WebRtcCodec** result, char* error, size_t capacity) {
    if (result)
        *result = nullptr;
    return execute(error, capacity, [&] {
        require(result, "Invalid codec result");
        *result = new OVMS_WebRtcCodec(rate, channels);
    });
}
void destroyCodec(OVMS_WebRtcCodec* codec) { delete codec; }
int encodeAudio(OVMS_WebRtcCodec* codec, const float* samples, size_t sampleCount,
    uint8_t* output, size_t outputSize, size_t* written, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(codec && samples && output && written, "Invalid Opus encode arguments");
        *written = codec->codec.encode(samples, sampleCount, output, outputSize);
    });
}
int decodeAudio(OVMS_WebRtcCodec* codec, const uint8_t* packet, size_t packetSize,
    float* output, size_t outputSize, size_t* written, char* error, size_t capacity) {
    return execute(error, capacity, [&] {
        require(codec && packet && packetSize && output && written, "Invalid Opus decode arguments");
        *written = codec->codec.decode(packet, packetSize, output, outputSize);
    });
}

const OVMS_WebRtcRuntimeApi api{
    OVMS_WEBRTC_RUNTIME_ABI_VERSION, sizeof(OVMS_WebRtcRuntimeApi), createPeer, closePeer, destroyPeer,
    addAudioTrack, createOffer, createAnswer, setRemoteDescription, addRemoteCandidate, localDescription,
    peerState, selectedCandidates, isLocalAudioTrackOpen, sendAudioFrame, sendData, createCodec, destroyCodec, encodeAudio, decodeAudio};
}  // namespace

extern "C" __attribute__((visibility("default")))
const OVMS_WebRtcRuntimeApi*
OVMS_GetWebRtcRuntimeApi(uint32_t version) {
    ovms::initialize_named_loggers_from_default();
    return version == OVMS_WEBRTC_RUNTIME_ABI_VERSION ? &api : nullptr;
}
