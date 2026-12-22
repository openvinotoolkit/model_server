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
#include "src/webrtc/webrtc_runtime_loader.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <rtc/rtc.hpp>
#include <spdlog/sinks/ostream_sink.h>

#include "src/logging.hpp"

namespace {
constexpr size_t ErrorCapacity = 512;
constexpr uint32_t SampleRate = 48000;
constexpr size_t FrameSamples = 960;
constexpr size_t EncodedCapacity = 4000;

std::string runfile(const char* name) {
    const char* root = std::getenv("TEST_SRCDIR");
    const char* workspace = std::getenv("TEST_WORKSPACE");
    if (!root || !workspace)
        throw std::runtime_error("Bazel runfiles environment is unavailable");
    return (std::filesystem::path(root) / workspace / "src" / "webrtc" / name).string();
}

TEST(WebRtcRuntimeLoaderTest, ReportsMissingAndIncompatibleLibraries) {
    ovms::WebRtcRuntimeLoader loader;
    std::string error;
    EXPECT_EQ(loader.loadFromPathForTesting(runfile("missing-webrtc.so"), error), nullptr);
    EXPECT_NE(error.find("not found"), std::string::npos);
    EXPECT_EQ(loader.loadFromPathForTesting(runfile("libwebrtc_gtest_incompatible.so"), error), nullptr);
    EXPECT_NE(error.find("incompatible"), std::string::npos);
}

TEST(WebRtcRuntimeLoaderTest, LoadsRuntimeAndDecodesAudio) {
    ovms::WebRtcRuntimeLoader loader;
    std::string error;
    const auto* api = loader.load(error);
    ASSERT_NE(api, nullptr) << error;
    EXPECT_EQ(loader.loadFromPathForTesting("unused", error), api);
    EXPECT_TRUE(error.empty());

    std::array<char, ErrorCapacity> diagnostic{};
    OVMS_WebRtcCodec* codec = nullptr;
    ASSERT_EQ(api->create_codec(SampleRate, 1, &codec, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    ASSERT_NE(codec, nullptr);
    const std::vector<float> audio(FrameSamples, 0.1f);
    std::vector<uint8_t> encoded(EncodedCapacity);
    size_t encodedSize = 0;
    ASSERT_EQ(api->encode_audio(codec, audio.data(), audio.size(), encoded.data(), encoded.size(),
                  &encodedSize, diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    std::vector<float> decoded(FrameSamples);
    size_t decodedSize = 0;
    EXPECT_NE(api->decode_audio(codec, encoded.data(), encodedSize, decoded.data(), decoded.size() - 1,
                  &decodedSize, diagnostic.data(), diagnostic.size()),
        0);
    EXPECT_EQ(api->decode_audio(codec, encoded.data(), encodedSize, decoded.data(), decoded.size(),
                  &decodedSize, diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    EXPECT_EQ(decodedSize, audio.size());
    api->destroy_codec(codec);
}

TEST(WebRtcRuntimeLoaderTest, ForwardsRuntimeDiagnosticsToServerLogger) {
    std::ostringstream captured;
    struct LoggerGuard {
        const spdlog::level::level_enum level = ovms::webrtc_logger->level();
        ~LoggerGuard() {
            ovms::webrtc_logger->sinks().pop_back();
            ovms::webrtc_logger->set_level(level);
        }
    } guard;
    ovms::webrtc_logger->sinks().push_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(captured));
    ovms::webrtc_logger->set_level(spdlog::level::debug);

    ovms::WebRtcRuntimeLoader loader;
    std::string error;
    const auto* api = loader.loadFromPathForTesting(runfile("libovms_webrtc.so"), error);
    ASSERT_NE(api, nullptr) << error;
    std::array<char, ErrorCapacity> diagnostic{};
    EXPECT_NE(api->close_peer(nullptr, diagnostic.data(), diagnostic.size()), 0);
    ASSERT_NE(diagnostic[0], '\0');
    EXPECT_NE(captured.str().find(diagnostic.data()), std::string::npos) << captured.str();

    // The runtime filters at the level it was loaded with, before crossing the callback.
    ovms::webrtc_logger->set_level(spdlog::level::info);
    ovms::WebRtcRuntimeLoader quietLoader;
    ASSERT_NE(quietLoader.loadFromPathForTesting(runfile("libovms_webrtc.so"), error), nullptr) << error;
    ovms::webrtc_logger->set_level(spdlog::level::debug);
    captured.str({});
    EXPECT_NE(api->close_peer(nullptr, diagnostic.data(), diagnostic.size()), 0);
    EXPECT_TRUE(captured.str().empty()) << captured.str();
}

struct TestPeer {
    const OVMS_WebRtcRuntimeApi* api;
    OVMS_WebRtcPeer* peer = nullptr;
    OVMS_WebRtcPeer* remote = nullptr;
    std::mutex mutex;
    std::condition_variable changed;
    bool connected = false;
    bool trackOpen = false;
    std::vector<uint8_t> frame;
    uint32_t timestamp = 0;
    bool blockFrame = false;
    bool releaseFrame = false;
    int closeFromCallbackResult = 0;
    std::string callbackError;
};

struct TestPeersCleanup {
    const OVMS_WebRtcRuntimeApi* api;
    TestPeer& first;
    TestPeer& second;
    OVMS_WebRtcCodec* codec = nullptr;

    ~TestPeersCleanup() {
        {
            std::lock_guard<std::mutex> lock(first.mutex);
            first.releaseFrame = true;
            first.changed.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock(second.mutex);
            second.releaseFrame = true;
            second.changed.notify_all();
        }
        std::array<char, ErrorCapacity> error{};
        if (first.peer) {
            EXPECT_EQ(api->close_peer(first.peer, error.data(), error.size()), 0) << error.data();
        }
        if (second.peer) {
            EXPECT_EQ(api->close_peer(second.peer, error.data(), error.size()), 0) << error.data();
        }
        if (first.peer) {
            EXPECT_EQ(api->destroy_peer(first.peer, error.data(), error.size()), 0) << error.data();
        }
        if (second.peer) {
            EXPECT_EQ(api->destroy_peer(second.peer, error.data(), error.size()), 0) << error.data();
        }
        api->destroy_codec(codec);
    }
};

void setCallbackError(TestPeer& peer, const char* message) {
    std::lock_guard<std::mutex> lock(peer.mutex);
    peer.callbackError = message;
    peer.changed.notify_all();
}

void description(void* context, const char* sdp, const char* type) {
    auto& peer = *static_cast<TestPeer*>(context);
    std::array<char, ErrorCapacity> error{};
    if (peer.api->set_remote_description(peer.remote, sdp, type, error.data(), error.size()) != 0)
        setCallbackError(peer, error.data());
}

void candidate(void* context, const char* value, const char* mid) {
    auto& peer = *static_cast<TestPeer*>(context);
    std::array<char, ErrorCapacity> error{};
    if (peer.api->add_remote_candidate(peer.remote, value, mid, error.data(), error.size()) != 0)
        setCallbackError(peer, error.data());
}

void stateChanged(void* context, OVMS_WebRtcState state) {
    auto& peer = *static_cast<TestPeer*>(context);
    if (state == OVMS_WEBRTC_CONNECTED) {
        std::lock_guard<std::mutex> lock(peer.mutex);
        peer.connected = true;
        peer.changed.notify_all();
    }
}

void trackOpen(void* context) {
    auto& peer = *static_cast<TestPeer*>(context);
    std::lock_guard<std::mutex> lock(peer.mutex);
    peer.trackOpen = true;
    peer.changed.notify_all();
}

void audioFrame(void* context, const uint8_t* data, size_t size, uint32_t timestamp,
    uint8_t, int, double) {
    auto& peer = *static_cast<TestPeer*>(context);
    std::unique_lock<std::mutex> lock(peer.mutex);
    peer.frame.assign(data, data + size);
    peer.timestamp = timestamp;
    if (peer.blockFrame) {
        std::array<char, ErrorCapacity> error{};
        peer.closeFromCallbackResult = peer.api->close_peer(peer.peer, error.data(), error.size());
    }
    peer.changed.notify_all();
    peer.changed.wait(lock, [&] { return !peer.blockFrame || peer.releaseFrame; });
}

TEST(WebRtcRuntimeLoaderTest, ExchangesAudioThroughRuntimeApi) {
    ovms::WebRtcRuntimeLoader loader;
    std::string error;
    const auto* api = loader.loadFromPathForTesting(runfile("libovms_webrtc.so"), error);
    ASSERT_NE(api, nullptr) << error;
    TestPeer offerer{api};
    TestPeer answerer{api};
    TestPeersCleanup cleanup{api, offerer, answerer};
    OVMS_WebRtcCallbacks callbacks{};
    callbacks.local_description = description;
    callbacks.local_candidate = candidate;
    callbacks.state_changed = stateChanged;
    callbacks.local_audio_track_open = trackOpen;
    callbacks.audio_frame = audioFrame;
    const OVMS_WebRtcPeerConfig config{};
    std::array<char, ErrorCapacity> diagnostic{};
    ASSERT_EQ(api->create_peer(&config, &callbacks, &offerer, &offerer.peer, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    ASSERT_EQ(api->create_peer(&config, &callbacks, &answerer, &answerer.peer, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    offerer.remote = answerer.peer;
    answerer.remote = offerer.peer;
    ASSERT_EQ(api->add_audio_track(offerer.peer, OVMS_WEBRTC_SEND_ONLY, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    ASSERT_EQ(api->create_offer(offerer.peer, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    {
        std::unique_lock<std::mutex> lock(offerer.mutex);
        ASSERT_TRUE(offerer.changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return (offerer.connected && offerer.trackOpen) || !offerer.callbackError.empty();
        }));
        ASSERT_TRUE(offerer.callbackError.empty()) << offerer.callbackError;
    }
    ASSERT_EQ(api->create_codec(SampleRate, 1, &cleanup.codec, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    const std::vector<float> samples(FrameSamples, 0.1f);
    std::vector<uint8_t> packet(EncodedCapacity);
    size_t packetSize = 0;
    ASSERT_EQ(api->encode_audio(cleanup.codec, samples.data(), samples.size(), packet.data(), packet.size(),
                  &packetSize, diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    constexpr uint32_t timestamp = 12345;
    answerer.blockFrame = true;
    ASSERT_EQ(api->send_audio_frame(offerer.peer, packet.data(), packetSize, timestamp, 111,
                  diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    {
        std::unique_lock<std::mutex> lock(answerer.mutex);
        ASSERT_TRUE(answerer.changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return !answerer.frame.empty() || !answerer.callbackError.empty();
        }));
        ASSERT_TRUE(answerer.callbackError.empty()) << answerer.callbackError;
        EXPECT_EQ(answerer.frame, std::vector<uint8_t>(packet.begin(), packet.begin() + packetSize));
        EXPECT_EQ(answerer.timestamp, timestamp);
        EXPECT_NE(answerer.closeFromCallbackResult, 0);
    }
    size_t localSize = 0;
    size_t remoteSize = 0;
    EXPECT_NE(api->selected_candidates(offerer.peer, nullptr, 0, &localSize, nullptr, 0, &remoteSize,
                  diagnostic.data(), diagnostic.size()),
        0);
    std::vector<char> local(localSize);
    std::vector<char> remote(remoteSize);
    EXPECT_EQ(api->selected_candidates(offerer.peer, local.data(), local.size(), &localSize,
                  remote.data(), remote.size(), &remoteSize, diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    auto closed = std::async(std::launch::async, [&] {
        std::array<char, ErrorCapacity> error{};
        return api->close_peer(answerer.peer, error.data(), error.size());
    });
    EXPECT_EQ(closed.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    {
        std::lock_guard<std::mutex> lock(answerer.mutex);
        answerer.releaseFrame = true;
        answerer.changed.notify_all();
    }
    EXPECT_EQ(closed.get(), 0);
}

struct DataChannelTestState {
    const OVMS_WebRtcRuntimeApi* api;
    OVMS_WebRtcPeer* peer = nullptr;
    std::shared_ptr<rtc::PeerConnection> client;
    std::shared_ptr<rtc::DataChannel> channel;
    std::recursive_mutex signalingMutex;
    bool stopping = false;
    std::mutex mutex;
    std::condition_variable changed;
    uint64_t channelId = 0;
    bool channelOpen = false;
    std::string receivedByRuntime;
    std::string receivedByClient;
    std::string error;
};

struct DataChannelCleanup {
    std::shared_ptr<DataChannelTestState> state;
    ~DataChannelCleanup() {
        {
            std::lock_guard<std::recursive_mutex> lock(state->signalingMutex);
            state->stopping = true;
        }
        state->client->close();
        if (state->peer) {
            std::array<char, ErrorCapacity> error{};
            EXPECT_EQ(state->api->destroy_peer(state->peer, error.data(), error.size()), 0) << error.data();
        }
    }
};

TEST(WebRtcRuntimeLoaderTest, ExchangesDataChannelMessagesThroughRuntimeApi) {
    ovms::WebRtcRuntimeLoader loader;
    std::string loadError;
    const auto* api = loader.loadFromPathForTesting(runfile("libovms_webrtc.so"), loadError);
    ASSERT_NE(api, nullptr) << loadError;
    auto state = std::make_shared<DataChannelTestState>();
    state->api = api;
    state->client = std::make_shared<rtc::PeerConnection>(rtc::Configuration{});
    DataChannelCleanup cleanup{state};
    OVMS_WebRtcCallbacks callbacks{};
    callbacks.local_description = [](void* context, const char* sdp, const char* type) {
        auto& current = *static_cast<DataChannelTestState*>(context);
        std::lock_guard<std::recursive_mutex> lock(current.signalingMutex);
        if (!current.stopping)
            current.client->setRemoteDescription(rtc::Description(sdp, type));
    };
    callbacks.local_candidate = [](void* context, const char* candidate, const char* mid) {
        auto& current = *static_cast<DataChannelTestState*>(context);
        std::lock_guard<std::recursive_mutex> lock(current.signalingMutex);
        if (!current.stopping)
            current.client->addRemoteCandidate(rtc::Candidate(candidate, mid));
    };
    callbacks.data_channel = [](void* context, uint64_t id, const char* label) {
        auto& current = *static_cast<DataChannelTestState*>(context);
        std::lock_guard<std::mutex> lock(current.mutex);
        if (std::string(label) == "oai-events")
            current.channelId = id;
        current.changed.notify_all();
    };
    callbacks.data_channel_open = [](void* context, uint64_t) {
        auto& current = *static_cast<DataChannelTestState*>(context);
        std::lock_guard<std::mutex> lock(current.mutex);
        current.channelOpen = true;
        current.changed.notify_all();
    };
    callbacks.data_message = [](void* context, uint64_t, const uint8_t* data, size_t size, int isText) {
        auto& current = *static_cast<DataChannelTestState*>(context);
        std::lock_guard<std::mutex> lock(current.mutex);
        if (isText)
            current.receivedByRuntime.assign(reinterpret_cast<const char*>(data), size);
        current.changed.notify_all();
    };
    const OVMS_WebRtcPeerConfig config{};
    std::array<char, ErrorCapacity> diagnostic{};
    ASSERT_EQ(api->create_peer(&config, &callbacks, state.get(), &state->peer, diagnostic.data(), diagnostic.size()), 0) << diagnostic.data();
    EXPECT_NE(api->send_data(state->peer, 0, nullptr, 0, 1, diagnostic.data(), diagnostic.size()), 0);
    const std::weak_ptr<DataChannelTestState> weak = state;
    state->client->onLocalDescription([weak](rtc::Description description) {
        if (const auto current = weak.lock()) {
            std::lock_guard<std::recursive_mutex> lock(current->signalingMutex);
            if (current->stopping)
                return;
            std::array<char, ErrorCapacity> error{};
            const auto sdp = std::string(description);
            if (current->api->set_remote_description(current->peer, sdp.c_str(),
                    description.typeString().c_str(), error.data(), error.size()) != 0) {
                std::lock_guard<std::mutex> eventLock(current->mutex);
                current->error = error.data();
                current->changed.notify_all();
            }
        }
    });
    state->client->onLocalCandidate([weak](rtc::Candidate candidate) {
        if (const auto current = weak.lock()) {
            std::lock_guard<std::recursive_mutex> lock(current->signalingMutex);
            if (current->stopping)
                return;
            std::array<char, ErrorCapacity> error{};
            if (current->api->add_remote_candidate(current->peer, candidate.candidate().c_str(),
                    candidate.mid().c_str(), error.data(), error.size()) != 0) {
                std::lock_guard<std::mutex> eventLock(current->mutex);
                current->error = error.data();
                current->changed.notify_all();
            }
        }
    });
    state->channel = state->client->createDataChannel("oai-events");
    state->channel->onMessage([weak](rtc::message_variant message) {
        if (const auto current = weak.lock()) {
            if (const auto* text = std::get_if<std::string>(&message)) {
                std::lock_guard<std::mutex> lock(current->mutex);
                current->receivedByClient = *text;
                current->changed.notify_all();
            }
        }
    });
    state->client->setLocalDescription();
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        ASSERT_TRUE(state->changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return (state->channelId && state->channelOpen) || !state->error.empty();
        }));
        ASSERT_TRUE(state->error.empty()) << state->error;
    }
    state->channel->send(std::string("client event"));
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        ASSERT_TRUE(state->changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return !state->receivedByRuntime.empty();
        }));
        EXPECT_EQ(state->receivedByRuntime, "client event");
    }
    const std::string reply = "server event";
    ASSERT_EQ(api->send_data(state->peer, state->channelId, reinterpret_cast<const uint8_t*>(reply.data()),
                  reply.size(), 1, diagnostic.data(), diagnostic.size()),
        0)
        << diagnostic.data();
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        ASSERT_TRUE(state->changed.wait_for(lock, std::chrono::seconds(10), [&] {
            return !state->receivedByClient.empty();
        }));
        EXPECT_EQ(state->receivedByClient, reply);
    }
    state->channel->close();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    bool removed = false;
    while (!removed && std::chrono::steady_clock::now() < deadline) {
        const int result = api->send_data(state->peer, state->channelId, nullptr, 0, 1, diagnostic.data(), diagnostic.size());
        removed = result != 0 && std::string(diagnostic.data()).find("Unknown WebRTC data channel") != std::string::npos;
        if (!removed) {
            std::unique_lock<std::mutex> lock(state->mutex);
            state->changed.wait_for(lock, std::chrono::milliseconds(10));
        }
    }
    EXPECT_TRUE(removed) << diagnostic.data();
}
}  // namespace
