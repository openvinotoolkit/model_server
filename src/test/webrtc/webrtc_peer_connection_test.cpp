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
#include <array>
#include <string>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <rtc/rtp.hpp>
#include <rtc/rtppacketizer.hpp>

#include "src/webrtc/codecs/opus_audio_codec.hpp"
#include "src/webrtc/rtp_packetization_config_utils.hpp"
#include "src/webrtc/webrtc_peer_connection.hpp"

using ovms::OpusAudioCodec;
using ovms::WebRtcPeerConnection;

static_assert(!std::is_copy_constructible_v<WebRtcPeerConnection>);
static_assert(!std::is_copy_assignable_v<WebRtcPeerConnection>);

namespace {

class CallbackScope {
    struct State {
        std::mutex mutex;
        std::condition_variable idle;
        size_t active = 0;
        bool stopping = false;
    };

    std::shared_ptr<State> state = std::make_shared<State>();

public:
    CallbackScope() = default;
    CallbackScope(const CallbackScope&) = delete;
    CallbackScope& operator=(const CallbackScope&) = delete;

    template <typename Callback>
    auto wrap(Callback callback) const {
        return [state = state, callback = std::move(callback)](auto&&... args) {
            {
                std::lock_guard<std::mutex> lock(state->mutex);
                if (state->stopping)
                    return;
                ++state->active;
            }
            struct Completion {
                std::shared_ptr<State> state;
                ~Completion() {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    if (--state->active == 0)
                        state->idle.notify_all();
                }
            } completion{state};
            callback(std::forward<decltype(args)>(args)...);
        };
    }

    ~CallbackScope() {
        std::unique_lock<std::mutex> lock(state->mutex);
        state->stopping = true;
        state->idle.wait(lock, [this] { return state->active == 0; });
    }
};

void connectPeers(WebRtcPeerConnection& offerer, WebRtcPeerConnection& answerer, const CallbackScope& callbacks,
    std::function<void(const std::string&)> onAnswer = {}) {
    offerer.onLocalCandidate(callbacks.wrap([&answerer](const std::string& candidate, const std::string& mid) {
        answerer.addRemoteCandidate(candidate, mid);
    }));
    answerer.onLocalCandidate(callbacks.wrap([&offerer](const std::string& candidate, const std::string& mid) {
        offerer.addRemoteCandidate(candidate, mid);
    }));
    offerer.onLocalDescription(callbacks.wrap([&answerer](const std::string& sdp, const std::string& type) {
        answerer.setRemoteDescription(sdp, type);
    }));
    answerer.onLocalDescription(callbacks.wrap([&offerer, onAnswer = std::move(onAnswer)](const std::string& sdp, const std::string& type) {
        if (onAnswer)
            onAnswer(sdp);
        offerer.setRemoteDescription(sdp, type);
    }));
}

}  // namespace

TEST(CallbackScopeTest, WaitsForActiveCallbacksAndRejectsLateCalls) {
    std::promise<void> entered;
    std::promise<void> release;
    auto released = release.get_future().share();
    auto callbacks = std::make_unique<CallbackScope>();
    size_t calls = 0;
    auto callback = callbacks->wrap([&] {
        ++calls;
        entered.set_value();
        released.wait();
    });
    auto activeCallback = std::async(std::launch::async, callback);
    entered.get_future().wait();
    auto shutdown = std::async(std::launch::async, [&] { callbacks.reset(); });
    EXPECT_EQ(shutdown.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    release.set_value();
    activeCallback.get();
    shutdown.get();
    callback();
    EXPECT_EQ(calls, 1);
}

TEST(WebRtcPeerConnectionTest, OutboundRtpPacketContainsNegotiatedMidExtension) {
    constexpr uint32_t ssrc = 1;
    constexpr uint8_t payloadType = 111;
    constexpr uint8_t midExtensionId = 4;
    const std::string mid = "0";
    const std::string midExtensionUri = "urn:ietf:params:rtp-hdrext:sdes:mid";
    rtc::Description::Media description("m=audio 9 UDP/TLS/RTP/SAVPF 111", mid,
        rtc::Description::Direction::SendRecv);
    description.addExtMap(rtc::Description::Entry::ExtMap(
        midExtensionId, midExtensionUri, rtc::Description::Direction::SendRecv));

    auto config = ovms::createAudioRtpPacketizationConfig(description, mid, ssrc, payloadType, 48000);
    ASSERT_EQ(config->mid, mid);
    ASSERT_EQ(config->midId, midExtensionId);

    rtc::OpusRtpPacketizer packetizer(config);
    rtc::message_vector messages;
    messages.push_back(rtc::make_message(rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}));
    packetizer.outgoing(messages, {});

    ASSERT_EQ(messages.size(), 1);
    const auto* rtpHeader = reinterpret_cast<const rtc::RtpHeader*>(messages.front()->data());
    ASSERT_TRUE(rtpHeader->extension());
    ASSERT_NE(rtpHeader->getExtensionHeader(), nullptr);
    const auto* extensionHeader = rtpHeader->getExtensionHeader();
    EXPECT_EQ(extensionHeader->profileSpecificId(), 0xBEDE);
    ASSERT_GE(extensionHeader->headerLength(), 1);
    const auto* extensionBody = reinterpret_cast<const uint8_t*>(extensionHeader->getBody());
    EXPECT_EQ(extensionBody[0], static_cast<uint8_t>((midExtensionId << 4) | 0));
    EXPECT_EQ(extensionBody[1], static_cast<uint8_t>('0'));
}

TEST(WebRtcPeerConnectionTest, OutboundMidExtensionRespectsLocalDirection) {
    constexpr uint8_t midExtensionId = 4;
    const std::string midExtensionUri = "urn:ietf:params:rtp-hdrext:sdes:mid";
    const std::array<rtc::Description::Direction, 4> directions{
        rtc::Description::Direction::SendRecv, rtc::Description::Direction::SendOnly,
        rtc::Description::Direction::RecvOnly, rtc::Description::Direction::Inactive};
    for (const auto direction : directions) {
        rtc::Description::Media description("m=audio 9 UDP/TLS/RTP/SAVPF 111", "0",
            rtc::Description::Direction::SendRecv);
        description.addExtMap(rtc::Description::Entry::ExtMap(midExtensionId, midExtensionUri, direction));
        const auto extensionId = ovms::findOutboundMidExtensionId(description);
        if (direction == rtc::Description::Direction::SendRecv || direction == rtc::Description::Direction::SendOnly) {
            ASSERT_TRUE(extensionId.has_value());
            EXPECT_EQ(*extensionId, midExtensionId);
        } else {
            EXPECT_FALSE(extensionId.has_value());
        }
    }
}

TEST(WebRtcPeerConnectionTest, OfferContainsOpusAudioTrack) {
    WebRtcPeerConnection pc(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    std::string localSdp;
    CallbackScope callbacks;
    pc.onLocalDescription(callbacks.wrap([&](const std::string& sdp, const std::string& /*type*/) {
        std::lock_guard<std::mutex> lock(mutex);
        localSdp = sdp;
        condition.notify_all();
    }));

    pc.addAudioTrack();
    pc.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] { return !localSdp.empty(); }));
    EXPECT_NE(localSdp.find("m=audio"), std::string::npos);
    EXPECT_NE(localSdp.find("opus"), std::string::npos);
}

TEST(WebRtcPeerConnectionTest, RejectsOfferWithoutSupportedAudioCodec) {
    auto offerer = std::make_shared<rtc::PeerConnection>(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    std::string offerSdp;
    std::string offerType;
    CallbackScope callbacks;

    offerer->onLocalDescription(callbacks.wrap([&](rtc::Description description) {
        std::lock_guard<std::mutex> lock(mutex);
        offerSdp = std::string(description);
        offerType = description.typeString();
        condition.notify_all();
    }));
    rtc::Description::Audio audio("audio", rtc::Description::Direction::SendOnly);
    audio.addPCMUCodec(0);
    audio.addSSRC(1, "client-audio", "client-audio", "client-audio");
    auto offerTrack = offerer->addTrack(audio);
    ASSERT_NE(offerTrack, nullptr);
    auto packetizationConfig = std::make_shared<rtc::RtpPacketizationConfig>(1, "client", 0, 8000);
    offerTrack->setMediaHandler(std::make_shared<rtc::PCMURtpPacketizer>(std::move(packetizationConfig)));
    offerer->setLocalDescription();

    {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] { return !offerSdp.empty(); }));
    }
    EXPECT_NE(offerSdp.find("m=audio"), std::string::npos);
    EXPECT_EQ(offerSdp.find("opus"), std::string::npos);
    EXPECT_THROW(answerer.setRemoteDescription(offerSdp, offerType), std::invalid_argument);
}

TEST(WebRtcPeerConnectionTest, RejectsOpusOfferWithUnsupportedClockRateOrChannels) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    std::string offerSdp;
    CallbackScope callbacks;
    offerer.onLocalDescription(callbacks.wrap([&](const std::string& sdp, const std::string& /*type*/) {
        std::lock_guard<std::mutex> lock(mutex);
        offerSdp = sdp;
        condition.notify_all();
    }));
    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();
    {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] { return !offerSdp.empty(); }));
    }

    const std::string supportedRtpMap = "opus/48000/2";
    const size_t position = offerSdp.find(supportedRtpMap);
    ASSERT_NE(position, std::string::npos);
    for (const char* unsupportedRtpMap : {"opus/16000/2", "opus/48000/0", "opus/48000/3", "opus/48000/258", "opus/48000/2x"}) {
        std::string sdp = offerSdp;
        sdp.replace(position, supportedRtpMap.size(), unsupportedRtpMap);
        WebRtcPeerConnection answerer(rtc::Configuration{});
        EXPECT_THROW(answerer.setRemoteDescription(sdp, "offer"), std::invalid_argument) << unsupportedRtpMap;
    }
}

TEST(WebRtcPeerConnectionTest, DirectLibDataChannelPeersOpenAudioTracks) {
    auto offerer = std::make_shared<rtc::PeerConnection>(rtc::Configuration{});
    auto answerer = std::make_shared<rtc::PeerConnection>(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    std::shared_ptr<rtc::Track> answererRemoteTrack;
    CallbackScope callbacks;

    offerer->onLocalCandidate(callbacks.wrap([&](rtc::Candidate candidate) {
        answerer->addRemoteCandidate(rtc::Candidate(candidate.candidate(), candidate.mid()));
    }));
    answerer->onLocalCandidate(callbacks.wrap([&](rtc::Candidate candidate) {
        offerer->addRemoteCandidate(rtc::Candidate(candidate.candidate(), candidate.mid()));
    }));
    offerer->onLocalDescription(callbacks.wrap([&](rtc::Description description) {
        answerer->setRemoteDescription(rtc::Description(std::string(description), description.typeString()));
    }));
    answerer->onLocalDescription(callbacks.wrap([&](rtc::Description description) {
        offerer->setRemoteDescription(rtc::Description(std::string(description), description.typeString()));
    }));
    offerer->onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer->onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    answerer->onTrack(callbacks.wrap([&](std::shared_ptr<rtc::Track> track) {
        ASSERT_EQ(track->description().type(), "audio");
        track->setMediaHandler(std::make_shared<rtc::OpusRtpDepacketizer>());
        std::lock_guard<std::mutex> lock(mutex);
        answererRemoteTrack = std::move(track);
        condition.notify_all();
    }));
    offerer->onTrack([](std::shared_ptr<rtc::Track>) {});

    rtc::Description::Audio audio("audio", rtc::Description::Direction::SendOnly);
    audio.addOpusCodec(111);
    audio.addSSRC(1, "ovms-audio", "ovms-audio", "ovms-audio");
    auto track = offerer->addTrack(audio);
    auto packetizationConfig = std::make_shared<rtc::RtpPacketizationConfig>(1, "ovms", 111, 48000);
    track->setMediaHandler(std::make_shared<rtc::OpusRtpPacketizer>(std::move(packetizationConfig)));
    offerer->setLocalDescription();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected && answererRemoteTrack;
    }));
    lock.unlock();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while ((!track->isOpen() || !answererRemoteTrack->isOpen()) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_TRUE(track->isOpen());
    ASSERT_TRUE(answererRemoteTrack->isOpen());
}

TEST(WebRtcPeerConnectionTest, RejectsAudioSendBeforeTrackOpenOrOnReceiveOnlyTrack) {
    WebRtcPeerConnection receiveOnly(rtc::Configuration{});
    receiveOnly.addAudioTrack(rtc::Description::Direction::RecvOnly);
    rtc::FrameInfo frameInfo(0);
    frameInfo.payloadType = 111;
    EXPECT_FALSE(receiveOnly.sendAudioFrame(
        rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, frameInfo));

    WebRtcPeerConnection closed(rtc::Configuration{});
    closed.close();
    EXPECT_FALSE(closed.sendAudioFrame(
        rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, frameInfo));
}

TEST(WebRtcPeerConnectionTest, AnswerAdvertisesOutboundSsrcWithDifferingPeerSsrc) {
    auto offerer = std::make_shared<rtc::PeerConnection>(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    std::string localSdp;
    CallbackScope callbacks;

    offerer->onLocalDescription(callbacks.wrap([&](rtc::Description description) {
        answerer.setRemoteDescription(description);
    }));
    answerer.onLocalDescription(callbacks.wrap([&](const std::string& sdp, const std::string&) {
        std::lock_guard<std::mutex> lock(mutex);
        localSdp = sdp;
        condition.notify_all();
    }));

    rtc::Description::Audio audio("audio", rtc::Description::Direction::SendRecv);
    audio.addOpusCodec(111);
    audio.addSSRC(4242, "peer-audio", "peer-audio", "peer-audio");
    auto offerTrack = offerer->addTrack(audio);
    ASSERT_NE(offerTrack, nullptr);
    auto packetizationConfig = std::make_shared<rtc::RtpPacketizationConfig>(4242, "peer", 111, 48000);
    offerTrack->setMediaHandler(std::make_shared<rtc::OpusRtpPacketizer>(std::move(packetizationConfig)));
    offerer->setLocalDescription();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] { return !localSdp.empty(); }));
    EXPECT_NE(localSdp.find("a=ssrc:1"), std::string::npos);
}

TEST(WebRtcPeerConnectionTest, OfferContainsAudioSsrc) {
    WebRtcPeerConnection pc(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    std::string localSdp;
    CallbackScope callbacks;
    pc.onLocalDescription(callbacks.wrap([&](const std::string& sdp, const std::string&) {
        std::lock_guard<std::mutex> lock(mutex);
        localSdp = sdp;
        condition.notify_all();
    }));

    pc.addAudioTrack(rtc::Description::Direction::SendOnly);
    pc.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] { return !localSdp.empty(); }));
    EXPECT_NE(localSdp.find("a=ssrc:1"), std::string::npos);
}

TEST(WebRtcPeerConnectionTest, LocalPeersConnectBeforeFrameDelivery) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));

    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    EXPECT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected;
    }));
}

TEST(WebRtcPeerConnectionTest, RemoteAudioTrackIsCreated) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool trackReceived = false;
    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    answerer.onAudioTrack(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        trackReceived = true;
        condition.notify_all();
    }));

    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    EXPECT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return trackReceived;
    }));
}

TEST(WebRtcPeerConnectionTest, LocalAudioTrackReadiness) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    size_t localTrackOpenCallbacks = 0;
    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    offerer.onLocalAudioTrackOpen(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        ++localTrackOpenCallbacks;
        condition.notify_all();
    }));

    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected && localTrackOpenCallbacks == 1;
    }));
    lock.unlock();

    EXPECT_TRUE(offerer.isLocalAudioTrackOpen());
    offerer.onLocalAudioTrackOpen(callbacks.wrap([&] {
        std::lock_guard<std::mutex> callbackLock(mutex);
        ++localTrackOpenCallbacks;
        condition.notify_all();
    }));
    lock.lock();
    EXPECT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return localTrackOpenCallbacks == 2;
    }));
}

TEST(WebRtcPeerConnectionTest, EncodedAudioFrameCanBeSentAfterTrackOpens) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    bool answererAudioTrackReceived = false;
    bool answererAudioTrackOpen = false;
    size_t receivedFrameSize = 0;
    std::string answerSdp;

    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks, [&](const std::string& sdp) {
        std::lock_guard<std::mutex> lock(mutex);
        answerSdp = sdp;
    });
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onAudioTrack(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        answererAudioTrackReceived = true;
        condition.notify_all();
    }));
    answerer.onAudioTrackOpen(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        answererAudioTrackOpen = true;
        condition.notify_all();
    }));
    answerer.onAudioFrame(callbacks.wrap([&](rtc::binary data, rtc::FrameInfo) {
        std::lock_guard<std::mutex> lock(mutex);
        receivedFrameSize = data.size();
        condition.notify_all();
    }));
    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected && answererAudioTrackReceived;
    }));
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return answererAudioTrackOpen;
    }));
    ASSERT_NE(answerSdp.find("m=audio"), std::string::npos) << answerSdp;
    ASSERT_NE(answerSdp.find("a=recvonly"), std::string::npos) << answerSdp;
    lock.unlock();

    const auto readinessDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!offerer.isLocalAudioTrackOpen() && std::chrono::steady_clock::now() < readinessDeadline) {
        std::this_thread::yield();
    }
    ASSERT_TRUE(offerer.isLocalAudioTrackOpen());
    rtc::FrameInfo frameInfo(0);
    frameInfo.payloadType = 111;
    ASSERT_TRUE(offerer.sendAudioFrame(
        rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, frameInfo));

    lock.lock();
    EXPECT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return receivedFrameSize > 0;
    }));
}

TEST(WebRtcPeerConnectionTest, LocalTrackReadinessWithRemoteTrackCallback) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    bool answererAudioTrackReceived = false;
    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onAudioTrack(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        answererAudioTrackReceived = true;
        condition.notify_all();
    }));
    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected && answererAudioTrackReceived;
    }));
    lock.unlock();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!offerer.isLocalAudioTrackOpen() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(offerer.isLocalAudioTrackOpen());
}

TEST(WebRtcPeerConnectionTest, LocalPeersConnectAndExchangeAudioFrame) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    bool answererAudioTrackReceived = false;
    size_t receivedFrameSize = 0;

    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onAudioFrame(callbacks.wrap([&](rtc::binary data, rtc::FrameInfo) {
        std::lock_guard<std::mutex> lock(mutex);
        receivedFrameSize = data.size();
        condition.notify_all();
    }));
    answerer.onAudioTrack(callbacks.wrap([&] {
        std::lock_guard<std::mutex> lock(mutex);
        answererAudioTrackReceived = true;
        condition.notify_all();
    }));
    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected && answererAudioTrackReceived;
    })) << "offererConnected="
        << offererConnected << ", answererConnected=" << answererConnected << ", answererAudioTrackReceived=" << answererAudioTrackReceived;
    lock.unlock();

    const auto readinessDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!offerer.isLocalAudioTrackOpen() && std::chrono::steady_clock::now() < readinessDeadline) {
        std::this_thread::yield();
    }
    ASSERT_TRUE(offerer.isLocalAudioTrackOpen());

    rtc::FrameInfo frameInfo(0);
    frameInfo.payloadType = 111;
    ASSERT_TRUE(offerer.sendAudioFrame(
        rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, frameInfo));

    lock.lock();
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return receivedFrameSize > 0;
    }));
}

TEST(WebRtcPeerConnectionTest, LocalReceiveTracksDeliverReturnAudioWithCallerTimestamps) {
    const std::array<rtc::Description::Direction, 2> directions{
        rtc::Description::Direction::RecvOnly, rtc::Description::Direction::SendRecv};
    const std::array<uint32_t, 2> timestamps{960, 3840};
    for (const auto direction : directions) {
        std::mutex mutex;
        std::condition_variable condition;
        std::vector<uint32_t> receivedTimestamps;
        std::vector<uint32_t> receivedByAnswerer;
        bool localTrackOpen = false;
        bool remoteTrackOpen = false;
        WebRtcPeerConnection offerer(rtc::Configuration{});
        WebRtcPeerConnection answerer(rtc::Configuration{});
        CallbackScope callbacks;
        connectPeers(offerer, answerer, callbacks);
        offerer.onAudioFrame(callbacks.wrap([&](rtc::binary, rtc::FrameInfo info) {
            std::lock_guard<std::mutex> lock(mutex);
            receivedTimestamps.push_back(info.timestamp);
            condition.notify_all();
        }));
        offerer.onLocalAudioTrackOpen(callbacks.wrap([&] {
            std::lock_guard<std::mutex> lock(mutex);
            localTrackOpen = true;
            condition.notify_all();
        }));
        answerer.onAudioFrame(callbacks.wrap([&](rtc::binary, rtc::FrameInfo info) {
            std::lock_guard<std::mutex> lock(mutex);
            receivedByAnswerer.push_back(info.timestamp);
            condition.notify_all();
        }));
        answerer.onAudioTrackOpen(callbacks.wrap([&] {
            std::lock_guard<std::mutex> lock(mutex);
            remoteTrackOpen = true;
            condition.notify_all();
        }));
        offerer.addAudioTrack(direction);
        offerer.createOffer();

        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
            return localTrackOpen && remoteTrackOpen;
        }));
        lock.unlock();
        for (const uint32_t timestamp : timestamps) {
            rtc::FrameInfo info(timestamp);
            info.payloadType = 111;
            ASSERT_TRUE(answerer.sendAudioFrame(
                rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, info));
        }
        lock.lock();
        ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
            return receivedTimestamps.size() == timestamps.size();
        }));
        EXPECT_EQ(receivedTimestamps, (std::vector<uint32_t>{timestamps.begin(), timestamps.end()}));
        lock.unlock();
        if (direction == rtc::Description::Direction::SendRecv) {
            rtc::FrameInfo info(timestamps.front());
            info.payloadType = 111;
            ASSERT_TRUE(offerer.sendAudioFrame(
                rtc::binary{std::byte{0xF8}, std::byte{0xFF}, std::byte{0xFE}}, info));
            lock.lock();
            ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
                return !receivedByAnswerer.empty();
            }));
            EXPECT_EQ(receivedByAnswerer.front(), timestamps.front());
        }
    }
}

TEST(WebRtcPeerConnectionTest, DeliversDecodableOpusFramesWithTimestamp) {
    WebRtcPeerConnection offerer(rtc::Configuration{});
    WebRtcPeerConnection answerer(rtc::Configuration{});
    OpusAudioCodec codec(48000, 1);
    std::mutex mutex;
    std::condition_variable condition;
    bool offererConnected = false;
    bool answererConnected = false;
    bool trackReceived = false;
    rtc::binary processedOutput;
    rtc::FrameInfo processedInfo(0);

    CallbackScope callbacks;
    connectPeers(offerer, answerer, callbacks);
    offerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            offererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onStateChange(callbacks.wrap([&](rtc::PeerConnection::State state) {
        if (state == rtc::PeerConnection::State::Connected) {
            std::lock_guard<std::mutex> lock(mutex);
            answererConnected = true;
            condition.notify_all();
        }
    }));
    answerer.onAudioFrame(callbacks.wrap([&](rtc::binary data, rtc::FrameInfo info) {
        std::lock_guard<std::mutex> lock(mutex);
        processedOutput = std::move(data);
        processedInfo = info;
        trackReceived = true;
        condition.notify_all();
    }));

    offerer.addAudioTrack(rtc::Description::Direction::SendOnly);
    offerer.createOffer();

    std::unique_lock<std::mutex> lock(mutex);
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return offererConnected && answererConnected;
    }));
    lock.unlock();

    const auto readinessDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!offerer.isLocalAudioTrackOpen() && std::chrono::steady_clock::now() < readinessDeadline) {
        std::this_thread::yield();
    }
    ASSERT_TRUE(offerer.isLocalAudioTrackOpen());

    std::vector<float> input(OpusAudioCodec::FrameSamples, 0.25f);
    const auto encodedInput = codec.encode(input);
    rtc::binary inputFrame(encodedInput.size());
    for (size_t index = 0; index < encodedInput.size(); ++index) {
        inputFrame[index] = static_cast<std::byte>(encodedInput[index]);
    }
    rtc::FrameInfo inputInfo(960);
    inputInfo.payloadType = 111;
    ASSERT_TRUE(offerer.sendAudioFrame(std::move(inputFrame), inputInfo));

    lock.lock();
    ASSERT_TRUE(condition.wait_for(lock, std::chrono::seconds(5), [&] {
        return trackReceived;
    }));
    lock.unlock();

    std::vector<uint8_t> encodedOutput(processedOutput.size());
    for (size_t index = 0; index < processedOutput.size(); ++index) {
        encodedOutput[index] = std::to_integer<uint8_t>(processedOutput[index]);
    }
    const auto decodedOutput = codec.decode(encodedOutput);
    EXPECT_EQ(decodedOutput.size(), OpusAudioCodec::FrameSamples);
    EXPECT_EQ(processedInfo.timestamp, inputInfo.timestamp);
}
