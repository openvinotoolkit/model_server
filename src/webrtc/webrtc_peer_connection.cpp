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
#include "webrtc_peer_connection.hpp"

#include "src/logging.hpp"
#include "codecs/opus_audio_codec.hpp"
#include "rtp_packetization_config_utils.hpp"

#include <chrono>
#include <atomic>
#include <array>
#include <cstddef>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <charconv>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

#include <rtc/rtpdepacketizer.hpp>
#include <rtc/rtppacketizer.hpp>

namespace ovms {

namespace {
constexpr uint32_t kOutboundAudioSsrc = 1;
constexpr uint8_t kOpusChannels = static_cast<uint8_t>(OpusAudioCodec::MaxChannels);
constexpr uint64_t kOutboundDebugLogPacketInterval = 50;
constexpr uint32_t kMillisecondsPerSecond = 1000;
constexpr char kAudioMediaType[] = "audio";
constexpr char kAudioStreamName[] = "ovms";
constexpr char kAudioTrackName[] = "ovms-audio";
enum class AudioCodec : uint8_t {
    Opus,
};
enum class AudioPayloadType : uint8_t {
    Opus = 111,
};

constexpr std::string_view audioCodecName(AudioCodec codec) {
    switch (codec) {
    case AudioCodec::Opus:
        return "opus";
    }
    return "unknown";
}

void onTrackOpen(const std::shared_ptr<rtc::Track>& track, std::function<void()> callback) {
    const auto reported = std::make_shared<std::atomic<bool>>(false);
    const auto reportOpen = [reported, callback = std::move(callback)] {
        if (!reported->exchange(true))
            callback();
    };
    track->onOpen(reportOpen);
    if (track->isOpen())
        reportOpen();
}

struct NegotiatedAudioCodec {
    AudioCodec codec;
    uint8_t payloadType;
    uint32_t clockRate;
    uint8_t channels;
};

bool isOpusFormat(std::string_view format) {
    const std::string_view opus = audioCodecName(AudioCodec::Opus);
    return std::equal(format.begin(), format.end(), opus.begin(), opus.end(), [](unsigned char actual, char expected) {
        return std::tolower(actual) == expected;
    });
}

std::optional<uint8_t> parseOpusChannels(const std::string& encodingParameters) {
    if (encodingParameters.empty())
        return static_cast<uint8_t>(OpusAudioCodec::Channels);
    unsigned int channels = 0;
    const char* const end = encodingParameters.data() + encodingParameters.size();
    const auto [parsedEnd, parseError] = std::from_chars(encodingParameters.data(), end, channels);
    if (parseError != std::errc{} || parsedEnd != end || channels == 0 || channels > OpusAudioCodec::MaxChannels)
        return std::nullopt;
    return static_cast<uint8_t>(channels);
}

// Empty unless the mapping is Opus with the clock rate and channel count this transport can handle.
std::optional<NegotiatedAudioCodec> toNegotiatedAudioCodec(const rtc::Description::Media::RtpMap& rtpMap) {
    if (!isOpusFormat(rtpMap.format) || rtpMap.clockRate != static_cast<int>(OpusAudioCodec::SampleRate))
        return std::nullopt;
    const auto channels = parseOpusChannels(rtpMap.encParams);
    if (!channels)
        return std::nullopt;
    return NegotiatedAudioCodec{AudioCodec::Opus, static_cast<uint8_t>(rtpMap.payloadType),
        OpusAudioCodec::SampleRate, *channels};
}

std::optional<NegotiatedAudioCodec> findNegotiatedAudioCodec(const rtc::Description::Media& description) {
    for (const int payloadType : description.payloadTypes()) {
        const auto* rtpMap = description.rtpMap(payloadType);
        if (rtpMap == nullptr)
            continue;
        if (const auto codec = toNegotiatedAudioCodec(*rtpMap))
            return codec;
    }
    return std::nullopt;
}

void validateRemoteAudioCodecs(const rtc::Description& description) {
    for (size_t index = 0; index < description.mediaCount(); ++index) {
        const auto media = description.media(index);
        const auto* mediaDescription = std::get_if<const rtc::Description::Media*>(&media);
        if (mediaDescription == nullptr)
            continue;
        const auto& audio = **mediaDescription;
        if (audio.type() != kAudioMediaType || audio.isRemoved() ||
            audio.direction() == rtc::Description::Direction::Inactive) {
            continue;
        }
        if (!findNegotiatedAudioCodec(audio)) {
            throw std::invalid_argument("No supported audio codec in remote SDP; only Opus is supported");
        }
    }
}

std::shared_ptr<rtc::RtpPacketizer> createOpusPacketizer(
    const std::shared_ptr<rtc::RtpPacketizationConfig>& packetizationConfig) {
    return std::make_shared<rtc::OpusRtpPacketizer>(packetizationConfig);
}

std::shared_ptr<rtc::RtpDepacketizer> createOpusDepacketizer(uint32_t clockRate) {
    return std::make_shared<rtc::OpusRtpDepacketizer>(clockRate);
}

std::string utcTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % kMillisecondsPerSecond;
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm utcTime{};
    gmtime_r(&time, &utcTime);

    std::ostringstream timestamp;
    timestamp << std::put_time(&utcTime, "%Y-%m-%dT%H:%M:%S")
              << '.' << std::setfill('0') << std::setw(3) << milliseconds.count() << 'Z';
    return timestamp.str();
}

const char* toString(rtc::PeerConnection::State state) {
    switch (state) {
    case rtc::PeerConnection::State::New:
        return "New";
    case rtc::PeerConnection::State::Connecting:
        return "Connecting";
    case rtc::PeerConnection::State::Connected:
        return "Connected";
    case rtc::PeerConnection::State::Disconnected:
        return "Disconnected";
    case rtc::PeerConnection::State::Failed:
        return "Failed";
    case rtc::PeerConnection::State::Closed:
        return "Closed";
    default:
        return "Unknown";
    }
}
}  // namespace

struct OutboundFrameState;

struct WebRtcPeerConnection::TrackState {
    std::mutex mutex;
    std::mutex sendMutex;
    std::shared_ptr<rtc::Track> audioTrack;
    // Retained until peer teardown; repeated renegotiation should remove closed or replaced tracks.
    std::vector<std::shared_ptr<rtc::Track>> remoteAudioTracks;
    bool callbacksConfigured = false;
    bool callbacksActive = true;
    AudioFrameCallback frameCallback;
    AudioTrackCallback trackCallback;
    AudioTrackOpenCallback trackOpenCallback;
    AudioTrackOpenCallback localTrackOpenCallback;
    uint64_t outboundPacketNumber = 0;
    std::shared_ptr<rtc::RtpPacketizationConfig> outboundConfig;
    AudioCodec outboundCodec = AudioCodec::Opus;
    uint8_t outboundPayloadType = 0;
    uint32_t outboundClockRate = 0;
    uint8_t outboundChannels = 0;
    static std::shared_ptr<TrackState> lockActive(const std::weak_ptr<TrackState>& weakTracks);

    static void configureRemoteAudioTrack(const std::shared_ptr<TrackState>& tracks,
        const std::shared_ptr<rtc::Track>& track);
    static std::optional<OutboundFrameState> prepareOutboundFrame(
        const std::shared_ptr<TrackState>& tracks, rtc::FrameInfo& info);
    static void forwardAudioFrames(const std::shared_ptr<TrackState>& tracks, const std::shared_ptr<rtc::Track>& track,
        const NegotiatedAudioCodec& codec) {
        const std::weak_ptr<TrackState> weakTracks = tracks;
        track->onFrame([weakTracks, codec](rtc::binary data, rtc::FrameInfo info) {
            const auto current = TrackState::lockActive(weakTracks);
            if (!current)
                return;
            AudioFrameCallback callback;
            {
                std::lock_guard<std::mutex> lock(current->mutex);
                callback = current->frameCallback;
            }
            SPDLOG_LOGGER_TRACE(webrtc_logger,
                "Inbound audio packet: codec={}, payload_type={}, clock_rate={}, channels={}, bytes={}, "
                "rtp_timestamp={}, timestamp_seconds={}",
                audioCodecName(codec.codec), codec.payloadType, codec.clockRate, codec.channels, data.size(), info.timestamp,
                info.timestampSeconds ? info.timestampSeconds->count() : -1);
            if (callback)
                callback(std::move(data), info);
        });
    }
};

std::shared_ptr<WebRtcPeerConnection::TrackState> WebRtcPeerConnection::TrackState::lockActive(
    const std::weak_ptr<TrackState>& weakTracks) {
    const auto tracks = weakTracks.lock();
    if (!tracks)
        return nullptr;
    std::lock_guard<std::mutex> lock(tracks->mutex);
    return tracks->callbacksActive ? tracks : nullptr;
}

WebRtcPeerConnection::WebRtcPeerConnection(rtc::Configuration configuration) :
    peerConnection_(std::make_shared<rtc::PeerConnection>(std::move(configuration))),
    tracks_(std::make_shared<TrackState>()) {
    peerConnection_->onStateChange([](rtc::PeerConnection::State state) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "PeerConnection state changed: {}", toString(state));
    });
}

WebRtcPeerConnection::~WebRtcPeerConnection() {
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->callbacksActive = false;
    }
    try {
        peerConnection_->close();
    } catch (const std::exception& e) {
        SPDLOG_LOGGER_ERROR(webrtc_logger, "Failed to close peer connection: {}", e.what());
    }
    peerConnection_.reset();
}

void WebRtcPeerConnection::onLocalDescription(DescriptionCallback callback) {
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onLocalDescription([weakTracks, callback](rtc::Description description) {
        if (!TrackState::lockActive(weakTracks))
            return;
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Local description created, type: {}", description.typeString());
        callback(std::string(description), description.typeString());
    });
}

void WebRtcPeerConnection::onLocalCandidate(CandidateCallback callback) {
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onLocalCandidate([weakTracks, callback](rtc::Candidate candidate) {
        if (!TrackState::lockActive(weakTracks))
            return;
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Local ICE candidate gathered, mid: {}, candidate: {}", candidate.mid(), candidate.candidate());
        callback(candidate.candidate(), candidate.mid());
    });
}

void WebRtcPeerConnection::onStateChange(StateCallback callback) {
    // libdatachannel keeps a single onStateChange handler, so wrap the caller's
    // callback to preserve the constructor's debug logging.
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onStateChange([weakTracks, callback](rtc::PeerConnection::State state) {
        if (!TrackState::lockActive(weakTracks))
            return;
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "PeerConnection state changed: {}", toString(state));
        callback(state);
    });
}

void WebRtcPeerConnection::onAudioFrame(AudioFrameCallback callback) {
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->frameCallback = std::move(callback);
    }
    configureAudioTrackCallbacks();
}

void WebRtcPeerConnection::onAudioTrackOpen(AudioTrackOpenCallback callback) {
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->trackOpenCallback = std::move(callback);
    }
    configureAudioTrackCallbacks();
}

void WebRtcPeerConnection::onAudioTrack(AudioTrackCallback callback) {
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->trackCallback = std::move(callback);
    }
    configureAudioTrackCallbacks();
}

void WebRtcPeerConnection::onLocalAudioTrackOpen(AudioTrackOpenCallback callback) {
    std::shared_ptr<rtc::Track> track;
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->localTrackOpenCallback = callback;
        track = tracks_->audioTrack;
    }
    if (track) {
        onTrackOpen(track, std::move(callback));
    }
}

void WebRtcPeerConnection::onDataChannel(DataChannelCallback callback) {
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onDataChannel([weakTracks, callback](std::shared_ptr<rtc::DataChannel> channel) {
        if (!TrackState::lockActive(weakTracks))
            return;
        callback(std::move(channel));
    });
}

void WebRtcPeerConnection::onGatheringComplete(GatheringCompleteCallback callback) {
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onGatheringStateChange([weakTracks, callback](rtc::PeerConnection::GatheringState state) {
        if (!TrackState::lockActive(weakTracks))
            return;
        if (state == rtc::PeerConnection::GatheringState::Complete) {
            SPDLOG_LOGGER_DEBUG(webrtc_logger, "Local ICE candidate gathering complete");
            callback();
        }
    });
}

bool WebRtcPeerConnection::isLocalAudioTrackOpen() const {
    std::lock_guard<std::mutex> lock(tracks_->mutex);
    return tracks_->audioTrack && tracks_->audioTrack->isOpen();
}

std::string WebRtcPeerConnection::localDescriptionSdp() const {
    const auto description = peerConnection_->localDescription();
    return description ? std::string(*description) : std::string{};
}

void WebRtcPeerConnection::close() {
    peerConnection_->close();
}

void WebRtcPeerConnection::TrackState::configureRemoteAudioTrack(
    const std::shared_ptr<WebRtcPeerConnection::TrackState>& tracks,
    const std::shared_ptr<rtc::Track>& track) {
    if (track->description().type() != kAudioMediaType) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Ignoring non-audio track, mid: {}", track->mid());
        return;
    }
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Received remote audio track, mid: {}", track->mid());
    auto trackDescription = track->description();
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Negotiated remote audio track: mid={}, type={}, description:\n{}",
        track->mid(), trackDescription.type(), std::string(trackDescription));

    for (const int payloadType : trackDescription.payloadTypes()) {
        const auto* rtpMap = trackDescription.rtpMap(payloadType);
        if (rtpMap != nullptr && !toNegotiatedAudioCodec(*rtpMap))
            trackDescription.removeRtpMap(payloadType);
    }
    if (trackDescription.direction() == rtc::Description::Direction::SendOnly ||
        trackDescription.direction() == rtc::Description::Direction::SendRecv) {
        trackDescription.clearSSRCs();
        trackDescription.addSSRC(kOutboundAudioSsrc, kAudioTrackName, kAudioTrackName, kAudioTrackName);
    }
    track->setDescription(trackDescription);

    const auto negotiatedCodec = findNegotiatedAudioCodec(trackDescription);
    const auto midExtensionId = findOutboundMidExtensionId(trackDescription);
    if (!negotiatedCodec) {
        SPDLOG_LOGGER_ERROR(webrtc_logger, "No supported negotiated audio codec found for mid={}", track->mid());
        return;
    }
    SPDLOG_LOGGER_DEBUG(webrtc_logger,
        "negotiated_audio_codec={} payload_type={} clock_rate={} channels={} mid_extension_id={}",
        audioCodecName(negotiatedCodec->codec), negotiatedCodec->payloadType, negotiatedCodec->clockRate, negotiatedCodec->channels,
        midExtensionId ? std::to_string(*midExtensionId) : "unavailable");

    AudioTrackCallback trackCallback;
    AudioFrameCallback frameCallback;
    AudioTrackOpenCallback trackOpenCallback;
    {
        std::lock_guard<std::mutex> lock(tracks->mutex);
        tracks->remoteAudioTracks.push_back(track);
        trackCallback = tracks->trackCallback;
        frameCallback = tracks->frameCallback;
        trackOpenCallback = tracks->trackOpenCallback;
    }
    if (trackCallback)
        trackCallback();

    const auto packetizationConfig = createAudioRtpPacketizationConfig(
        trackDescription, track->mid(), kOutboundAudioSsrc,
        negotiatedCodec->payloadType, negotiatedCodec->clockRate);
    auto packetizer = packetizationConfig
                          ? createOpusPacketizer(packetizationConfig)
                          : nullptr;
    if (packetizationConfig) {
        std::lock_guard<std::mutex> lock(tracks->mutex);
        tracks->outboundConfig = packetizationConfig;
        tracks->outboundCodec = negotiatedCodec->codec;
        tracks->outboundPayloadType = negotiatedCodec->payloadType;
        tracks->outboundClockRate = negotiatedCodec->clockRate;
        tracks->outboundChannels = negotiatedCodec->channels;
    }
    if (frameCallback && packetizer) {
        auto depacketizer = createOpusDepacketizer(negotiatedCodec->clockRate);
        depacketizer->addToChain(std::move(packetizer));
        track->setMediaHandler(depacketizer);
        WebRtcPeerConnection::TrackState::forwardAudioFrames(tracks, track, *negotiatedCodec);
    } else if (packetizer) {
        track->setMediaHandler(packetizer);
    }
    if (trackOpenCallback) {
        onTrackOpen(track, [mid = track->mid(), callback = std::move(trackOpenCallback)] {
            SPDLOG_LOGGER_DEBUG(webrtc_logger, "Remote audio track opened, mid: {}", mid);
            callback();
        });
    }
}

void WebRtcPeerConnection::configureAudioTrackCallbacks() {
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        if (tracks_->callbacksConfigured)
            return;
        tracks_->callbacksConfigured = true;
    }
    const std::weak_ptr<TrackState> weakTracks = tracks_;
    peerConnection_->onTrack([weakTracks](std::shared_ptr<rtc::Track> track) {
        const auto tracks = weakTracks.lock();
        if (!tracks)
            return;
        TrackState::configureRemoteAudioTrack(tracks, track);
    });
}

void WebRtcPeerConnection::addAudioTrack(rtc::Description::Direction direction) {
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Adding local audio track, direction: {}", static_cast<int>(direction));
    constexpr uint8_t opusPayloadType = static_cast<uint8_t>(AudioPayloadType::Opus);
    rtc::Description::Audio audio(kAudioMediaType, direction);
    audio.addOpusCodec(opusPayloadType);
    audio.addSSRC(kOutboundAudioSsrc, kAudioTrackName, kAudioTrackName, kAudioTrackName);
    auto track = peerConnection_->addTrack(audio);
    auto packetizationConfig = std::make_shared<rtc::RtpPacketizationConfig>(
        kOutboundAudioSsrc, kAudioStreamName, opusPayloadType, OpusAudioCodec::SampleRate);
    auto packetizer = std::make_shared<rtc::OpusRtpPacketizer>(packetizationConfig);
    if (direction == rtc::Description::Direction::RecvOnly || direction == rtc::Description::Direction::SendRecv) {
        auto depacketizer = std::make_shared<rtc::OpusRtpDepacketizer>(OpusAudioCodec::SampleRate);
        depacketizer->addToChain(std::move(packetizer));
        track->setMediaHandler(depacketizer);
        TrackState::forwardAudioFrames(tracks_, track,
            {AudioCodec::Opus, opusPayloadType, OpusAudioCodec::SampleRate, kOpusChannels});
    } else {
        track->setMediaHandler(packetizer);
    }
    AudioTrackOpenCallback callback;
    {
        std::lock_guard<std::mutex> lock(tracks_->mutex);
        tracks_->audioTrack = track;
        tracks_->outboundConfig = packetizationConfig;
        tracks_->outboundCodec = AudioCodec::Opus;
        tracks_->outboundPayloadType = opusPayloadType;
        tracks_->outboundClockRate = OpusAudioCodec::SampleRate;
        tracks_->outboundChannels = kOpusChannels;
        callback = tracks_->localTrackOpenCallback;
    }
    if (callback) {
        onTrackOpen(track, std::move(callback));
    }
}

void WebRtcPeerConnection::createOffer() {
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Creating local SDP offer");
    peerConnection_->setLocalDescription();
}

void WebRtcPeerConnection::createAnswer() {
    // With auto-negotiation enabled libdatachannel already answers inside setRemoteDescription();
    // calling setLocalDescription() again in Stable state would start an unwanted renegotiation offer.
    if (peerConnection_->signalingState() != rtc::PeerConnection::SignalingState::HaveRemoteOffer) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Local SDP answer already created");
        return;
    }
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Creating local SDP answer");
    peerConnection_->setLocalDescription(rtc::Description::Type::Answer);
}

struct OutboundFrameState {
    std::shared_ptr<rtc::Track> track;
    std::shared_ptr<rtc::RtpPacketizationConfig> packetizationConfig;
    AudioCodec codec;
    uint8_t payloadType;
    uint32_t clockRate;
    uint8_t channels;
    uint64_t packetNumber;
};

std::optional<OutboundFrameState> WebRtcPeerConnection::TrackState::prepareOutboundFrame(
    const std::shared_ptr<WebRtcPeerConnection::TrackState>& tracks,
    rtc::FrameInfo& info) {
    std::lock_guard<std::mutex> lock(tracks->mutex);
    const auto track = tracks->audioTrack
                           ? tracks->audioTrack
                           : (tracks->remoteAudioTracks.empty() ? nullptr : tracks->remoteAudioTracks.back());
    // Rejections are returned to the caller and can repeat for every frame, so they stay at debug.
    if (!track) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Cannot send audio frame, no local or remote audio track available");
        return std::nullopt;
    }
    if (!track->isOpen()) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Cannot send audio frame, audio track is not open");
        return std::nullopt;
    }
    const rtc::Description::Direction direction = track->direction();
    if (direction == rtc::Description::Direction::RecvOnly || direction == rtc::Description::Direction::Inactive) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger, "Cannot send audio frame on receive-only or inactive audio track");
        return std::nullopt;
    }
    const uint64_t packetNumber = ++tracks->outboundPacketNumber;
    if (tracks->outboundCodec == AudioCodec::Opus && tracks->outboundClockRate == OpusAudioCodec::SampleRate)
        info.payloadType = tracks->outboundPayloadType;
    return OutboundFrameState{track, tracks->outboundConfig, tracks->outboundCodec,
        tracks->outboundPayloadType, tracks->outboundClockRate, tracks->outboundChannels, packetNumber};
}

void logOutboundFrame(const OutboundFrameState& state, const rtc::binary& data, const rtc::FrameInfo& info) {
    if (webrtc_logger->should_log(spdlog::level::trace)) {
        std::ostringstream hexPayload;
        hexPayload << std::hex << std::setfill('0');
        for (const auto byte : data)
            hexPayload << std::setw(2) << static_cast<unsigned int>(std::to_integer<uint8_t>(byte));
        SPDLOG_LOGGER_TRACE(webrtc_logger,
            "Outbound audio packet: utc_timestamp={}, send_packet_number={}, codec={}, payload_type={}, clock_rate={}, channels={}, "
            "ssrc={}, bytes={}, hex={}, rtp_timestamp={}, timestamp_seconds={}",
            utcTimestamp(), state.packetNumber, audioCodecName(state.codec), info.payloadType, state.clockRate, state.channels,
            kOutboundAudioSsrc, data.size(), hexPayload.str(), info.timestamp,
            info.timestampSeconds ? info.timestampSeconds->count() : -1);
    }
    if (state.packetizationConfig && state.packetNumber % kOutboundDebugLogPacketInterval == 0) {
        SPDLOG_LOGGER_DEBUG(webrtc_logger,
            "outbound_rtp_pre_srtp: codec={} payload_type={} clock_rate={} channels={} ssrc={} sequence={} timestamp={} payload_bytes={}",
            audioCodecName(state.codec), state.payloadType, state.clockRate, state.channels,
            state.packetizationConfig->ssrc, state.packetizationConfig->sequenceNumber,
            state.packetizationConfig->timestamp, data.size());
    }
}

bool WebRtcPeerConnection::sendAudioFrame(rtc::binary data, rtc::FrameInfo info) {
    std::lock_guard<std::mutex> sendLock(tracks_->sendMutex);
    const auto state = TrackState::prepareOutboundFrame(tracks_, info);
    if (!state)
        return false;
    logOutboundFrame(*state, data, info);
    state->track->sendFrame(std::move(data), info);
    return true;
}

void WebRtcPeerConnection::setRemoteDescription(const std::string& sdp, const std::string& type) {
    setRemoteDescription(rtc::Description(sdp, type));
}

void WebRtcPeerConnection::setRemoteDescription(const rtc::Description& description) {
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Setting remote description, type: {}", description.typeString());
    validateRemoteAudioCodecs(description);
    configureAudioTrackCallbacks();
    peerConnection_->setRemoteDescription(description);
}

void WebRtcPeerConnection::addRemoteCandidate(const std::string& candidate, const std::string& mid) {
    SPDLOG_LOGGER_DEBUG(webrtc_logger, "Adding remote ICE candidate, mid: {}, candidate: {}", mid, candidate);
    peerConnection_->addRemoteCandidate(rtc::Candidate(candidate, mid));
}

rtc::PeerConnection::State WebRtcPeerConnection::state() const {
    return peerConnection_->state();
}

bool WebRtcPeerConnection::getSelectedCandidatePair(rtc::Candidate& local, rtc::Candidate& remote) {
    return peerConnection_->getSelectedCandidatePair(&local, &remote);
}

}  // namespace ovms
