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
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OVMS_WEBRTC_RUNTIME_ABI_VERSION 1u

typedef struct OVMS_WebRtcPeer OVMS_WebRtcPeer;
typedef struct OVMS_WebRtcCodec OVMS_WebRtcCodec;

typedef struct {
    // Both zero selects the runtime's default port range.
    uint16_t port_range_begin;
    uint16_t port_range_end;
} OVMS_WebRtcPeerConfig;

typedef enum {
    OVMS_WEBRTC_NEW,
    OVMS_WEBRTC_CONNECTING,
    OVMS_WEBRTC_CONNECTED,
    OVMS_WEBRTC_DISCONNECTED,
    OVMS_WEBRTC_FAILED,
    OVMS_WEBRTC_CLOSED
} OVMS_WebRtcState;

typedef enum {
    OVMS_WEBRTC_SEND_ONLY,
    OVMS_WEBRTC_RECEIVE_ONLY,
    OVMS_WEBRTC_SEND_RECEIVE
} OVMS_WebRtcDirection;

typedef enum {
    OVMS_WEBRTC_LOG_TRACE,
    OVMS_WEBRTC_LOG_DEBUG,
    OVMS_WEBRTC_LOG_INFO,
    OVMS_WEBRTC_LOG_WARNING,
    OVMS_WEBRTC_LOG_ERROR
} OVMS_WebRtcLogLevel;

// The message is borrowed, unformatted and not NUL-terminated. The callback runs
// on runtime threads, one call at a time, and must not call into the runtime.
typedef void (*OVMS_WebRtcLogCallback)(void* context, OVMS_WebRtcLogLevel level, const char* message, size_t size);

// Callback arguments are borrowed and are valid only until the callback returns.
// Callbacks can run concurrently on runtime threads and must not throw exceptions.
// close_peer and destroy_peer must not be called from a callback for that peer.
// Callers must serialize peer destruction with all operations on the same peer.
// A successful close or destroy waits for callbacks to finish and prevents new ones.
typedef struct {
    void (*local_description)(void* context, const char* sdp, const char* type);
    void (*local_candidate)(void* context, const char* candidate, const char* mid);
    void (*state_changed)(void* context, OVMS_WebRtcState state);
    void (*gathering_complete)(void* context);
    void (*audio_frame)(void* context, const uint8_t* data, size_t size,
        uint32_t timestamp, uint8_t payload_type, int has_timestamp_seconds, double timestamp_seconds);
    void (*audio_track)(void* context);
    void (*audio_track_open)(void* context);
    void (*local_audio_track_open)(void* context);
    void (*data_channel)(void* context, uint64_t channel_id, const char* label);
    void (*data_channel_open)(void* context, uint64_t channel_id);
    void (*data_message)(void* context, uint64_t channel_id, const uint8_t* data, size_t size, int is_text);
} OVMS_WebRtcCallbacks;

// On success, create_peer and create_codec return handles owned by the caller.
// Release them exactly once with destroy_peer and destroy_codec, respectively.
// close_peer stops peer activity but does not release its handle. Handles must
// not be used after their matching destroy function returns.
// Operations return zero on success, otherwise a nonzero value and a diagnostic
// in the caller-owned error buffer. No runtime-owned buffers cross the boundary.
// String queries include the terminating NUL in their required sizes. A query
// with insufficient space reports the required size and returns an error.
// The runtime is silent until set_logger routes its diagnostics at or above the
// given level to a callback; a null callback silences it again.
typedef struct OVMS_WebRtcRuntimeApi {
    uint32_t abi_version;
    size_t struct_size;
    int (*set_logger)(OVMS_WebRtcLogCallback, void*, OVMS_WebRtcLogLevel, char*, size_t);
    int (*create_peer)(const OVMS_WebRtcPeerConfig*, const OVMS_WebRtcCallbacks*, void*, OVMS_WebRtcPeer**, char*, size_t);
    int (*close_peer)(OVMS_WebRtcPeer*, char*, size_t);
    int (*destroy_peer)(OVMS_WebRtcPeer*, char*, size_t);
    int (*add_audio_track)(OVMS_WebRtcPeer*, OVMS_WebRtcDirection, char*, size_t);
    int (*create_offer)(OVMS_WebRtcPeer*, char*, size_t);
    int (*create_answer)(OVMS_WebRtcPeer*, char*, size_t);
    int (*set_remote_description)(OVMS_WebRtcPeer*, const char*, const char*, char*, size_t);
    int (*add_remote_candidate)(OVMS_WebRtcPeer*, const char*, const char*, char*, size_t);
    int (*local_description)(OVMS_WebRtcPeer*, char*, size_t, size_t*, char*, size_t);
    int (*state)(OVMS_WebRtcPeer*, OVMS_WebRtcState*, char*, size_t);
    int (*selected_candidates)(OVMS_WebRtcPeer*, char*, size_t, size_t*, char*, size_t, size_t*, char*, size_t);
    int (*is_local_audio_track_open)(OVMS_WebRtcPeer*, int*, char*, size_t);
    int (*send_audio_frame)(OVMS_WebRtcPeer*, const uint8_t*, size_t, uint32_t, uint8_t, char*, size_t);
    int (*send_data)(OVMS_WebRtcPeer*, uint64_t, const uint8_t*, size_t, int, char*, size_t);
    int (*create_codec)(uint32_t, size_t, OVMS_WebRtcCodec**, char*, size_t);
    void (*destroy_codec)(OVMS_WebRtcCodec*);
    int (*encode_audio)(OVMS_WebRtcCodec*, const float*, size_t, uint8_t*, size_t, size_t*, char*, size_t);
    int (*decode_audio)(OVMS_WebRtcCodec*, const uint8_t*, size_t, float*, size_t, size_t*, char*, size_t);
} OVMS_WebRtcRuntimeApi;

typedef const OVMS_WebRtcRuntimeApi* (*OVMS_GetWebRtcRuntimeApiFn)(uint32_t);

#ifdef __cplusplus
}
#endif
