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
#include "webrtc_runtime_loader.hpp"

#include <filesystem>
#include <string>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

#include "src/logging.hpp"

namespace ovms {
namespace {
bool validApi(const OVMS_WebRtcRuntimeApi* api) {
    return api && api->abi_version == OVMS_WEBRTC_RUNTIME_ABI_VERSION &&
           api->struct_size >= sizeof(OVMS_WebRtcRuntimeApi) &&
           api->create_peer && api->close_peer && api->destroy_peer && api->add_audio_track &&
           api->create_offer && api->create_answer && api->set_remote_description && api->add_remote_candidate &&
           api->local_description && api->state && api->selected_candidates && api->is_local_audio_track_open && api->send_audio_frame &&
           api->send_data && api->create_codec && api->destroy_codec && api->encode_audio && api->decode_audio;
}
}  // namespace

const OVMS_WebRtcRuntimeApi* WebRtcRuntimeLoader::loadCandidate(const std::string& path, std::string& error, bool& notFound) {
    notFound = false;
#ifdef __linux__
    std::error_code filesystemError;
    const bool exists = std::filesystem::exists(path, filesystemError);
    if (filesystemError) {
        error = path + ": cannot inspect WebRTC runtime: " + filesystemError.message();
        return nullptr;
    }
    if (!exists) {
        notFound = true;
        error = path + ": WebRTC runtime not found";
        return nullptr;
    }
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* detail = dlerror();
        error = path + ": failed to load WebRTC runtime: " + (detail ? detail : "dynamic loader failed");
        return nullptr;
    }
    auto getApi = reinterpret_cast<OVMS_GetWebRtcRuntimeApiFn>(dlsym(handle, "OVMS_GetWebRtcRuntimeApi"));
    const auto* api = getApi ? getApi(OVMS_WEBRTC_RUNTIME_ABI_VERSION) : nullptr;
    if (!validApi(api)) {
        error = path + ": missing or incompatible WebRTC runtime API";
        dlclose(handle);
        return nullptr;
    }
    api_ = api;
    error.clear();
    SPDLOG_DEBUG("WebRTC runtime loaded from {}", path);
    return api_;
#else
    error = "WebRTC runtime loading is not supported on this platform";
    return nullptr;
#endif
}

const OVMS_WebRtcRuntimeApi* WebRtcRuntimeLoader::loadFromPathForTesting(const std::string& path, std::string& error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (api_) {
        error.clear();
        return api_;
    }
    bool notFound = false;
    return loadCandidate(path, error, notFound);
}

const OVMS_WebRtcRuntimeApi* WebRtcRuntimeLoader::load(std::string& error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (api_) {
        error.clear();
        return api_;
    }
#ifdef __linux__
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(&validApi), &info) || !info.dli_fname) {
        error = "Cannot determine the OVMS library directory for the WebRTC runtime";
        SPDLOG_WARN("{}", error);
        return nullptr;
    }
    const auto directory = std::filesystem::absolute(info.dli_fname).parent_path();
    constexpr const char* name = "libovms_webrtc.so";
    const std::vector<std::filesystem::path> candidates{
        directory / "lib" / name, directory.parent_path() / "lib" / name, directory / name,
        directory / "webrtc" / name};
    std::string searchedPaths;
    std::string failures;
    for (const auto& candidate : candidates) {
        if (!searchedPaths.empty())
            searchedPaths += ", ";
        searchedPaths += candidate.string();
        std::string detail;
        bool notFound = false;
        if (const auto* api = loadCandidate(candidate.string(), detail, notFound))
            return api;
        if (!notFound) {
            if (!failures.empty())
                failures += "; ";
            failures += detail;
        }
    }
    if (failures.empty())
        error = "WebRTC runtime not found in any of the locations: [" + searchedPaths + "]";
    else
        error = "WebRTC runtime is unavailable; searched locations: [" + searchedPaths + "]; errors: " + failures;
    SPDLOG_WARN("{}", error);
#else
    error = "WebRTC runtime loading is not supported on this platform";
#endif
    return nullptr;
}

}  // namespace ovms
