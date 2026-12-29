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

#include <mutex>
#include <string>

#include "src/webrtc/webrtc_runtime_api.h"

namespace ovms {

// A loaded runtime is retained for process lifetime so outstanding sessions
// and callbacks cannot execute code from an unloaded library.
class WebRtcRuntimeLoader {
public:
    const OVMS_WebRtcRuntimeApi* load(std::string& error);
    const OVMS_WebRtcRuntimeApi* loadFromPathForTesting(const std::string& path, std::string& error);

private:
    const OVMS_WebRtcRuntimeApi* loadCandidate(const std::string& path, std::string& error, bool& notFound);
    std::mutex mutex_;
    const OVMS_WebRtcRuntimeApi* api_ = nullptr;
};

}  // namespace ovms
