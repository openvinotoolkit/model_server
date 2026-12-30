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

#include <cstddef>
#include <string_view>

namespace ovms {

// Installs handlers for fatal signals (SIGSEGV, SIGBUS, SIGFPE, SIGABRT) that print
// the servables being loaded at the time of the crash, the OpenVINO backend version and
// a backtrace to stderr, then re-raise the signal so the exit code and core dump are preserved.
void installFatalSignalHandlers();

// Async-signal-safe. Writes the OpenVINO backend version and the servables currently being loaded to stderr.
void writeFatalErrorContext();

// Registers a servable as "being loaded" for the lifetime of the object, so that a crash
// inside OpenVINO / GenAI native code can be attributed to it.
class ServableLoadingScope {
public:
    ServableLoadingScope(std::string_view kind, std::string_view name, std::string_view path);
    ~ServableLoadingScope();
    ServableLoadingScope(const ServableLoadingScope&) = delete;
    ServableLoadingScope& operator=(const ServableLoadingScope&) = delete;
    ServableLoadingScope(ServableLoadingScope&&) = delete;
    ServableLoadingScope& operator=(ServableLoadingScope&&) = delete;

private:
    size_t slotIndex;
};

}  // namespace ovms
