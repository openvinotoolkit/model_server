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
#include "fatal_signal_handler.hpp"

#include <array>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>

#ifdef __linux__
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#elif _WIN32
#include <io.h>
#include <windows.h>
#endif

#include "logging.hpp"
#include "ov_version.hpp"

namespace ovms {
namespace {
constexpr size_t MAX_TRACKED_LOADS = 16;
constexpr size_t MAX_DESCRIPTION_LENGTH = 1024;
constexpr int SLOT_FREE = 0;
constexpr int SLOT_WRITING = 1;
constexpr int SLOT_READY = 2;

struct LoadingSlot {
    std::atomic<int> state{SLOT_FREE};
    char description[MAX_DESCRIPTION_LENGTH];
};

// Global rather than thread_local: OpenVINO compiles models in its own worker threads,
// so the crashing thread is usually not the one that started loading.
std::array<LoadingSlot, MAX_TRACKED_LOADS> loadingSlots;
std::atomic<const char*> openvinoVersion{"unknown"};

void writeToStderr(const char* text) {
    const size_t length = std::strlen(text);
#ifdef __linux__
    ssize_t ret = write(STDERR_FILENO, text, length);
#elif _WIN32
    int ret = _write(_fileno(stderr), text, static_cast<unsigned int>(length));
#endif
    (void)ret;
}

#ifdef __linux__
const char* signalName(int signum) {
    switch (signum) {
    case SIGSEGV:
        return "SIGSEGV";
    case SIGBUS:
        return "SIGBUS";
    case SIGFPE:
        return "SIGFPE";
    case SIGABRT:
        return "SIGABRT";
    default:
        return "unknown";
    }
}

void onFatalSignal(int signum) {
    writeToStderr("Fatal signal ");
    writeToStderr(signalName(signum));
    writeToStderr(" received. Terminating.\n");
    writeFatalErrorContext();
    std::array<void*, 64> frames;
    const int depth = backtrace(frames.data(), static_cast<int>(frames.size()));
    backtrace_symbols_fd(frames.data(), depth, STDERR_FILENO);
    // SA_RESETHAND restored the default action; the re-raised signal is delivered once the handler returns.
    raise(signum);
}

void installHandlerIfDefault(int signum) {
    struct sigaction previous {};
    if (sigaction(signum, nullptr, &previous) != 0 || previous.sa_handler != SIG_DFL) {
        return;
    }
    struct sigaction action {};
    action.sa_handler = onFatalSignal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESETHAND;
    sigaction(signum, &action, nullptr);
}
#elif _WIN32
LONG WINAPI onUnhandledException(EXCEPTION_POINTERS* exceptionInfo) {
    char header[128];
    std::snprintf(header, sizeof(header), "Unhandled exception 0x%08lX. Terminating.\n",
        exceptionInfo != nullptr && exceptionInfo->ExceptionRecord != nullptr ? exceptionInfo->ExceptionRecord->ExceptionCode : 0UL);
    writeToStderr(header);
    writeFatalErrorContext();
    return EXCEPTION_CONTINUE_SEARCH;
}

void onAbort(int) {
    writeToStderr("Fatal signal SIGABRT received. Terminating.\n");
    writeFatalErrorContext();
}
#endif
}  // namespace

void writeFatalErrorContext() {
    writeToStderr("OpenVINO backend: ");
    writeToStderr(openvinoVersion.load(std::memory_order_relaxed));
    writeToStderr("\n");
    bool anyLoading = false;
    for (auto& slot : loadingSlots) {
        if (slot.state.load(std::memory_order_acquire) != SLOT_READY) {
            continue;
        }
        if (!anyLoading) {
            writeToStderr("Crash occurred while loading:\n");
            anyLoading = true;
        }
        writeToStderr("  ");
        writeToStderr(slot.description);
        writeToStderr("\n");
    }
    if (anyLoading) {
        writeToStderr("Check that the model was exported with an OpenVINO version not newer than the backend above and that its architecture is supported by this release and target device.\n");
    }
}

void installFatalSignalHandlers() {
    openvinoVersion.store(getOpenVINOVersion(), std::memory_order_relaxed);
#ifdef __linux__
    // First backtrace() call may load libgcc_s, which is not async-signal-safe; do it upfront.
    std::array<void*, 1> warmup;
    backtrace(warmup.data(), static_cast<int>(warmup.size()));
    installHandlerIfDefault(SIGSEGV);
    installHandlerIfDefault(SIGBUS);
    installHandlerIfDefault(SIGFPE);
    installHandlerIfDefault(SIGABRT);
#elif _WIN32
    SetUnhandledExceptionFilter(onUnhandledException);
    signal(SIGABRT, onAbort);
#endif
}

ServableLoadingScope::ServableLoadingScope(std::string_view kind, std::string_view name, std::string_view path) :
    slotIndex(MAX_TRACKED_LOADS) {
    // Make sure everything logged so far survives a crash during loading.
    spdlog::apply_all([](const std::shared_ptr<spdlog::logger>& logger) { logger->flush(); });
    for (size_t i = 0; i < loadingSlots.size(); ++i) {
        int expected = SLOT_FREE;
        if (!loadingSlots[i].state.compare_exchange_strong(expected, SLOT_WRITING, std::memory_order_acq_rel)) {
            continue;
        }
        std::snprintf(loadingSlots[i].description, MAX_DESCRIPTION_LENGTH, "%.*s: %.*s path: %.*s",
            static_cast<int>(kind.size()), kind.data(),
            static_cast<int>(name.size()), name.data(),
            static_cast<int>(path.size()), path.data());
        loadingSlots[i].state.store(SLOT_READY, std::memory_order_release);
        slotIndex = i;
        return;
    }
}

ServableLoadingScope::~ServableLoadingScope() {
    if (slotIndex < MAX_TRACKED_LOADS) {
        loadingSlots[slotIndex].state.store(SLOT_FREE, std::memory_order_release);
    }
}

}  // namespace ovms
