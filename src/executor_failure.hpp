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
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "absl/status/status.h"

namespace ovms {

// Process-wide record of executors that are in the failed state. The server reports itself as not live
// while it is not empty, because a failed executor cannot recover on its own.
// Entries stay after the failed executor (or its servable) is destroyed: the failed state ends only with reset()
// of the state that created it, or when the server is (re)started. A future reload can reuse reset() for this.
class ExecutorFailureRegistry {
    mutable std::mutex mutex;
    std::map<uint64_t, std::string> failures;
    uint64_t nextId{1};

public:
    static ExecutorFailureRegistry& instance() {
        static ExecutorFailureRegistry registry;
        return registry;
    }

    uint64_t add(std::string reason) {
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t id = nextId++;
        failures.emplace(id, std::move(reason));
        return id;
    }

    void remove(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex);
        failures.erase(id);
    }

    bool anyFailed() const {
        std::lock_guard<std::mutex> lock(mutex);
        return !failures.empty();
    }

    std::vector<std::string> reasons() const {
        std::lock_guard<std::mutex> lock(mutex);
        std::vector<std::string> result;
        for (const auto& [id, reason] : failures) {
            result.push_back(reason);
        }
        return result;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        failures.clear();
    }
};

class ExecutorFailureState {
    mutable std::mutex mutex;
    bool failed{false};
    std::string reason;
    uint64_t registryId{0};

public:
    // Returns true only for the call that moved the state from healthy to failed.
    bool markFailed(std::string failureReason) {
        std::lock_guard<std::mutex> lock(mutex);
        if (failed) {
            return false;
        }
        failed = true;
        reason = std::move(failureReason);
        registryId = ExecutorFailureRegistry::instance().add(reason);
        return true;
    }

    // Leaves the failed state and stops reporting it to the server liveness. Meant for a successful recovery.
    void reset() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!failed) {
            return;
        }
        ExecutorFailureRegistry::instance().remove(registryId);
        failed = false;
        reason.clear();
        registryId = 0;
    }

    bool isFailed() const {
        std::lock_guard<std::mutex> lock(mutex);
        return failed;
    }

    std::string getReason() const {
        std::lock_guard<std::mutex> lock(mutex);
        return reason;
    }
};

// Thrown to a caller that cannot use the exception-free request status (STT) when the executor has failed.
class ExecutorFailedError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Completes a request with failure. Safe to call for a request whose readySignal was already set.
template <typename Context>
void failRequest(Context& context) {
    context.success = false;
    context.executorFailed = true;
    try {
        context.readySignal.set_value();
    } catch (const std::future_error&) {
    }
    context.deltaChannel.signalComplete();
}

// Caller must hold the mutex guarding the queue.
template <typename Request>
size_t failQueuedRequests(std::queue<Request>& requests) {
    size_t failedRequests = 0;
    while (!requests.empty()) {
        failRequest(*requests.front());
        requests.pop();
        ++failedRequests;
    }
    return failedRequests;
}

// Status for a request that was completed with failure: unavailable if the executor itself failed.
template <typename Context>
absl::Status requestFailureStatus(const Context& context) {
    if (context.executorFailed) {
        return absl::UnavailableError("Request failed because the executor has failed");
    }
    return absl::InvalidArgumentError("Request processing failed, check its correctness.");
}

template <typename ExecutorWrapperT>
absl::Status executorFailedStatus(const ExecutorWrapperT& wrapper) {
    return absl::UnavailableError("Executor has failed: " + wrapper.failureReason());
}

inline void flushExecutorLogs(const std::shared_ptr<spdlog::logger>& logger) {
    if (logger) {
        logger->flush();
    }
    if (auto defaultLogger = spdlog::default_logger()) {
        defaultLogger->flush();
    }
}

// Marks the executor as failed and completes every queued and in-flight request with failure.
// Marking and draining happen under queueMutex, so a request that is added later observes the failed state.
// It does not depend on how the executor thread terminates.
template <typename Request>
size_t failExecutor(const std::shared_ptr<spdlog::logger>& logger, ExecutorFailureState& state, std::mutex& queueMutex,
    std::queue<Request>& requests, const std::string& reason) {
    size_t failedRequests = 0;
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        state.markFailed(reason);
        failedRequests = failQueuedRequests(requests);
    }
    if (logger) {
        SPDLOG_LOGGER_ERROR(logger, "Executor failed: {}. Failed {} pending requests, new requests will be rejected.", reason, failedRequests);
    }
    flushExecutorLogs(logger);
    return failedRequests;
}

// For executors without own request queue, whose in-flight requests are failed by the pipeline itself.
inline void failExecutor(const std::shared_ptr<spdlog::logger>& logger, ExecutorFailureState& state, const std::string& reason) {
    state.markFailed(reason);
    if (logger) {
        SPDLOG_LOGGER_ERROR(logger, "Executor failed: {}. New requests will be rejected.", reason);
    }
    flushExecutorLogs(logger);
}

}  // namespace ovms
