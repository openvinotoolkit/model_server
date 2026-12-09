// Copyright (c) 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace ovms {

constexpr int32_t DEFAULT_EXECUTION_PRIORITY = 5;

// Shared, live-updatable priority of one servable; config reloads update it in place.
using ExecutionPriorityHandle = std::shared_ptr<const std::atomic<int32_t>>;

inline int32_t loadExecutionPriority(const ExecutionPriorityHandle& handle) {
    return handle ? handle->load(std::memory_order_relaxed) : DEFAULT_EXECUTION_PRIORITY;
}

std::string canonicalExecutionDevice(const std::string& device);

class DeviceExecutionRegistry {
public:
    class AdmissionGuard;
    class Cancellation;

    DeviceExecutionRegistry() = default;
    AdmissionGuard acquire(const std::string& device, int32_t priority);
    // Returns std::nullopt when cancelled before admission; the queued entry is removed.
    std::optional<AdmissionGuard> acquire(const std::string& device, int32_t priority, Cancellation& cancellation);

    void setPriority(const std::string& servableName, int32_t priority);
    ExecutionPriorityHandle getPriorityHandle(const std::string& servableName);
    bool shouldPause(const std::string& device, int32_t priority) const;
    // Returns false when cancelled before higher-priority work drained.
    bool waitUntilAllowed(const std::string& device, int32_t priority, Cancellation& cancellation);

    size_t getQueuedCount(const std::string& device, int32_t priority) const;
    size_t getActiveCount(const std::string& device, int32_t priority) const;

private:
    struct DeviceState {
        mutable std::mutex mutex;
        std::condition_variable cv;
        std::map<int32_t, size_t> queued;
        std::map<int32_t, size_t> active;
    };

    mutable std::mutex devicesMutex;
    std::unordered_map<std::string, std::shared_ptr<DeviceState>> devices;
    mutable std::mutex prioritiesMutex;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<int32_t>>> priorities;

    std::shared_ptr<std::atomic<int32_t>> getOrCreatePriority(const std::string& servableName);
    std::shared_ptr<DeviceState> getOrCreateDevice(const std::string& device);
    std::optional<AdmissionGuard> admit(const std::string& device, int32_t priority, Cancellation* cancellation);
    static bool hasHigherPriorityWork(const DeviceState& state, int32_t priority);
};

class DeviceExecutionRegistry::Cancellation {
public:
    Cancellation() = default;
    Cancellation(const Cancellation&) = delete;
    Cancellation& operator=(const Cancellation&) = delete;

    // Sticky; wakes any registry wait using this handle.
    void cancel();
    bool isCancelled() const;

private:
    friend class DeviceExecutionRegistry;
    void attach(const std::shared_ptr<DeviceState>& state);

    std::atomic<bool> cancelled{false};
    std::mutex mutex;
    std::weak_ptr<DeviceState> waitingOn;
};

class DeviceExecutionRegistry::AdmissionGuard {
public:
    AdmissionGuard() = default;
    AdmissionGuard(std::shared_ptr<DeviceState> state, std::string device, int32_t priority);
    AdmissionGuard(const AdmissionGuard&) = delete;
    AdmissionGuard& operator=(const AdmissionGuard&) = delete;
    AdmissionGuard(AdmissionGuard&&) noexcept;
    AdmissionGuard& operator=(AdmissionGuard&&) noexcept;
    ~AdmissionGuard();

    void release();

private:
    std::shared_ptr<DeviceState> state;
    std::string device;
    int32_t priority = DEFAULT_EXECUTION_PRIORITY;
    std::atomic<bool> active{false};
};

DeviceExecutionRegistry& getDeviceExecutionRegistry();

}  // namespace ovms
