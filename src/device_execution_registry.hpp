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
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ovms {

constexpr int32_t DEFAULT_EXECUTION_PRIORITY = 5;

std::string canonicalExecutionDevice(const std::string& device);

class DeviceExecutionRegistry {
public:
    class AdmissionGuard;

    DeviceExecutionRegistry() = default;
    AdmissionGuard acquire(const std::string& device, int32_t priority);

    void registerModel(const std::string& modelName, const std::string& modelPath,
        const std::string& device, int32_t priority);
    int32_t getPriority(const std::string& modelName, const std::string& modelPath,
        const std::string& device) const;
    bool shouldPause(const std::string& device, int32_t priority) const;
    void waitUntilAllowed(const std::string& device, int32_t priority);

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
    mutable std::mutex modelsMutex;
    std::unordered_map<std::string, int32_t> modelNamePriorities;
    std::unordered_map<std::string, int32_t> modelPathPriorities;

    std::shared_ptr<DeviceState> getOrCreateDevice(const std::string& device);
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
    bool active = false;
};

DeviceExecutionRegistry& getDeviceExecutionRegistry();

}  // namespace ovms
