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

#include "device_execution_registry.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <utility>

namespace ovms {

std::string canonicalExecutionDevice(const std::string& device) {
    std::string canonical = device;
    std::transform(canonical.begin(), canonical.end(), canonical.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    if (canonical == "gpu") {
        return "gpu.0";
    }
    if (canonical.rfind("gpu.", 0) == 0) {
        return canonical;
    }
    if (canonical.rfind("npu", 0) == 0) {
        return canonical;
    }
    if (canonical == "cpu") {
        return "cpu";
    }
    return canonical;
}

std::shared_ptr<DeviceExecutionRegistry::DeviceState> DeviceExecutionRegistry::getOrCreateDevice(const std::string& device) {
    const std::string canonical = canonicalExecutionDevice(device);
    std::lock_guard<std::mutex> lock(devicesMutex);
    auto it = devices.find(canonical);
    if (it != devices.end()) {
        return it->second;
    }
    auto state = std::make_shared<DeviceState>();
    devices.emplace(canonical, state);
    return state;
}

DeviceExecutionRegistry::AdmissionGuard DeviceExecutionRegistry::acquire(const std::string& device, int32_t priority) {
    auto state = getOrCreateDevice(device);
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        ++state->queued[priority];
        state->cv.notify_all();
        state->cv.wait(lock, [state, priority] {
            for (const auto& [activePriority, count] : state->active) {
                if (activePriority > priority && count > 0) {
                    return false;
                }
            }
            for (const auto& [queuedPriority, count] : state->queued) {
                if (queuedPriority > priority && count > 0) {
                    return false;
                }
            }
            return true;
        });
        --state->queued[priority];
        ++state->active[priority];
        state->cv.notify_all();
    }
    state->cv.notify_all();
    return AdmissionGuard(std::move(state), canonicalExecutionDevice(device), priority);
}

size_t DeviceExecutionRegistry::getQueuedCount(const std::string& device, int32_t priority) const {
    const std::string canonical = canonicalExecutionDevice(device);
    std::shared_ptr<DeviceState> state;
    {
        std::lock_guard<std::mutex> lock(devicesMutex);
        auto it = devices.find(canonical);
        if (it == devices.end()) {
            return 0;
        }
        state = it->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->queued.find(priority);
    return it == state->queued.end() ? 0 : it->second;
}

size_t DeviceExecutionRegistry::getActiveCount(const std::string& device, int32_t priority) const {
    const std::string canonical = canonicalExecutionDevice(device);
    std::shared_ptr<DeviceState> state;
    {
        std::lock_guard<std::mutex> lock(devicesMutex);
        auto it = devices.find(canonical);
        if (it == devices.end()) {
            return 0;
        }
        state = it->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    auto it = state->active.find(priority);
    return it == state->active.end() ? 0 : it->second;
}

DeviceExecutionRegistry::AdmissionGuard::AdmissionGuard(std::shared_ptr<DeviceState> state, std::string device, int32_t priority) :
    state(std::move(state)),
    device(std::move(device)),
    priority(priority),
    active(true) {
}

DeviceExecutionRegistry::AdmissionGuard::AdmissionGuard(AdmissionGuard&& other) noexcept :
    state(std::move(other.state)),
    device(std::move(other.device)),
    priority(other.priority),
    active(other.active) {
    other.active = false;
}

DeviceExecutionRegistry::AdmissionGuard& DeviceExecutionRegistry::AdmissionGuard::operator=(AdmissionGuard&& other) noexcept {
    if (this != &other) {
        release();
        state = std::move(other.state);
        device = std::move(other.device);
        priority = other.priority;
        active = other.active;
        other.active = false;
    }
    return *this;
}

DeviceExecutionRegistry::AdmissionGuard::~AdmissionGuard() {
    release();
}

void DeviceExecutionRegistry::AdmissionGuard::release() {
    if (!active) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto it = state->active.find(priority);
        if (it != state->active.end() && it->second > 0) {
            --it->second;
            if (it->second == 0) {
                state->active.erase(it);
            }
        }
    }
    active = false;
    state->cv.notify_all();
}

void DeviceExecutionRegistry::registerModel(const std::string& modelName, const std::string& modelPath,
    const std::string& device, int32_t priority) {
    (void)device;
    std::lock_guard<std::mutex> lock(modelsMutex);
    if (!modelName.empty()) {
        modelNamePriorities[modelName] = priority;
    }
    if (!modelPath.empty()) {
        modelPathPriorities[modelPath] = priority;
    }
}

int32_t DeviceExecutionRegistry::getPriority(const std::string& modelName, const std::string& modelPath,
    const std::string& device) const {
    (void)device;
    std::lock_guard<std::mutex> lock(modelsMutex);
    auto nameIt = modelNamePriorities.find(modelName);
    if (nameIt != modelNamePriorities.end()) {
        return nameIt->second;
    }
    auto pathIt = modelPathPriorities.find(modelPath);
    if (pathIt != modelPathPriorities.end()) {
        return pathIt->second;
    }
    return DEFAULT_EXECUTION_PRIORITY;
}

bool DeviceExecutionRegistry::shouldPause(const std::string& device, int32_t priority) const {
    const std::string canonical = canonicalExecutionDevice(device);
    std::shared_ptr<DeviceState> state;
    {
        std::lock_guard<std::mutex> lock(devicesMutex);
        auto it = devices.find(canonical);
        if (it == devices.end()) {
            return false;
        }
        state = it->second;
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    for (const auto& [queuedPriority, count] : state->queued) {
        if (queuedPriority > priority && count > 0) {
            return true;
        }
    }
    for (const auto& [activePriority, count] : state->active) {
        if (activePriority > priority && count > 0) {
            return true;
        }
    }
    return false;
}

void DeviceExecutionRegistry::waitUntilAllowed(const std::string& device, int32_t priority) {
    auto state = getOrCreateDevice(device);
    std::unique_lock<std::mutex> lock(state->mutex);
    state->cv.wait(lock, [state, priority] {
        for (const auto& [queuedPriority, count] : state->queued) {
            if (queuedPriority > priority && count > 0) {
                return false;
            }
        }
        for (const auto& [activePriority, count] : state->active) {
            if (activePriority > priority && count > 0) {
                return false;
            }
        }
        return true;
    });
}

DeviceExecutionRegistry& getDeviceExecutionRegistry() {
    static DeviceExecutionRegistry registry;
    return registry;
}

}  // namespace ovms
