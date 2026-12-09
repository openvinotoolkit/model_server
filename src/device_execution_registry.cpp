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

namespace {
void decrementCount(std::map<int32_t, size_t>& counts, int32_t priority) {
    auto it = counts.find(priority);
    if (it == counts.end()) {
        return;
    }
    if (--it->second == 0) {
        counts.erase(it);
    }
}
}  // namespace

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

bool DeviceExecutionRegistry::hasHigherPriorityWork(const DeviceState& state, int32_t priority) {
    const auto anyAbove = [priority](const std::map<int32_t, size_t>& counts) {
        for (auto it = counts.upper_bound(priority); it != counts.end(); ++it) {
            if (it->second > 0) {
                return true;
            }
        }
        return false;
    };
    return anyAbove(state.queued) || anyAbove(state.active);
}

DeviceExecutionRegistry::AdmissionGuard DeviceExecutionRegistry::acquire(const std::string& device, int32_t priority) {
    return std::move(*admit(device, priority, nullptr));
}

std::optional<DeviceExecutionRegistry::AdmissionGuard> DeviceExecutionRegistry::acquire(const std::string& device, int32_t priority, Cancellation& cancellation) {
    return admit(device, priority, &cancellation);
}

std::optional<DeviceExecutionRegistry::AdmissionGuard> DeviceExecutionRegistry::admit(const std::string& device, int32_t priority, Cancellation* cancellation) {
    auto state = getOrCreateDevice(device);
    if (cancellation) {
        cancellation->attach(state);
    }
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        ++state->queued[priority];
        state->cv.wait(lock, [&] {
            return (cancellation && cancellation->isCancelled()) || !hasHigherPriorityWork(*state, priority);
        });
        decrementCount(state->queued, priority);
        if (cancellation && cancellation->isCancelled()) {
            // Leaving the queue may unblock lower-priority waiters.
            state->cv.notify_all();
            return std::nullopt;
        }
        ++state->active[priority];
    }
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
    active(other.active.exchange(false)) {
}

DeviceExecutionRegistry::AdmissionGuard& DeviceExecutionRegistry::AdmissionGuard::operator=(AdmissionGuard&& other) noexcept {
    if (this != &other) {
        release();
        state = std::move(other.state);
        device = std::move(other.device);
        priority = other.priority;
        active.store(other.active.exchange(false));
    }
    return *this;
}

DeviceExecutionRegistry::AdmissionGuard::~AdmissionGuard() {
    release();
}

void DeviceExecutionRegistry::AdmissionGuard::release() {
    // exchange() makes concurrent releases (callback vs. failure path) decrement only once.
    if (!active.exchange(false)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        decrementCount(state->active, priority);
    }
    state->cv.notify_all();
}

std::shared_ptr<std::atomic<int32_t>> DeviceExecutionRegistry::getOrCreatePriority(const std::string& servableName) {
    std::lock_guard<std::mutex> lock(prioritiesMutex);
    auto& priority = priorities[servableName];
    if (!priority) {
        priority = std::make_shared<std::atomic<int32_t>>(DEFAULT_EXECUTION_PRIORITY);
    }
    return priority;
}

void DeviceExecutionRegistry::setPriority(const std::string& servableName, int32_t priority) {
    getOrCreatePriority(servableName)->store(priority, std::memory_order_relaxed);
}

ExecutionPriorityHandle DeviceExecutionRegistry::getPriorityHandle(const std::string& servableName) {
    return getOrCreatePriority(servableName);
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
    return hasHigherPriorityWork(*state, priority);
}

bool DeviceExecutionRegistry::waitUntilAllowed(const std::string& device, int32_t priority, Cancellation& cancellation) {
    auto state = getOrCreateDevice(device);
    cancellation.attach(state);
    std::unique_lock<std::mutex> lock(state->mutex);
    state->cv.wait(lock, [&] {
        return cancellation.isCancelled() || !hasHigherPriorityWork(*state, priority);
    });
    return !cancellation.isCancelled();
}

void DeviceExecutionRegistry::Cancellation::attach(const std::shared_ptr<DeviceState>& state) {
    std::lock_guard<std::mutex> lock(mutex);
    waitingOn = state;
}

void DeviceExecutionRegistry::Cancellation::cancel() {
    cancelled.store(true);
    std::shared_ptr<DeviceState> state;
    {
        std::lock_guard<std::mutex> lock(mutex);
        state = waitingOn.lock();
    }
    if (state) {
        // Taking the state mutex orders this wake after the waiter's predicate check.
        std::lock_guard<std::mutex> stateLock(state->mutex);
        state->cv.notify_all();
    }
}

bool DeviceExecutionRegistry::Cancellation::isCancelled() const {
    return cancelled.load();
}

DeviceExecutionRegistry& getDeviceExecutionRegistry() {
    static DeviceExecutionRegistry registry;
    return registry;
}

}  // namespace ovms
