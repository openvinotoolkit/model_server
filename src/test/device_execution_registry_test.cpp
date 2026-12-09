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

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include <gtest/gtest.h>

#include "device_execution_registry.hpp"

namespace ovms {

TEST(DeviceExecutionRegistryTest, EqualPriorityRequestsRemainConcurrent) {
    DeviceExecutionRegistry registry;
    auto first = registry.acquire("GPU", 5);
    auto second = registry.acquire("GPU.0", 5);

    EXPECT_EQ(registry.getActiveCount("GPU", 5), 2);
}

TEST(DeviceExecutionRegistryTest, HighPriorityRequestPausesLowerPriorityExecution) {
    DeviceExecutionRegistry registry;
    auto low = registry.acquire("GPU.1", 3);
    EXPECT_FALSE(registry.shouldPause("GPU.1", 3));

    auto high = registry.acquire("GPU.1", 8);
    EXPECT_TRUE(registry.shouldPause("GPU.1", 3));

    high.release();
    EXPECT_FALSE(registry.shouldPause("GPU.1", 3));
    low.release();
    EXPECT_FALSE(registry.shouldPause("GPU.1", 3));
}

TEST(DeviceExecutionRegistryTest, LowerPriorityWaitsForQueuedHigherPriority) {
    DeviceExecutionRegistry registry;
    auto existingLow = registry.acquire("GPU.2", 2);

    std::atomic<bool> highEntered = false;
    std::thread highThread([&] {
        auto high = registry.acquire("GPU.2", 9);
        highEntered.store(true);
        high.release();
    });

    while (registry.getQueuedCount("GPU.2", 9) == 0) {
        std::this_thread::yield();
    }

    std::atomic<bool> lowerEntered = false;
    std::thread lowerThread([&] {
        auto lower = registry.acquire("GPU.2", 1);
        lowerEntered.store(true);
        lower.release();
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(lowerEntered.load());
    existingLow.release();

    while (!highEntered.load()) {
        std::this_thread::yield();
    }
    lowerThread.join();
    highThread.join();
    EXPECT_TRUE(lowerEntered.load());
}

TEST(DeviceExecutionRegistryTest, LowerPriorityWaitsAcrossStepBoundary) {
    DeviceExecutionRegistry registry;
    auto low = registry.acquire("CPU", 3);
    auto high = registry.acquire("CPU", 8);

    std::atomic<bool> resumed = false;
    std::thread lowStepThread([&] {
        registry.waitUntilAllowed("CPU", 3);
        resumed.store(true);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(resumed.load());

    high.release();
    lowStepThread.join();
    EXPECT_TRUE(resumed.load());

    low.release();
}

TEST(DeviceExecutionRegistryTest, ConfigPriorityCanBeLookedUpByModelNameOrPath) {
    DeviceExecutionRegistry registry;
    registry.registerModel("urgent-model", "/models/urgent", "CPU", 10);

    EXPECT_EQ(registry.getPriority("urgent-model", "", "CPU"), 10);
    EXPECT_EQ(registry.getPriority("", "/models/urgent", "CPU"), 10);
    EXPECT_EQ(registry.getPriority("unknown-model", "", "CPU"), DEFAULT_EXECUTION_PRIORITY);
}

TEST(DeviceExecutionRegistryTest, CanonicalAliasesShareRegistryState) {
    DeviceExecutionRegistry registry;
    auto gpu = registry.acquire("GPU", 5);
    EXPECT_EQ(registry.getActiveCount("GPU.0", 5), 1);
}

}  // namespace ovms
