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

namespace {
template <typename Predicate>
bool waitFor(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}
}  // namespace

TEST(DeviceExecutionRegistryTest, EqualPriorityRequestsRemainConcurrent) {
    DeviceExecutionRegistry registry;
    auto first = registry.acquire("GPU", 5);
    auto second = registry.acquire("GPU.0", 5);

    EXPECT_EQ(registry.getActiveCount("GPU", 5), 2);
}

TEST(DeviceExecutionRegistryTest, LowerPriorityWaitsUntilLastHigherPriorityAdmissionReleases) {
    DeviceExecutionRegistry registry;
    auto firstHigh = registry.acquire("GPU.7", 8);
    auto secondHigh = registry.acquire("GPU.7", 8);

    std::atomic<bool> lowerEntered = false;
    std::thread lowerThread([&] {
        auto lower = registry.acquire("GPU.7", 2);
        lowerEntered.store(true);
    });
    EXPECT_TRUE(waitFor([&] { return registry.getQueuedCount("GPU.7", 2) == 1; }));

    firstHigh.release();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(lowerEntered.load());

    secondHigh.release();
    lowerThread.join();
    EXPECT_TRUE(lowerEntered.load());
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
    // Priority 9 is queued only while an even higher priority is active.
    auto highest = registry.acquire("GPU.2", 10);

    std::atomic<bool> highEntered = false;
    std::promise<void> releaseHighPromise;
    std::shared_future<void> releaseHigh = releaseHighPromise.get_future().share();
    std::thread highThread([&] {
        auto high = registry.acquire("GPU.2", 9);
        highEntered.store(true);
        releaseHigh.wait();
    });
    EXPECT_TRUE(waitFor([&] { return registry.getQueuedCount("GPU.2", 9) == 1; }));

    std::atomic<bool> lowerEntered = false;
    std::thread lowerThread([&] {
        auto lower = registry.acquire("GPU.2", 1);
        lowerEntered.store(true);
    });
    EXPECT_TRUE(waitFor([&] { return registry.getQueuedCount("GPU.2", 1) == 1; }));
    EXPECT_FALSE(highEntered.load());
    EXPECT_FALSE(lowerEntered.load());

    highest.release();
    EXPECT_TRUE(waitFor([&] { return highEntered.load(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(lowerEntered.load());

    releaseHighPromise.set_value();
    highThread.join();
    lowerThread.join();
    EXPECT_TRUE(lowerEntered.load());
}

TEST(DeviceExecutionRegistryTest, LowerPriorityWaitsAcrossStepBoundary) {
    DeviceExecutionRegistry registry;
    auto low = registry.acquire("CPU", 3);
    auto high = registry.acquire("CPU", 8);

    DeviceExecutionRegistry::Cancellation cancellation;
    std::atomic<bool> resumed = false;
    std::thread lowStepThread([&] {
        EXPECT_TRUE(registry.waitUntilAllowed("CPU", 3, cancellation));
        resumed.store(true);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(resumed.load());

    high.release();
    lowStepThread.join();
    EXPECT_TRUE(resumed.load());

    low.release();
}

TEST(DeviceExecutionRegistryTest, CancelledWaitRemovesQueuedEntryAndUnblocksLowerPriority) {
    DeviceExecutionRegistry registry;
    auto highest = registry.acquire("GPU.3", 10);

    DeviceExecutionRegistry::Cancellation cancellation;
    std::atomic<bool> waiterReturned = false;
    std::atomic<bool> waiterAdmitted = false;
    std::thread waiter([&] {
        auto admission = registry.acquire("GPU.3", 9, cancellation);
        waiterAdmitted.store(admission.has_value());
        waiterReturned.store(true);
    });
    EXPECT_TRUE(waitFor([&] { return registry.getQueuedCount("GPU.3", 9) == 1; }));

    std::atomic<bool> lowerEntered = false;
    std::thread lowerThread([&] {
        auto lower = registry.acquire("GPU.3", 1);
        lowerEntered.store(true);
    });
    EXPECT_TRUE(waitFor([&] { return registry.getQueuedCount("GPU.3", 1) == 1; }));

    cancellation.cancel();
    waiter.join();
    EXPECT_TRUE(waiterReturned.load());
    EXPECT_FALSE(waiterAdmitted.load());
    EXPECT_EQ(registry.getQueuedCount("GPU.3", 9), 0);
    EXPECT_EQ(registry.getActiveCount("GPU.3", 9), 0);
    // Only the still-active priority 10 blocks the lower request now.
    EXPECT_FALSE(lowerEntered.load());

    highest.release();
    lowerThread.join();
    EXPECT_TRUE(lowerEntered.load());
}

TEST(DeviceExecutionRegistryTest, CancellationBeforeWaitReturnsImmediately) {
    DeviceExecutionRegistry registry;
    auto highest = registry.acquire("GPU.4", 10);
    DeviceExecutionRegistry::Cancellation cancellation;
    cancellation.cancel();

    EXPECT_FALSE(registry.acquire("GPU.4", 1, cancellation).has_value());
    EXPECT_EQ(registry.getQueuedCount("GPU.4", 1), 0);
    EXPECT_FALSE(registry.waitUntilAllowed("GPU.4", 1, cancellation));
}

TEST(DeviceExecutionRegistryTest, UncontendedCancellableAcquireIsAdmitted) {
    DeviceExecutionRegistry registry;
    DeviceExecutionRegistry::Cancellation cancellation;
    auto admission = registry.acquire("GPU.5", 5, cancellation);
    ASSERT_TRUE(admission.has_value());
    EXPECT_EQ(registry.getActiveCount("GPU.5", 5), 1);
    admission->release();
    EXPECT_EQ(registry.getActiveCount("GPU.5", 5), 0);
}

TEST(DeviceExecutionRegistryTest, PausedStepWaitCanBeCancelled) {
    DeviceExecutionRegistry registry;
    auto high = registry.acquire("CPU", 8);
    DeviceExecutionRegistry::Cancellation cancellation;

    std::atomic<bool> returned = false;
    std::atomic<bool> allowed = true;
    std::thread stepThread([&] {
        allowed.store(registry.waitUntilAllowed("CPU", 3, cancellation));
        returned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(returned.load());

    cancellation.cancel();
    stepThread.join();
    EXPECT_FALSE(allowed.load());
}

TEST(DeviceExecutionRegistryTest, RepeatedReleaseDoesNotDropOtherAdmissions) {
    DeviceExecutionRegistry registry;
    auto first = std::make_shared<DeviceExecutionRegistry::AdmissionGuard>(registry.acquire("GPU.6", 5));
    auto second = registry.acquire("GPU.6", 5);
    ASSERT_EQ(registry.getActiveCount("GPU.6", 5), 2);

    std::thread callbackRelease([first] { first->release(); });
    first->release();
    callbackRelease.join();
    EXPECT_EQ(registry.getActiveCount("GPU.6", 5), 1);

    second.release();
    EXPECT_EQ(registry.getActiveCount("GPU.6", 5), 0);
}

TEST(DeviceExecutionRegistryTest, CanonicalAliasesShareRegistryState) {
    DeviceExecutionRegistry registry;
    auto gpu = registry.acquire("GPU", 5);
    EXPECT_EQ(registry.getActiveCount("GPU.0", 5), 1);
}

TEST(DeviceExecutionRegistryTest, SharedRegistryReplacesModuleLocalInstance) {
    auto& moduleLocal = getDeviceExecutionRegistry();
    DeviceExecutionRegistry shared;
    setSharedDeviceExecutionRegistry(&shared);
    EXPECT_EQ(&getDeviceExecutionRegistry(), &shared);
    setSharedDeviceExecutionRegistry(nullptr);
    EXPECT_EQ(&getDeviceExecutionRegistry(), &moduleLocal);
}

}  // namespace ovms
