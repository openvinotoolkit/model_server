//*****************************************************************************
// Copyright 2020 Intel Corporation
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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "../ovinferrequestsqueue.hpp"
#include "../timer.hpp"

#include <openvino/runtime/core.hpp>

using namespace testing;

const std::string DUMMY_MODEL_PATH = std::filesystem::current_path().string() + "/src/test/dummy/1/dummy.xml";

TEST(OVInferRequestQueue, ShortQueue) {
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, 3);
    int reqid;
    reqid = inferRequestsQueue.getIdleStream().get();
    EXPECT_EQ(reqid, 0);
    reqid = inferRequestsQueue.getIdleStream().get();
    EXPECT_EQ(reqid, 1);
    reqid = inferRequestsQueue.getIdleStream().get();
    EXPECT_EQ(reqid, 2);
    inferRequestsQueue.returnStream(0);
    reqid = inferRequestsQueue.getIdleStream().get();
    EXPECT_EQ(reqid, 0);
}

static void releaseStream(ovms::OVInferRequestsQueue& requestsQueue) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    requestsQueue.returnStream(3);
}

enum : unsigned int {
    QUEUE,
    TIMER_END
};

TEST(OVInferRequestQueue, FullQueue) {
    ovms::Timer<TIMER_END> timer;
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, 50);
    int reqid;
    for (int i = 0; i < 50; i++) {
        reqid = inferRequestsQueue.getIdleStream().get();
    }
    timer.start(QUEUE);
    std::thread th(&releaseStream, std::ref(inferRequestsQueue));
    reqid = inferRequestsQueue.getIdleStream().get();  // it should wait 0.5s for released request
    timer.stop(QUEUE);

    EXPECT_GT(timer.elapsed<std::chrono::microseconds>(QUEUE), 500'000);
    EXPECT_EQ(reqid, 3);
    th.join();
}

static void inferenceSimulate(ovms::OVInferRequestsQueue& ms, std::vector<int>& tv) {
    for (int i = 1; i <= 10; i++) {
        int st = ms.getIdleStream().get();
        int rd = std::rand();
        tv[st] = rd;
        std::mt19937_64 eng{std::random_device{}()};
        std::uniform_int_distribution<> dist{1, 5};  // mocked inference delay range in ms
        std::this_thread::sleep_for(std::chrono::milliseconds{dist(eng)});
        // test if no other thread updated the content of vector element of reserved id
        EXPECT_EQ(rd, tv[st]);
        ms.returnStream(st);
    }
}

TEST(OVInferRequestQueue, MultiThread) {
    int nireq = 10;            // represent queue size
    int number_clients = 100;  // represent number of serving clients
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");

    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, nireq);

    std::vector<int> test_vector(nireq);  // vector to test if only one thread can manage each element
    std::vector<std::thread> clients;
    for (int i = 0; i < number_clients; ++i) {
        clients.emplace_back(inferenceSimulate, std::ref(inferRequestsQueue), std::ref(test_vector));
    }
    for (auto& t : clients) {
        t.join();
    }
    // wait for all thread to complete successfully
}

TEST(OVInferRequestQueue, AsyncGetInferRequest) {
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    const int nireq = 1;
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, nireq);

    std::future<int> firstStreamRequest = inferRequestsQueue.getIdleStream();
    std::future<int> secondStreamRequest = inferRequestsQueue.getIdleStream();

    EXPECT_EQ(std::future_status::ready, firstStreamRequest.wait_for(std::chrono::microseconds(1)));
    EXPECT_EQ(std::future_status::timeout, secondStreamRequest.wait_for(std::chrono::milliseconds(1)));

    const int firstStreamId = firstStreamRequest.get();
    inferRequestsQueue.returnStream(firstStreamId);
    EXPECT_EQ(std::future_status::ready, secondStreamRequest.wait_for(std::chrono::microseconds(1)));
    const int secondStreamId = secondStreamRequest.get();
    EXPECT_EQ(firstStreamId, secondStreamId);
}

TEST(OVInferRequestQueue, SingleSlotConcurrentGetAndReturnNoLostWakeup) {
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, 1);

    constexpr int64_t rounds = 500'000;
    std::atomic<int64_t> go{0};
    std::atomic<int> done{0};
    std::future<int> streamFuture;
    int heldStreamId = inferRequestsQueue.getIdleStream().get();
    int64_t lostWakeups = 0;

    std::thread requester([&] {
        for (int64_t r = 0; r < rounds; ++r) {
            while (go.load(std::memory_order_acquire) < 2 * r + 1) {
                std::this_thread::yield();
            }
            streamFuture = inferRequestsQueue.getIdleStream();
            done.fetch_add(1, std::memory_order_acq_rel);
            while (go.load(std::memory_order_acquire) < 2 * r + 2) {
                std::this_thread::yield();
            }
        }
    });

    for (int64_t r = 0; r < rounds; ++r) {
        done.store(0, std::memory_order_release);
        go.store(2 * r + 1, std::memory_order_release);
        inferRequestsQueue.returnStream(heldStreamId);
        while (done.load(std::memory_order_acquire) != 1) {
            std::this_thread::yield();
        }
        if (streamFuture.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++lostWakeups;
            // Rescue the orphaned slot so the parked requester wakes up and the test does not hang.
            int rescueStreamId = inferRequestsQueue.getIdleStream().get();
            inferRequestsQueue.returnStream(rescueStreamId);
        }
        heldStreamId = streamFuture.get();
        go.store(2 * r + 2, std::memory_order_release);
    }

    requester.join();
    inferRequestsQueue.returnStream(heldStreamId);
    EXPECT_EQ(lostWakeups, 0);
}

static std::optional<int> acquireStreamWithTimeout(ovms::OVInferRequestsQueue& queue) {
    std::future<int> fut = queue.getIdleStream();
    if (fut.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        return std::nullopt;
    }
    return fut.get();
}

TEST(OVInferRequestQueue, SingleSlotMultiThreadNoHang) {
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, 1);

    constexpr int numThreads = 8;
    constexpr int iterationsPerThread = 5'000;
    std::atomic<int> inUse{0};
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    for (int t = 0; t < numThreads; ++t) {
        workers.emplace_back([&] {
            for (int i = 0; i < iterationsPerThread; ++i) {
                std::optional<int> id = acquireStreamWithTimeout(inferRequestsQueue);
                if (!id.has_value()) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                if (*id != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (inUse.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    inUse.fetch_sub(1, std::memory_order_release);
                    inferRequestsQueue.returnStream(*id);
                }
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }
    EXPECT_EQ(failures.load(), 0);
    std::optional<int> remaining = inferRequestsQueue.tryToGetIdleStream();
    ASSERT_TRUE(remaining.has_value());
    EXPECT_EQ(*remaining, 0);
    inferRequestsQueue.returnStream(*remaining);
}

TEST(OVInferRequestQueue, TryToGetIdleStreamConcurrentWithReturn) {
    ov::Core ieCore;
    auto model = ieCore.read_model(DUMMY_MODEL_PATH);
    ov::CompiledModel compiledModel = ieCore.compile_model(model, "CPU");
    constexpr int nireq = 3;
    ovms::OVInferRequestsQueue inferRequestsQueue(compiledModel, nireq);

    // Verify empty -> nullopt -> returned -> available transitions.
    std::vector<int> initialIds;
    for (int i = 0; i < nireq; ++i) {
        std::optional<int> id = inferRequestsQueue.tryToGetIdleStream();
        ASSERT_TRUE(id.has_value());
        initialIds.push_back(*id);
    }
    EXPECT_FALSE(inferRequestsQueue.tryToGetIdleStream().has_value());
    for (int id : initialIds) {
        inferRequestsQueue.returnStream(id);
    }

    constexpr int numThreads = 8;
    constexpr int iterationsPerThread = 5'000;
    std::vector<std::atomic<int>> inUse(nireq);
    for (auto& slot : inUse) {
        slot.store(0, std::memory_order_relaxed);
    }
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    for (int t = 0; t < numThreads; ++t) {
        workers.emplace_back([&, t] {
            for (int i = 0; i < iterationsPerThread; ++i) {
                std::optional<int> id = ((t + i) % 2 == 0) ? inferRequestsQueue.tryToGetIdleStream() : std::nullopt;
                if (!id.has_value()) {
                    id = acquireStreamWithTimeout(inferRequestsQueue);
                    if (!id.has_value()) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
                if (*id < 0 || *id >= nireq) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                } else {
                    if (inUse[*id].fetch_add(1, std::memory_order_acq_rel) != 0) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    inUse[*id].fetch_sub(1, std::memory_order_release);
                    inferRequestsQueue.returnStream(*id);
                }
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }
    EXPECT_EQ(failures.load(), 0);

    std::vector<bool> seen(nireq, false);
    for (int i = 0; i < nireq; ++i) {
        std::optional<int> id = inferRequestsQueue.tryToGetIdleStream();
        ASSERT_TRUE(id.has_value());
        ASSERT_GE(*id, 0);
        ASSERT_LT(*id, nireq);
        EXPECT_FALSE(seen[*id]);
        seen[*id] = true;
    }
    EXPECT_FALSE(inferRequestsQueue.tryToGetIdleStream().has_value());
    for (int i = 0; i < nireq; ++i) {
        inferRequestsQueue.returnStream(i);
    }
}
