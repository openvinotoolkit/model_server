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
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <trantor/net/EventLoopThread.h>
#include <trantor/net/TcpClient.h>
#include <trantor/net/TcpServer.h>

#include "../http_disconnection_notifier.hpp"

namespace {

constexpr std::chrono::seconds WAIT_TIMEOUT{10};

struct CallbackLifetimeTracker {
    std::mutex mutex;
    int nextId = 0;
    std::set<int> destroyedIds;
    std::promise<void> entered;
    std::promise<void> proceed;
    std::promise<void> finished;
    std::atomic<bool> destroyedWhileExecuting{false};

    int create() {
        std::lock_guard<std::mutex> lock(mutex);
        return nextId++;
    }
    void destroy(int id) {
        std::lock_guard<std::mutex> lock(mutex);
        destroyedIds.insert(id);
    }
    bool isDestroyed(int id) {
        std::lock_guard<std::mutex> lock(mutex);
        return destroyedIds.count(id) > 0;
    }
};

// Every copy gets its own id, so the closure being executed can be told apart from copies held elsewhere.
struct TrackedCapture {
    std::shared_ptr<CallbackLifetimeTracker> tracker;
    int id;

    explicit TrackedCapture(std::shared_ptr<CallbackLifetimeTracker> lifetimeTracker) :
        tracker(std::move(lifetimeTracker)),
        id(tracker->create()) {}
    TrackedCapture(const TrackedCapture& other) :
        tracker(other.tracker),
        id(tracker->create()) {}
    TrackedCapture& operator=(const TrackedCapture&) = delete;
    ~TrackedCapture() {
        tracker->destroy(id);
    }
};

}  // namespace

class HttpDisconnectionCallbackTest : public ::testing::Test {
protected:
    trantor::EventLoopThread serverThread{"TestServerLoop"};
    trantor::EventLoopThread clientThread{"TestClientLoop"};
    std::promise<trantor::TcpConnectionPtr> connectedPromise;
    std::promise<void> clientConnectedPromise;
    std::promise<void> disconnectedPromise;
    std::shared_ptr<ovms::HttpConnectionRegistry> registry = std::make_shared<ovms::HttpConnectionRegistry>();
    std::unique_ptr<trantor::TcpServer> server;
    std::shared_ptr<trantor::TcpClient> client;
    trantor::TcpConnectionPtr serverConnection;

    void SetUp() override {
        serverThread.run();
        clientThread.run();
        server = std::make_unique<trantor::TcpServer>(serverThread.getLoop(), trantor::InetAddress("127.0.0.1", 0), "TestServer");
        server->setRecvMessageCallback([](const trantor::TcpConnectionPtr&, trantor::MsgBuffer* buffer) {
            buffer->retrieveAll();
        });
        server->setConnectionCallback([this](const trantor::TcpConnectionPtr& conn) {
            registry->onConnectionEvent(conn);
            if (conn->connected()) {
                connectedPromise.set_value(conn);
            } else {
                disconnectedPromise.set_value();
            }
        });
        server->start();
        // start() only queues listen(), connecting earlier would be refused.
        waitForServerLoop();

        client = std::make_shared<trantor::TcpClient>(clientThread.getLoop(), server->address(), "TestClient");
        client->setConnectionCallback([this](const trantor::TcpConnectionPtr& conn) {
            if (conn->connected()) {
                clientConnectedPromise.set_value();
            }
        });
        client->connect();
        auto connectedFuture = connectedPromise.get_future();
        ASSERT_EQ(connectedFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
        serverConnection = connectedFuture.get();
        // TcpClient::disconnect() is a no-op until the client side is established.
        ASSERT_EQ(clientConnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    }

    void TearDown() override {
        client.reset();
        serverConnection.reset();
        server->stop();
    }

    // Returns once everything queued on the server loop so far has been executed.
    void waitForServerLoop() {
        std::promise<void> processed;
        serverThread.getLoop()->queueInLoop([&processed]() { processed.set_value(); });
        ASSERT_EQ(processed.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    }

    void disconnectClient() {
        client->disconnect();
        ASSERT_EQ(disconnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    }
};

TEST_F(HttpDisconnectionCallbackTest, HandlerIsInvokedOnIoLoopWhenConnectionCloses) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    std::promise<bool> invokedOnIoLoop;
    notifier.registerHandler([this, &invokedOnIoLoop]() {
        invokedOnIoLoop.set_value(serverThread.getLoop()->isInLoopThread());
    });
    EXPECT_FALSE(notifier.isDisconnected());

    disconnectClient();

    auto invokedFuture = invokedOnIoLoop.get_future();
    ASSERT_EQ(invokedFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
    EXPECT_TRUE(invokedFuture.get());
    EXPECT_TRUE(notifier.isDisconnected());
}

TEST_F(HttpDisconnectionCallbackTest, HandlerIsInvokedWhenServerStops) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    std::atomic<int> invocations{0};
    notifier.registerHandler([&invocations]() { ++invocations; });

    server->stop();

    EXPECT_EQ(invocations, 1);
    EXPECT_TRUE(notifier.isDisconnected());
}

TEST_F(HttpDisconnectionCallbackTest, HandlerRegisteredAfterDisconnectionIsInvokedOnce) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    disconnectClient();
    ASSERT_TRUE(notifier.isDisconnected());

    std::atomic<int> invocations{0};
    notifier.registerHandler([&invocations]() { ++invocations; });
    EXPECT_EQ(invocations, 1);
    waitForServerLoop();
    EXPECT_EQ(invocations, 1);
}

TEST_F(HttpDisconnectionCallbackTest, RequestStartedAfterDisconnectionIsDisconnected) {
    disconnectClient();

    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    EXPECT_TRUE(notifier.isDisconnected());
    std::atomic<int> invocations{0};
    notifier.registerHandler([&invocations]() { ++invocations; });
    EXPECT_EQ(invocations, 1);

    // drogon request whose connection is already destroyed
    ovms::HttpDisconnectionNotifier notifierWithoutConnection(registry, nullptr);
    EXPECT_TRUE(notifierWithoutConnection.isDisconnected());
    notifierWithoutConnection.registerHandler([&invocations]() { ++invocations; });
    EXPECT_EQ(invocations, 2);
}

TEST_F(HttpDisconnectionCallbackTest, HandlersAreInvokedInRegistrationOrder) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    std::mutex mutex;
    std::vector<int> invocations;
    for (int i = 0; i < 3; ++i) {
        notifier.registerHandler([&mutex, &invocations, i]() {
            std::lock_guard<std::mutex> lock(mutex);
            invocations.push_back(i);
        });
    }

    disconnectClient();

    std::lock_guard<std::mutex> lock(mutex);
    EXPECT_EQ(invocations, (std::vector<int>{0, 1, 2}));
}

TEST_F(HttpDisconnectionCallbackTest, RegistrationFromWorkerThreadDoesNotDestroyHandlerBeingInvoked) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    auto tracker = std::make_shared<CallbackLifetimeTracker>();
    auto enteredFuture = tracker->entered.get_future();
    auto finishedFuture = tracker->finished.get_future();
    notifier.registerHandler([capture = TrackedCapture(tracker)]() {
        // Only locals are touched after blocking, the closure itself may be gone by then.
        auto state = capture.tracker;
        const int id = capture.id;
        state->entered.set_value();
        state->proceed.get_future().wait();
        state->destroyedWhileExecuting = state->isDestroyed(id);
        state->finished.set_value();
    });

    client->disconnect();
    ASSERT_EQ(enteredFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready) << "Handler was not invoked on the I/O loop";
    EXPECT_TRUE(notifier.isDisconnected());

    // Same call GenAiServable::acquireExecutionAdmission() and scheduleExecution() make from a MediaPipe worker.
    std::atomic<int> lateInvocations{0};
    notifier.registerHandler([&lateInvocations]() { ++lateInvocations; });
    EXPECT_EQ(lateInvocations, 1) << "Handler registered during connection close was not invoked";

    tracker->proceed.set_value();
    ASSERT_EQ(finishedFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
    EXPECT_FALSE(tracker->destroyedWhileExecuting) << "Handler was destroyed by a registration from another thread while the I/O loop was still executing it";
    ASSERT_EQ(disconnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    EXPECT_EQ(lateInvocations, 1) << "Handler registered during connection close was invoked twice";
}

TEST_F(HttpDisconnectionCallbackTest, HandlersRegisteredConcurrentlyWithDisconnectionAreInvokedExactlyOnce) {
    constexpr int REGISTRATIONS_AFTER_DISCONNECTION = 100;
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    std::deque<std::atomic<int>> invocations;
    std::promise<void> registrationStarted;
    int remainingRegistrations = REGISTRATIONS_AFTER_DISCONNECTION;
    std::thread worker([&notifier, &invocations, &registrationStarted, &remainingRegistrations]() {
        const auto deadline = std::chrono::steady_clock::now() + WAIT_TIMEOUT;
        while (remainingRegistrations > 0 && std::chrono::steady_clock::now() < deadline) {
            auto& counter = invocations.emplace_back(0);
            notifier.registerHandler([&counter]() { ++counter; });
            if (invocations.size() == 1) {
                registrationStarted.set_value();
            }
            if (notifier.isDisconnected()) {
                --remainingRegistrations;
            }
        }
    });
    EXPECT_EQ(registrationStarted.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    client->disconnect();
    worker.join();
    ASSERT_EQ(disconnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);

    EXPECT_EQ(remainingRegistrations, 0) << "Disconnection was not observed by the registering thread";
    EXPECT_EQ(std::count_if(invocations.begin(), invocations.end(), [](const std::atomic<int>& counter) { return counter != 1; }), 0);
}

TEST_F(HttpDisconnectionCallbackTest, HandlerCanRegisterAnotherHandler) {
    ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
    std::atomic<int> nestedInvocations{0};
    notifier.registerHandler([&notifier, &nestedInvocations]() {
        notifier.registerHandler([&nestedInvocations]() { ++nestedInvocations; });
    });

    disconnectClient();

    EXPECT_EQ(nestedInvocations, 1);
}

TEST_F(HttpDisconnectionCallbackTest, HandlersOfFinishedRequestsAreReleasedAndNotInvoked) {
    constexpr int REQUESTS = 100;
    std::atomic<int> invocations{0};
    std::vector<std::weak_ptr<int>> captures;
    for (int i = 0; i < REQUESTS; ++i) {
        ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
        // admission handler and servable handler
        for (int j = 0; j < 2; ++j) {
            auto capture = std::make_shared<int>(i);
            captures.emplace_back(capture);
            notifier.registerHandler([capture = std::move(capture), &invocations]() { ++invocations; });
        }
        EXPECT_FALSE(captures.back().expired());
    }
    EXPECT_TRUE(std::all_of(captures.begin(), captures.end(), [](const std::weak_ptr<int>& capture) { return capture.expired(); }));

    disconnectClient();

    EXPECT_EQ(invocations, 0);
}

TEST_F(HttpDisconnectionCallbackTest, NextRequestOnTheSameConnectionGetsItsOwnHandlersInvoked) {
    std::atomic<int> firstRequestInvocations{0};
    {
        ovms::HttpDisconnectionNotifier firstRequest(registry, serverConnection);
        firstRequest.registerHandler([&firstRequestInvocations]() { ++firstRequestInvocations; });
    }
    ovms::HttpDisconnectionNotifier secondRequest(registry, serverConnection);
    std::atomic<int> secondRequestInvocations{0};
    secondRequest.registerHandler([&secondRequestInvocations]() { ++secondRequestInvocations; });
    secondRequest.registerHandler([&secondRequestInvocations]() { ++secondRequestInvocations; });

    disconnectClient();

    EXPECT_EQ(firstRequestInvocations, 0);
    EXPECT_EQ(secondRequestInvocations, 2);
    EXPECT_TRUE(secondRequest.isDisconnected());
}

TEST_F(HttpDisconnectionCallbackTest, AllRequestsInProgressOnTheConnectionAreNotified) {
    ovms::HttpDisconnectionNotifier firstRequest(registry, serverConnection);
    ovms::HttpDisconnectionNotifier secondRequest(registry, serverConnection);
    std::atomic<int> invocations{0};
    firstRequest.registerHandler([&invocations]() { ++invocations; });
    secondRequest.registerHandler([&invocations]() { ++invocations; });

    disconnectClient();

    EXPECT_EQ(invocations, 2);
    EXPECT_TRUE(firstRequest.isDisconnected());
    EXPECT_TRUE(secondRequest.isDisconnected());
}

TEST_F(HttpDisconnectionCallbackTest, RequestFinishingWhileItsHandlerIsExecutingDropsRemainingHandlers) {
    auto notifier = std::make_unique<ovms::HttpDisconnectionNotifier>(registry, serverConnection);
    auto tracker = std::make_shared<CallbackLifetimeTracker>();
    auto enteredFuture = tracker->entered.get_future();
    auto finishedFuture = tracker->finished.get_future();
    notifier->registerHandler([tracker]() {
        tracker->entered.set_value();
        tracker->proceed.get_future().wait();
        tracker->finished.set_value();
    });
    std::atomic<int> remainingHandlerInvocations{0};
    notifier->registerHandler([&remainingHandlerInvocations]() { ++remainingHandlerInvocations; });

    client->disconnect();
    ASSERT_EQ(enteredFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
    notifier.reset();
    tracker->proceed.set_value();
    ASSERT_EQ(finishedFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
    ASSERT_EQ(disconnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);

    EXPECT_EQ(remainingHandlerInvocations, 0);
}

TEST_F(HttpDisconnectionCallbackTest, RequestsFinishingConcurrentlyWithDisconnectionInvokeHandlersAtMostOnce) {
    constexpr int HANDLERS_PER_REQUEST = 2;
    std::deque<std::atomic<int>> invocations;
    std::promise<void> firstRequestFinished;
    bool disconnectionObserved = false;
    std::thread worker([this, &invocations, &firstRequestFinished, &disconnectionObserved]() {
        const auto deadline = std::chrono::steady_clock::now() + WAIT_TIMEOUT;
        while (!disconnectionObserved && std::chrono::steady_clock::now() < deadline) {
            auto& counter = invocations.emplace_back(0);
            {
                ovms::HttpDisconnectionNotifier notifier(registry, serverConnection);
                for (int i = 0; i < HANDLERS_PER_REQUEST; ++i) {
                    notifier.registerHandler([&counter]() { ++counter; });
                }
                disconnectionObserved = notifier.isDisconnected();
            }
            if (invocations.size() == 1) {
                firstRequestFinished.set_value();
            }
        }
    });
    EXPECT_EQ(firstRequestFinished.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
    client->disconnect();
    worker.join();
    ASSERT_EQ(disconnectedPromise.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);

    EXPECT_TRUE(disconnectionObserved);
    EXPECT_EQ(std::count_if(invocations.begin(), invocations.end(), [](const std::atomic<int>& counter) { return counter > HANDLERS_PER_REQUEST; }), 0);
}
