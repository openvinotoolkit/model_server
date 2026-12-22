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
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <trantor/net/EventLoopThread.h>
#include <trantor/net/TcpClient.h>
#include <trantor/net/TcpServer.h>

#include "../drogon_http_async_writer_impl.hpp"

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

TEST_F(HttpDisconnectionCallbackTest, RegistrationFromWorkerThreadDoesNotDestroyCallbackBeingInvoked) {
    auto tracker = std::make_shared<CallbackLifetimeTracker>();
    auto enteredFuture = tracker->entered.get_future();
    auto finishedFuture = tracker->finished.get_future();
    ovms::registerConnectionCloseCallback(serverConnection, [capture = TrackedCapture(tracker)]() {
        // Only locals are touched after blocking, the closure itself may be gone by then.
        auto state = capture.tracker;
        const int id = capture.id;
        state->entered.set_value();
        state->proceed.get_future().wait();
        state->destroyedWhileExecuting = state->isDestroyed(id);
        state->finished.set_value();
    });
    waitForServerLoop();

    client->disconnect();
    ASSERT_EQ(enteredFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready) << "Close callback was not invoked on the I/O loop";

    // Same call GenAiServable::acquireExecutionAdmission() and scheduleExecution() make from a MediaPipe worker.
    std::promise<void> lateCallbackInvoked;
    ovms::registerConnectionCloseCallback(serverConnection, [&lateCallbackInvoked]() { lateCallbackInvoked.set_value(); });

    tracker->proceed.set_value();
    ASSERT_EQ(finishedFuture.wait_for(WAIT_TIMEOUT), std::future_status::ready);
    EXPECT_FALSE(tracker->destroyedWhileExecuting) << "Close callback was destroyed by a registration from another thread while the I/O loop was still executing it";
    EXPECT_EQ(lateCallbackInvoked.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready) << "Callback registered during connection close was not invoked";
}

TEST_F(HttpDisconnectionCallbackTest, CallbackRegisteredAfterDisconnectionIsInvoked) {
    disconnectClient();
    waitForServerLoop();
    ASSERT_TRUE(serverConnection->disconnected());

    std::promise<void> invoked;
    ovms::registerConnectionCloseCallback(serverConnection, [&invoked]() { invoked.set_value(); });
    EXPECT_EQ(invoked.get_future().wait_for(WAIT_TIMEOUT), std::future_status::ready);
}

TEST_F(HttpDisconnectionCallbackTest, AllRegisteredCallbacksAreInvokedInRegistrationOrder) {
    std::mutex mutex;
    std::vector<int> invocations;
    for (int i = 0; i < 3; ++i) {
        ovms::registerConnectionCloseCallback(serverConnection, [&mutex, &invocations, i]() {
            std::lock_guard<std::mutex> lock(mutex);
            invocations.push_back(i);
        });
    }
    waitForServerLoop();

    disconnectClient();
    waitForServerLoop();

    std::lock_guard<std::mutex> lock(mutex);
    EXPECT_EQ(invocations, (std::vector<int>{0, 1, 2}));
}
