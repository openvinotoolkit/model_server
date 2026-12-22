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

#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#pragma warning(push)
#pragma warning(disable : 6326)
#include <trantor/net/callbacks.h>
#pragma warning(pop)

namespace ovms {

class HttpConnectionRegistry {
public:
    // Has to be called on the connection's I/O loop for every connect and disconnect of the connection.
    void onConnectionEvent(const trantor::TcpConnectionPtr& connection);

private:
    friend class HttpDisconnectionNotifier;

    struct Request {
        std::mutex mutex;
        std::atomic<bool> disconnected{false};
        std::deque<std::function<void()>> handlers;

        void notifyDisconnected();
    };

    void attach(const trantor::TcpConnectionPtr& connection, const std::shared_ptr<Request>& request);
    void detach(const trantor::TcpConnection* connection, const std::shared_ptr<Request>& request);

    std::mutex mutex;
    // Contains open connections only. The key may be reused by a later connection and is never dereferenced.
    std::unordered_map<const trantor::TcpConnection*, std::vector<std::shared_ptr<Request>>> requestsOfOpenConnections;
};

// Scoped to a single request. Handlers not started before destruction are dropped without being invoked.
class HttpDisconnectionNotifier {
public:
    HttpDisconnectionNotifier(std::shared_ptr<HttpConnectionRegistry> registry, const trantor::TcpConnectionPtr& connection);
    ~HttpDisconnectionNotifier();
    HttpDisconnectionNotifier(const HttpDisconnectionNotifier&) = delete;
    HttpDisconnectionNotifier& operator=(const HttpDisconnectionNotifier&) = delete;

    bool isDisconnected() const;
    // Invoked at most once: on the I/O loop when the connection closes, or on the calling thread if it is already closed.
    void registerHandler(std::function<void()> handler);

private:
    const std::shared_ptr<HttpConnectionRegistry> registry;
    const trantor::TcpConnection* const connection;
    const std::shared_ptr<HttpConnectionRegistry::Request> request;
};

}  // namespace ovms
