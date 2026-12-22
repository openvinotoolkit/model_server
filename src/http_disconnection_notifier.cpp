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
#include "http_disconnection_notifier.hpp"

#include <algorithm>
#include <utility>
#pragma warning(push)
#pragma warning(disable : 6326)
#include <trantor/net/TcpConnection.h>
#pragma warning(pop)

namespace ovms {

void HttpConnectionRegistry::Request::notifyDisconnected() {
    std::unique_lock<std::mutex> lock(mutex);
    disconnected = true;
    while (!handlers.empty()) {
        auto handler = std::move(handlers.front());
        handlers.pop_front();
        // Handlers take other locks and may register further handlers
        lock.unlock();
        handler();
        handler = nullptr;
        lock.lock();
    }
}

void HttpConnectionRegistry::onConnectionEvent(const trantor::TcpConnectionPtr& connection) {
    std::vector<std::shared_ptr<Request>> requests;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (connection->connected()) {
            requestsOfOpenConnections.try_emplace(connection.get());
            return;
        }
        auto it = requestsOfOpenConnections.find(connection.get());
        if (it == requestsOfOpenConnections.end()) {
            return;
        }
        requests = std::move(it->second);
        requestsOfOpenConnections.erase(it);
    }
    for (const auto& request : requests) {
        request->notifyDisconnected();
    }
}

void HttpConnectionRegistry::attach(const trantor::TcpConnectionPtr& connection, const std::shared_ptr<Request>& request) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = requestsOfOpenConnections.find(connection.get());
        if (it != requestsOfOpenConnections.end()) {
            it->second.push_back(request);
            return;
        }
    }
    request->notifyDisconnected();
}

void HttpConnectionRegistry::detach(const trantor::TcpConnection* connection, const std::shared_ptr<Request>& request) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = requestsOfOpenConnections.find(connection);
    if (it == requestsOfOpenConnections.end()) {
        return;
    }
    auto& requests = it->second;
    auto requestIt = std::find(requests.begin(), requests.end(), request);
    if (requestIt != requests.end()) {
        requests.erase(requestIt);
    }
}

HttpDisconnectionNotifier::HttpDisconnectionNotifier(std::shared_ptr<HttpConnectionRegistry> registry, const trantor::TcpConnectionPtr& connection) :
    registry(std::move(registry)),
    connection(connection.get()),
    request(std::make_shared<HttpConnectionRegistry::Request>()) {
    this->registry->attach(connection, request);
}

HttpDisconnectionNotifier::~HttpDisconnectionNotifier() {
    registry->detach(connection, request);
    std::deque<std::function<void()>> droppedHandlers;
    {
        std::lock_guard<std::mutex> lock(request->mutex);
        droppedHandlers.swap(request->handlers);
    }
}

bool HttpDisconnectionNotifier::isDisconnected() const {
    return request->disconnected;
}

void HttpDisconnectionNotifier::registerHandler(std::function<void()> handler) {
    if (!handler) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(request->mutex);
        if (!request->disconnected) {
            request->handlers.push_back(std::move(handler));
            return;
        }
    }
    handler();
}

}  // namespace ovms
