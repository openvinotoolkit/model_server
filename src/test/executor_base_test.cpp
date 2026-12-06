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
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include "../executor_base.hpp"
#include "../executor_failure.hpp"
#include "../grpc_utils.hpp"
#include "../http_rest_api_handler.hpp"
#include "../status.hpp"
#if (MEDIAPIPE_DISABLE == 0)
#include "../audio/speech_to_text/s2t_executor.hpp"
#include "../mediapipe_internal/mediapipegraphexecutor.hpp"
#endif

using namespace ovms;

namespace {

struct FakeDeltaChannel {
    std::atomic<int> completeCalls{0};
    void signalComplete() { ++completeCalls; }
};

struct FakeContext {
    bool success{true};
    bool executorFailed{false};
    std::promise<void> readySignal;
    std::future<void> finished = readySignal.get_future();
    FakeDeltaChannel deltaChannel;
};

using FakeRequest = std::shared_ptr<FakeContext>;

class FlushCountingSink : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::atomic<int> flushes{0};

protected:
    void sink_it_(const spdlog::details::log_msg&) override {}
    void flush_() override { ++flushes; }
};

std::shared_ptr<spdlog::logger> makeLogger(const std::string& name, std::shared_ptr<FlushCountingSink> sink) {
    auto logger = std::make_shared<spdlog::logger>(name, sink);
    logger->set_level(spdlog::level::trace);
    return logger;
}

bool isReady(std::future<void>& future) {
    return future.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
}

struct FakeExecutor : public Executor<FakeRequest> {
    std::atomic<bool> shouldThrow{true};

    void processRequest() override {
        if (shouldThrow) {
            throw std::runtime_error("step failed");
        }
        FakeRequest request;
        {
            std::lock_guard<std::mutex> lock(queueMutex);
            request = requests.front();
            requests.pop();
        }
        request->readySignal.set_value();
        request->deltaChannel.signalComplete();
    }
};

// Failed executors are recorded process-wide for the server liveness, so a test that fails an executor
// must not leave the record behind for the tests that follow it.
class ClearExecutorFailureRegistry : public ::testing::EmptyTestEventListener {
    void OnTestEnd(const ::testing::TestInfo&) override {
        ExecutorFailureRegistry::instance().clear();
    }
};
const bool clearRegistryListenerRegistered = [] {
    ::testing::UnitTest::GetInstance()->listeners().Append(new ClearExecutorFailureRegistry);
    return true;
}();

}  // namespace

TEST(ExecutorFailureStateTest, MarkFailedIsReportedOnlyOnce) {
    ExecutorFailureState state;
    EXPECT_FALSE(state.isFailed());
    EXPECT_TRUE(state.markFailed("first"));
    EXPECT_FALSE(state.markFailed("second"));
    EXPECT_TRUE(state.isFailed());
    EXPECT_EQ(state.getReason(), "first");
}

TEST(ExecutorFailureHelperTest, FailRequestCompletesRequestWithFailure) {
    FakeContext context;
    failRequest(context);
    EXPECT_TRUE(isReady(context.finished));
    EXPECT_FALSE(context.success);
    EXPECT_TRUE(context.executorFailed);
    EXPECT_EQ(context.deltaChannel.completeCalls, 1);
}

TEST(ExecutorFailureHelperTest, FailRequestDoesNotThrowWhenReadySignalWasAlreadySet) {
    FakeContext context;
    context.readySignal.set_value();
    EXPECT_NO_THROW(failRequest(context));
    EXPECT_EQ(context.deltaChannel.completeCalls, 1);
}

TEST(ExecutorFailureHelperTest, FailRequestTwiceDoesNotThrow) {
    FakeContext context;
    failRequest(context);
    EXPECT_NO_THROW(failRequest(context));
}

TEST(ExecutorFailureHelperTest, FailQueuedRequestsDrainsWholeQueue) {
    std::queue<FakeRequest> requests;
    std::vector<FakeRequest> contexts;
    for (int i = 0; i < 3; ++i) {
        contexts.push_back(std::make_shared<FakeContext>());
        requests.push(contexts.back());
    }
    EXPECT_EQ(failQueuedRequests(requests), 3u);
    EXPECT_TRUE(requests.empty());
    for (auto& context : contexts) {
        EXPECT_TRUE(isReady(context->finished));
        EXPECT_FALSE(context->success);
    }
}

TEST(ExecutorFailureHelperTest, FailExecutorMarksFailedDrainsQueueAndFlushesLogs) {
    auto sink = std::make_shared<FlushCountingSink>();
    auto logger = makeLogger("executor_failure_test", sink);
    ExecutorFailureState state;
    std::mutex queueMutex;
    std::queue<FakeRequest> requests;
    auto context = std::make_shared<FakeContext>();
    requests.push(context);

    EXPECT_EQ(failExecutor(logger, state, queueMutex, requests, "boom"), 1u);

    EXPECT_TRUE(state.isFailed());
    EXPECT_EQ(state.getReason(), "boom");
    EXPECT_TRUE(requests.empty());
    EXPECT_TRUE(isReady(context->finished));
    EXPECT_GE(sink->flushes, 1);
}

TEST(ExecutorFailureHelperTest, FailExecutorWithoutQueueMarksFailedAndFlushesLogs) {
    auto sink = std::make_shared<FlushCountingSink>();
    auto logger = makeLogger("executor_failure_noqueue_test", sink);
    ExecutorFailureState state;
    failExecutor(logger, state, "boom");
    EXPECT_TRUE(state.isFailed());
    EXPECT_GE(sink->flushes, 1);
}

TEST(ExecutorFailureHelperTest, RequestFailureStatusDistinguishesExecutorFailure) {
    FakeContext context;
    EXPECT_TRUE(absl::IsInvalidArgument(requestFailureStatus(context)));
    context.executorFailed = true;
    EXPECT_TRUE(absl::IsUnavailable(requestFailureStatus(context)));
}

class ExecutorWrapperFailureTest : public ::testing::Test {
protected:
    std::shared_ptr<FlushCountingSink> sink = std::make_shared<FlushCountingSink>();
    std::shared_ptr<spdlog::logger> logger = makeLogger("executor_wrapper_test", sink);
    std::shared_ptr<FakeExecutor> executor = std::make_shared<FakeExecutor>();
};

TEST_F(ExecutorWrapperFailureTest, InFlightRequestGetsErrorInsteadOfHanging) {
    ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
    auto context = std::make_shared<FakeContext>();
    ASSERT_TRUE(wrapper.addRequest(context).ok());

    ASSERT_TRUE(isReady(context->finished));
    EXPECT_FALSE(context->success);
    EXPECT_TRUE(context->executorFailed);
    EXPECT_TRUE(wrapper.isFailed());
    EXPECT_EQ(wrapper.failureReason(), "step failed");
    EXPECT_GE(sink->flushes, 1);
}

TEST_F(ExecutorWrapperFailureTest, NewRequestsAreRejectedAsUnavailableAfterFailure) {
    ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
    auto context = std::make_shared<FakeContext>();
    ASSERT_TRUE(wrapper.addRequest(context).ok());
    ASSERT_TRUE(isReady(context->finished));

    auto status = wrapper.addRequest(std::make_shared<FakeContext>());
    EXPECT_TRUE(absl::IsUnavailable(status)) << status;
    EXPECT_EQ(executor->requestsQueueSize(), 0u);
}

TEST_F(ExecutorWrapperFailureTest, DestructionAfterFailureDoesNotHang) {
    {
        ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
        auto context = std::make_shared<FakeContext>();
        ASSERT_TRUE(wrapper.addRequest(context).ok());
        ASSERT_TRUE(isReady(context->finished));
    }
    SUCCEED();
}

TEST_F(ExecutorWrapperFailureTest, HealthyExecutorProcessesRequests) {
    executor->shouldThrow = false;
    ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
    auto context = std::make_shared<FakeContext>();
    ASSERT_TRUE(wrapper.addRequest(context).ok());
    ASSERT_TRUE(isReady(context->finished));
    EXPECT_TRUE(context->success);
    EXPECT_FALSE(wrapper.isFailed());
}

TEST(ExecutorFailureRegistryTest, FailedStateIsReportedUntilReset) {
    auto& registry = ExecutorFailureRegistry::instance();
    registry.clear();
    ExecutorFailureState state;
    EXPECT_FALSE(registry.anyFailed());
    ASSERT_TRUE(state.markFailed("step failed"));
    EXPECT_TRUE(registry.anyFailed());
    ASSERT_EQ(registry.reasons().size(), 1u);
    EXPECT_EQ(registry.reasons()[0], "step failed");

    state.reset();
    EXPECT_FALSE(state.isFailed());
    EXPECT_FALSE(registry.anyFailed());
    EXPECT_TRUE(state.markFailed("failed again"));
    EXPECT_TRUE(registry.anyFailed());
}

TEST(ExecutorFailureRegistryTest, SecondMarkFailedDoesNotAddAnotherEntry) {
    auto& registry = ExecutorFailureRegistry::instance();
    registry.clear();
    ExecutorFailureState state;
    state.markFailed("first");
    state.markFailed("second");
    EXPECT_EQ(registry.reasons().size(), 1u);
    state.reset();
    EXPECT_FALSE(registry.anyFailed());
}

TEST(ExecutorFailureRegistryTest, EveryFailedExecutorIsTrackedIndependently) {
    auto& registry = ExecutorFailureRegistry::instance();
    registry.clear();
    ExecutorFailureState first;
    ExecutorFailureState second;
    first.markFailed("a");
    second.markFailed("b");
    first.reset();
    EXPECT_TRUE(registry.anyFailed());
    second.reset();
    EXPECT_FALSE(registry.anyFailed());
}

TEST(ExecutorFailureRegistryTest, FailureOutlivesTheDestroyedExecutorState) {
    auto& registry = ExecutorFailureRegistry::instance();
    registry.clear();
    {
        ExecutorFailureState state;
        state.markFailed("servable was unloaded after failure");
    }
    EXPECT_TRUE(registry.anyFailed());
    registry.clear();
    EXPECT_FALSE(registry.anyFailed());
}

TEST_F(ExecutorWrapperFailureTest, ExecutorThreadFailureIsVisibleInRegistry) {
    ExecutorFailureRegistry::instance().clear();
    ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
    auto context = std::make_shared<FakeContext>();
    ASSERT_TRUE(wrapper.addRequest(context).ok());
    ASSERT_TRUE(isReady(context->finished));
    EXPECT_TRUE(ExecutorFailureRegistry::instance().anyFailed());
}

TEST_F(ExecutorWrapperFailureTest, HealthyExecutorIsNotInRegistry) {
    ExecutorFailureRegistry::instance().clear();
    executor->shouldThrow = false;
    ExecutorWrapper<FakeExecutor> wrapper(logger, executor);
    auto context = std::make_shared<FakeContext>();
    ASSERT_TRUE(wrapper.addRequest(context).ok());
    ASSERT_TRUE(isReady(context->finished));
    EXPECT_FALSE(ExecutorFailureRegistry::instance().anyFailed());
}

TEST(ExecutorFailureStatusMappingTest, FailedExecutorIsUnavailableForGrpcClients) {
    EXPECT_EQ(ovms::grpc(Status(StatusCode::LLM_EXECUTOR_FAILED)).error_code(), ::grpc::StatusCode::UNAVAILABLE);
}

TEST(ExecutorFailureStatusMappingTest, OnlyFailedExecutorChangesHttpStatusOfStreamFailingBeforeFirstChunk) {
    EXPECT_EQ(streamStartErrorHttpStatus(Status(StatusCode::LLM_EXECUTOR_FAILED)), HTTPStatusCode::SERVICE_UNAV);
    EXPECT_EQ(streamStartErrorHttpStatus(Status(StatusCode::MEDIAPIPE_DEFINITION_NOT_LOADED_ANYMORE)), HTTPStatusCode::NOT_FOUND);
    for (auto code : {StatusCode::MEDIAPIPE_EXECUTION_ERROR, StatusCode::MEDIAPIPE_PRECONDITION_FAILED, StatusCode::JSON_INVALID,
             StatusCode::INTERNAL_ERROR, StatusCode::UNKNOWN_ERROR, StatusCode::MEDIAPIPE_DEFINITION_NOT_LOADED_YET,
             StatusCode::SERVER_NOT_READY, StatusCode::INVALID_NO_OF_INPUTS}) {
        EXPECT_EQ(streamStartErrorHttpStatus(Status(code)), HTTPStatusCode::BAD_REQUEST) << Status(code).string();
    }
}

#if (MEDIAPIPE_DISABLE == 0)
TEST(ExecutorFailureStatusMappingTest, UnavailableFromGraphBecomesExecutorFailedStatus) {
    EXPECT_EQ(mediapipeAbslToOvmsStatus(absl::StatusCode::kUnavailable), StatusCode::LLM_EXECUTOR_FAILED);
    EXPECT_EQ(mediapipeAbslToOvmsStatus(absl::StatusCode::kInternal), StatusCode::MEDIAPIPE_EXECUTION_ERROR);
    EXPECT_EQ(mediapipeAbslToOvmsStatus(absl::StatusCode::kInvalidArgument), StatusCode::MEDIAPIPE_EXECUTION_ERROR);
}

TEST(ExecutorFailureHelperTest, FailedSttRequestCarriesExecutorFailedError) {
    bool finishedCalled = false;
    SttServableExecutionContext context({}, {}, nullptr, [&finishedCalled]() { finishedCalled = true; });
    failRequest(context);
    EXPECT_TRUE(finishedCalled);
    EXPECT_THROW(context.finished.get(), ExecutorFailedError);
}
#endif
